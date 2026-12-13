from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image

def convert_mask(input_path: Path, output_path: Path, dataset: str, partial_policy: str="ignore"):
    with Image.open(input_path) as im:\n        raw=np.asarray(im.convert('RGBA') if dataset=='ewis1' else im)
    if dataset=="phenobench":
        if raw.ndim!=2: raise ValueError(f"PhenoBench mask must be indexed grayscale: {raw.shape}")
        ids=set(np.unique(raw).astype(int).tolist())
        if not ids.issubset({0,1,2,3,4}): raise ValueError(f"Unknown PhenoBench IDs: {sorted(ids-{0,1,2,3,4})}")
        mapping={0:0,1:1,2:2}
        if partial_policy=="merge": mapping.update({3:1,4:2})
        elif partial_policy=="ignore": mapping.update({3:255,4:255})
        else: raise ValueError("partial_policy must be merge or ignore")
        out=np.full(raw.shape,255,np.uint8)
        for src,dst in mapping.items(): out[raw==src]=dst
    elif dataset=="sorghum":
        if raw.ndim!=2: raise ValueError(f"Sorghum mask must be indexed grayscale: {raw.shape}")
        ids=set(np.unique(raw).astype(int).tolist())
        if not ids.issubset({0,1,2,3}): raise ValueError(f"Unknown Sorghum IDs: {sorted(ids-{0,1,2,3})}")
        out=np.zeros(raw.shape,np.uint8)
        for src,dst in {0:0,1:1,2:2,3:2}.items(): out[raw==src]=dst
    elif dataset=="ewis1":
        if raw.ndim!=3 or raw.shape[2] not in (3,4): raise ValueError(f"EWIS1 expected RGB/RGBA mask, got {raw.shape}")
        rgb=raw[...,:3].astype(np.uint8); alpha=raw[...,3] if raw.shape[2]==4 else np.full(raw.shape[:2],255,np.uint8)
        crop=np.all(rgb==[31,119,180],axis=2)&(alpha>0)
        weed=np.all(rgb==[255,127,14],axis=2)&(alpha>0)
        known=(alpha==0)|crop|weed
        if not known.all(): raise ValueError(f"Unexpected visible EWIS1 mask colors: {np.unique(rgb[~known].reshape(-1,3),axis=0)[:10].tolist()}")
        out=np.zeros(raw.shape[:2],np.uint8); out[crop]=1; out[weed]=2
    elif dataset=="weedmap":
        if raw.ndim!=2: raise ValueError(f"WeedMap iMap expected one channel, got {raw.shape}")
        ids=set(np.unique(raw).astype(int).tolist())
        if not ids.issubset({0,1,2,10000}): raise ValueError(f"Unknown WeedMap iMap IDs: {sorted(ids-{0,1,2,10000})}")
        out=np.full(raw.shape,255,np.uint8); out[raw==0]=0; out[raw==1]=1; out[raw==2]=2
    else: raise ValueError("dataset must be phenobench, sorghum, ewis1 or weedmap")
    output_path.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(out).save(output_path)
    return {"dataset":dataset,"source_ids":sorted(int(x) for x in np.unique(raw)),"canonical_ids":sorted(int(x) for x in np.unique(out))}

def main():
    p=argparse.ArgumentParser(); p.add_argument("input",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--dataset",choices=["phenobench","sorghum","ewis1","weedmap"],required=True)
    p.add_argument("--phenobench-partial-policy",choices=["ignore","merge"],default="ignore")
    a=p.parse_args(); print(json.dumps(convert_mask(a.input,a.output,a.dataset,a.phenobench_partial_policy),indent=2))
if __name__=="__main__": main()
