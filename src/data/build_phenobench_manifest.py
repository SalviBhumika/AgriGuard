from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from src.data.harmonize_mask import convert_mask

EXTS={'.jpg','.jpeg','.png','.tif','.tiff'}
def build(root,out,partial_policy='ignore'):
    root=Path(root).resolve();out=Path(out).resolve();rows=[]
    # The official v1.1.0 archive separates train/val and image/semantics data.
    for split in ('train','val'):
        image_dir=root/split/'images';semantic_dir=root/split/'semantics'
        if not image_dir.is_dir() or not semantic_dir.is_dir():
            raise FileNotFoundError(f'Expected {image_dir} and {semantic_dir}; inspect official archive and adjust explicitly.')
        images={}
        for f in image_dir.rglob('*'):
            if f.is_file() and f.suffix.lower() in EXTS:images.setdefault(f.stem,[]).append(f)
        masks=sorted(f for f in semantic_dir.rglob('*') if f.is_file() and f.suffix.lower() in {'.png','.tif','.tiff'})
        if not masks:raise RuntimeError(f'No semantic masks in {semantic_dir}')
        for m in masks:
            pair=images.get(m.stem,[])
            if len(pair)!=1:raise RuntimeError(f'{m}: expected one image by exact stem, found {len(pair)}')
            raw=np.asarray(Image.open(m))
            if raw.ndim!=2 or not set(np.unique(raw).astype(int)).issubset({0,1,2,3,4}):raise ValueError(f'Invalid semantic ids/shape in {m}')
            target=out/'masks'/split/(m.stem+'.png');convert_mask(m,target,'phenobench',partial_policy)
            rows.append({'image_path':str(pair[0].resolve()),'mask_path':str(target.resolve()),'source_id':m.stem,'acquisition_date':m.stem.split('_')[0],'split':split,'dataset':'phenobench'})
    df=pd.DataFrame(rows)
    if df.empty:raise RuntimeError('No image-mask pairs found')
    out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'all.csv',index=False)
    for split in ('train','val'):df[df.split==split].to_csv(out/(split+'.csv'),index=False)
    print(f'Pairs={len(df)} train={(df.split=="train").sum()} val={(df.split=="val").sum()} partial_policy={partial_policy}')
    return df
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',default='data/processed');p.add_argument('--partial-policy',choices=['ignore','merge'],default='ignore');a=p.parse_args();build(a.root,a.out,a.partial_policy)
