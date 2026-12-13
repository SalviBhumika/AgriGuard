from __future__ import annotations
"""Export Hugging Face segmentation datasets to local image/mask manifests.

Supported examples:
  Project-AgML/sorghum_weed_segmentation (image, annotation; ids documented)
  Project-AgML/CWF788_weed_segmentation (image, mask; inspect raw ids first)

This exporter never guesses mask semantics. It stores raw masks and writes
unique pixel IDs for inspection; a separate explicit mapping is required.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO

def as_pil(value):
    if isinstance(value,Image.Image): return value.copy()
    if isinstance(value,dict):
        if value.get('bytes') is not None: return Image.open(BytesIO(value['bytes']))
        if value.get('path'): return Image.open(value['path'])
    raise TypeError(f'Unsupported Hugging Face image feature value: {type(value)}')

def export_dataset(dataset_id,out_dir,split='train',image_col=None,mask_col=None):
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise RuntimeError('Install the optional dependency: pip install datasets huggingface_hub') from e
    ds=load_dataset(dataset_id,split=split)
    cols=list(ds.column_names)
    image_col=image_col or next((c for c in ('image','images','rgb') if c in cols),None)
    mask_col=mask_col or next((c for c in ('mask','annotation','segmentation') if c in cols),None)
    if not image_col or not mask_col: raise ValueError(f'Cannot resolve image/mask columns from {cols}; pass --image-col and --mask-col')
    out=Path(out_dir).resolve();img_dir=out/'images';mask_dir=out/'raw_masks';img_dir.mkdir(parents=True,exist_ok=True);mask_dir.mkdir(parents=True,exist_ok=True)
    rows=[];label_counts={}
    for i,row in enumerate(ds):
        stem=f'{dataset_id.split("/")[-1]}_{i:05d}'
        image=as_pil(row[image_col]).convert('RGB')
        mask=as_pil(row[mask_col])
        if image.size != mask.size:
            raise ValueError(f'Image/mask shape mismatch at row {i}: image={image.size}, mask={mask.size}')
        image_path=img_dir/(stem+'.jpg');mask_path=mask_dir/(stem+'.png')
        image.save(image_path,quality=95);mask.save(mask_path)
        m=np.asarray(mask)
        ids=np.unique(m).astype(int).tolist() if m.ndim==2 else []
        label_counts[stem]={'mode':mask.mode,'shape':list(m.shape),'unique_ids':ids,'unique_colors':np.unique(m.reshape(-1,m.shape[-1]),axis=0)[:20].tolist() if m.ndim==3 else []}
        rows.append({'image_path':str(image_path),'raw_mask_path':str(mask_path),'source_id':stem,
                     'dataset':dataset_id,'official_split':str(row.get('split','')),'row_index':i})
    pd.DataFrame(rows).to_csv(out/'raw_manifest.csv',index=False)
    (out/'mask_inspection.json').write_text(json.dumps(label_counts,indent=2))
    print(f'Exported {len(rows)} samples from {dataset_id}. Raw masks were not remapped.')
    print(f'Inspect {out/"mask_inspection.json"} and visualize examples before defining class IDs.')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--out',required=True);p.add_argument('--split',default='train');p.add_argument('--image-col');p.add_argument('--mask-col');a=p.parse_args()
    export_dataset(a.dataset,a.out,a.split,a.image_col,a.mask_col)
