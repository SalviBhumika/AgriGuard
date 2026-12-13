from __future__ import annotations
import argparse,re
from pathlib import Path
import pandas as pd
from src.data.harmonize_mask import convert_mask
IMAGE_EXTS={'.jpg','.jpeg','.png','.tif','.tiff'}
def build(dataset,images_root,masks_root,out_dir,test_fraction=.2,seed=42,group_regex=None):
    images_root=Path(images_root).resolve();masks_root=Path(masks_root).resolve();out=Path(out_dir).resolve()
    if not images_root.is_dir() or not masks_root.is_dir():raise FileNotFoundError('Image/mask directories must exist')
    index={}
    for f in images_root.rglob('*'):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:index.setdefault(f.stem,[]).append(f)
    masks=[f for f in masks_root.rglob('*') if f.is_file() and f.suffix.lower() in {'.png','.tif','.tiff'}]
    if dataset=='weedmap':
        masks=[m for m in masks if '_GroundTruth_iMap' in m.stem]
        key_fn=lambda p:re.sub(r'_GroundTruth_iMap$','',p.stem)
    else:key_fn=lambda p:p.stem
    if not masks:raise RuntimeError('No masks found; check official archive and annotation type')
    rows=[];used=set()
    for m in sorted(masks):
        key=key_fn(m);pairs=index.get(key,[])
        if len(pairs)!=1:raise RuntimeError(f'{m}: ambiguous/missing exact image match for {key}: {pairs}')
        image=pairs[0]
        if image in used:raise RuntimeError(f'Image paired twice: {image}')
        used.add(image);target=out/'masks'/(key+'.png');convert_mask(m,target,dataset)
        match=re.search(group_regex,key) if group_regex else None
        group=match.group(0) if match else key
        rows.append({'image_path':str(image),'mask_path':str(target),'source_id':group,'dataset':dataset})
    df=pd.DataFrame(rows)
    if df.source_id.nunique()<2:raise RuntimeError('Need >=2 independent original source groups for split')
    from sklearn.model_selection import GroupShuffleSplit
    split=GroupShuffleSplit(n_splits=1,test_size=test_fraction,random_state=seed)
    tr,te=next(split.split(df,groups=df.source_id));df['split']='';df.loc[tr,'split']='train';df.loc[te,'split']='test'
    if set(df.iloc[tr].source_id)&set(df.iloc[te].source_id):raise RuntimeError('Source group leakage')
    out.mkdir(parents=True,exist_ok=True);df.to_csv(out/'all.csv',index=False)
    df[df.split=='train'].to_csv(out/'train.csv',index=False);df[df.split=='test'].to_csv(out/'test.csv',index=False)
    print(f'{dataset} pairs={len(df)} train={len(tr)} test={len(te)} groups={df.source_id.nunique()}')
    return df
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['sorghum','ewis1','weedmap'],required=True);p.add_argument('--images-root',required=True);p.add_argument('--masks-root',required=True);p.add_argument('--out',required=True);p.add_argument('--test-fraction',type=float,default=.2);p.add_argument('--seed',type=int,default=42);p.add_argument('--group-regex');a=p.parse_args();build(a.dataset,a.images_root,a.masks_root,a.out,a.test_fraction,a.seed,a.group_regex)
