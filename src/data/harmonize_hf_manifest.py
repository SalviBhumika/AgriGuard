from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

def harmonize(raw_manifest,out_dir,crop_ids,weed_ids,background_ids=(0,),ignore_ids=(255,),seed=42):
    raw_manifest=Path(raw_manifest);out=Path(out_dir).resolve();df=pd.read_csv(raw_manifest)
    needed={'image_path','raw_mask_path','source_id','official_split'}
    if not needed.issubset(df.columns):raise ValueError(f'Manifest missing columns {sorted(needed-set(df.columns))}')
    crop=set(crop_ids);weed=set(weed_ids);bg=set(background_ids);ign=set(ignore_ids)
    if crop&weed or crop&bg or weed&bg:raise ValueError('Class ID groups must be disjoint')
    target_dir=out/'masks';target_dir.mkdir(parents=True,exist_ok=True)
    records=[]
    for _,row in df.iterrows():
        src=Path(row.raw_mask_path)
        with Image.open(src) as im:raw=np.asarray(im)
        with Image.open(row.image_path) as im: image_size=im.size
        if image_size != (raw.shape[1], raw.shape[0]): raise ValueError(f'Image/mask shape mismatch: {row.image_path} vs {src}')
        if raw.ndim!=2:raise ValueError(f'{src} is not a single-channel integer annotation: shape={raw.shape}')
        ids=set(np.unique(raw).astype(int).tolist());known=crop|weed|bg|ign
        if not ids.issubset(known):raise ValueError(f'Unmapped IDs in {src}: {sorted(ids-known)}; inspect mask_inspection.json and pass explicit IDs')
        outmask=np.full(raw.shape,255,dtype=np.uint8)
        for k in bg:outmask[raw==k]=0
        for k in crop:outmask[raw==k]=1
        for k in weed:outmask[raw==k]=2
        dest=target_dir/(src.stem+'_canonical.png');Image.fromarray(outmask).save(dest)
        records.append({'image_path':str(Path(row.image_path).resolve()),'mask_path':str(dest),'source_id':str(row.source_id),'official_split':str(row.official_split)})
    result=pd.DataFrame(records)
    splitset=set(result.official_split.unique())-{'','nan','None'}
    if {'train','validation','val','test'}.issuperset(splitset) and 'test' in splitset and ('val' in splitset or 'validation' in splitset):
        result['split']=result.official_split.replace({'validation':'val'})
        if not {'train','val','test'}.issubset(set(result.split)):raise ValueError('Official metadata must supply train, val and test')
    else:
        if result.source_id.nunique()<8:raise ValueError('Too few independent source groups for train/val/test split')
        from sklearn.model_selection import GroupShuffleSplit
        idx=np.arange(len(result));g=result.source_id
        first=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
        trv,te=next(first.split(idx,groups=g))
        rest=result.iloc[trv].reset_index(drop=True)
        second=GroupShuffleSplit(n_splits=1,test_size=.125,random_state=seed)
        tr,va=next(second.split(rest,groups=rest.source_id))
        result['split']='';result.loc[result.index[te],'split']='test'
        result.loc[result.index[trv[tr]],'split']='train';result.loc[result.index[trv[va]],'split']='val'
    sets=[set(result[result.split==s].source_id) for s in ('train','val','test')]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i+1,3)):raise RuntimeError('Source leakage detected between splits')
    out.mkdir(parents=True,exist_ok=True);result.to_csv(out/'manifest.csv',index=False)
    for s in ('train','val','test'):result[result.split==s].to_csv(out/(s+'.csv'),index=False)
    print('Canonical masks written; split sizes:',result.split.value_counts().to_dict())
    print('Canonical pixel label IDs:',sorted(set(v for p in result.mask_path for v in np.unique(np.asarray(Image.open(p))))))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--raw-manifest',required=True);p.add_argument('--out',required=True)
    p.add_argument('--crop-ids',required=True,help='Comma-separated raw class IDs mapped to canonical crop=1')
    p.add_argument('--weed-ids',required=True,help='Comma-separated raw class IDs mapped to canonical weed=2')
    p.add_argument('--background-ids',default='0');p.add_argument('--ignore-ids',default='255');p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();parse=lambda s:tuple(int(x) for x in s.split(',') if x.strip())
    harmonize(a.raw_manifest,a.out,parse(a.crop_ids),parse(a.weed_ids),parse(a.background_ids),parse(a.ignore_ids),a.seed)
