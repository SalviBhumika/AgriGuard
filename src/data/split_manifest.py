from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def split_manifest(manifest,group_column='source_id',test_fraction=.2,seed=42,out_dir='data/processed'):
    df=pd.read_csv(manifest)
    if group_column not in df:raise ValueError(f'Missing required group column {group_column}; refusing row-level split')
    if df[group_column].isna().any():raise ValueError('Missing group IDs; refusing possible source leakage')
    groups=df[group_column]
    if groups.nunique()<2:raise ValueError('Need at least two unique source groups')
    sp=GroupShuffleSplit(n_splits=1,test_size=test_fraction,random_state=seed)
    tr,te=next(sp.split(df,groups=groups))
    train,test=df.iloc[tr],df.iloc[te]
    if set(train[group_column])&set(test[group_column]):raise RuntimeError('Source leakage detected')
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True);train.to_csv(out/'train.csv',index=False);test.to_csv(out/'test.csv',index=False)
    print(f'train={len(train)} test={len(test)} train_groups={train[group_column].nunique()} test_groups={test[group_column].nunique()}')
    return train,test
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--group-column',default='source_id');p.add_argument('--test-fraction',type=float,default=.2);p.add_argument('--seed',type=int,default=42);p.add_argument('--out-dir',default='data/processed');a=p.parse_args();split_manifest(a.manifest,a.group_column,a.test_fraction,a.seed,a.out_dir)
