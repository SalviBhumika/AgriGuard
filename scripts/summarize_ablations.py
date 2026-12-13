from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',default='runs/ablations');p.add_argument('--out',default='results/ablation_summary.csv');a=p.parse_args()
 rows=[]
 for file in Path(a.root).glob('**/summary.json'):
  try:
   d=json.loads(file.read_text());parts=file.parts
   rows.append({'experiment':parts[-3] if len(parts)>=3 else file.parent.name,
                'seed':parts[-2] if len(parts)>=2 else '',
                'best_val_weed_f1':d.get('best_val_weed_f1',np.nan),
                'epochs_completed':d.get('epochs_completed',np.nan),'device':d.get('device','')})
  except Exception as e:print('SKIP',file,e)
 if not rows:raise SystemExit('No run summary.json files found.')
 df=pd.DataFrame(rows);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);df.to_csv(out,index=False)
 grouped=df.groupby('experiment').best_val_weed_f1.agg(['count','mean','std']).reset_index()
 grouped.to_csv(out.with_name(out.stem+'_aggregate.csv'),index=False)
 print(grouped.to_string(index=False))
if __name__=='__main__':main()
