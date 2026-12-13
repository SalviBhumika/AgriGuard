from __future__ import annotations
import argparse,subprocess,sys,json
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser(description='Evaluate one fixed checkpoint on several harmonized datasets')
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--manifests',nargs='+',required=True,help='name=path pairs, e.g. phenobench=... sorghum=... ewis1=...')
    p.add_argument('--image-size',type=int,default=512)
    p.add_argument('--output-root',default='results/cross_dataset')
    a=p.parse_args();root=Path(a.output_root);rows=[]
    for spec in a.manifests:
        if '=' not in spec:raise ValueError(f'Expected name=manifest, got {spec}')
        name,path=spec.split('=',1);out=root/name;out.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-m','src.evaluation.evaluate','--manifest',path,'--checkpoint',a.checkpoint,
             '--image-size',str(a.image_size),'--output-dir',str(out)]
        print('EVALUATE',' '.join(cmd),flush=True);subprocess.run(cmd,check=True)
        metrics=json.loads((out/'metrics.json').read_text())
        rows.append({'dataset':name,'samples':metrics['samples'],'pixel_accuracy':metrics['pixel_accuracy'],
                     'mean_iou':metrics['mean_iou'],'crop_iou':metrics['per_class_iou'][1],
                     'weed_iou':metrics['weed_iou'],'weed_precision':metrics['weed_precision'],
                     'weed_recall':metrics['weed_recall'],'weed_f1':metrics['weed_f1'],
                     'latency_s':metrics['mean_latency_s'],'fps':metrics['fps']})
    df=pd.DataFrame(rows);root.mkdir(parents=True,exist_ok=True);df.to_csv(root/'cross_dataset_summary.csv',index=False)
    print(df.to_string(index=False))
if __name__=='__main__':main()
