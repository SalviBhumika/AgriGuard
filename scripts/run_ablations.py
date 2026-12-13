from __future__ import annotations
import argparse,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description='Run controlled ablations with fixed train/validation manifests.')
    p.add_argument('--train-manifest',required=True);p.add_argument('--val-manifest',required=True)
    p.add_argument('--merged-train-manifest',help='Optional PhenoBench manifest with partial crop/weed merged.')
    p.add_argument('--merged-val-manifest',help='Matching validation manifest with partial crop/weed merged.')
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--image-size',type=int,default=512)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--seeds',default='42,43,44')
    p.add_argument('--output-root',default='runs/ablations');p.add_argument('--include-deeplab',action='store_true')
    a=p.parse_args()
    exps=[
      {'name':'A0_ce_noaug','ce':1,'dice':0,'noaug':True,'sched':'none','weights':'imagenet','size':a.image_size,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
      {'name':'A1_ce_dice_noaug','ce':1,'dice':1,'noaug':True,'sched':'none','weights':'imagenet','size':a.image_size,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
      {'name':'A2_full_aug_cosine','ce':1,'dice':1,'noaug':False,'sched':'cosine','weights':'imagenet','size':a.image_size,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
      {'name':'A3_scratch_encoder','ce':1,'dice':1,'noaug':False,'sched':'cosine','weights':'none','size':a.image_size,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
      {'name':'A5_resolution_384','ce':1,'dice':1,'noaug':False,'sched':'cosine','weights':'imagenet','size':384,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
      {'name':'A6_resolution_640','ce':1,'dice':1,'noaug':False,'sched':'cosine','weights':'imagenet','size':640,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
      {'name':'A7_plateau_scheduler','ce':1,'dice':1,'noaug':False,'sched':'plateau','weights':'imagenet','size':a.image_size,'arch':'unet','encoder':'resnet34','train':a.train_manifest,'val':a.val_manifest},
    ]
    if a.merged_train_manifest or a.merged_val_manifest:
        if not (a.merged_train_manifest and a.merged_val_manifest):p.error('Provide both merged manifests for A4')
        exps.append({'name':'A4_partial_labels_merged','ce':1,'dice':1,'noaug':False,'sched':'cosine','weights':'imagenet','size':a.image_size,'arch':'unet','encoder':'resnet34','train':a.merged_train_manifest,'val':a.merged_val_manifest})
    if a.include_deeplab:
        exps.append({'name':'A8_deeplabv3plus_resnet50','ce':1,'dice':1,'noaug':False,'sched':'cosine','weights':'imagenet','size':a.image_size,'arch':'deeplabv3plus','encoder':'resnet50','train':a.train_manifest,'val':a.val_manifest})
    for exp in exps:
        for seed in map(int,a.seeds.split(',')):
            out=Path(a.output_root)/exp['name']/f"seed_{seed}"/'best.pt';out.parent.mkdir(parents=True,exist_ok=True)
            cmd=[sys.executable,'-m','src.training.train','--train-manifest',exp['train'],'--val-manifest',exp['val'],
                 '--epochs',str(a.epochs),'--image-size',str(exp['size']),'--batch-size',str(a.batch_size),
                 '--seed',str(seed),'--ce-weight',str(exp['ce']),'--dice-weight',str(exp['dice']),
                 '--scheduler',exp['sched'],'--encoder-weights',exp['weights'],'--architecture',exp['arch'],
                 '--encoder',exp['encoder'],'--output',str(out),'--workers','0']
            if exp['noaug']:cmd.append('--no-augmentation')
            print(f"\n=== {exp['name']} seed={seed} ===\nRUN {' '.join(cmd)}",flush=True)
            subprocess.run(cmd,check=True)
    print('Ablations finished. Run python scripts/summarize_ablations.py to aggregate validation results.',flush=True)

if __name__=='__main__':main()
