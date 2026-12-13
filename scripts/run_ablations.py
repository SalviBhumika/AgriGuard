from __future__ import annotations
import argparse,subprocess,sys
from pathlib import Path
EXPS=[
 ('A0_ce_noaug',1,0,True,'none','imagenet'),
 ('A1_ce_dice_noaug',1,1,True,'none','imagenet'),
 ('A2_full_aug_cosine',1,1,False,'cosine','imagenet'),
 ('A3_scratch_encoder',1,1,False,'cosine','none')]
def main():
 p=argparse.ArgumentParser();p.add_argument('--train-manifest',required=True);p.add_argument('--val-manifest',required=True);p.add_argument('--epochs',type=int,default=40);p.add_argument('--image-size',type=int,default=512);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--seeds',default='42,43,44');p.add_argument('--output-root',default='runs/ablations');a=p.parse_args()
 for name,ce,dice,noaug,scheduler,weights in EXPS:
  for seed in map(int,a.seeds.split(',')):
   out=Path(a.output_root)/name/f'seed_{seed}'/'best.pt';out.parent.mkdir(parents=True,exist_ok=True)
   cmd=[sys.executable,'-m','src.training.train','--train-manifest',a.train_manifest,'--val-manifest',a.val_manifest,'--epochs',str(a.epochs),'--image-size',str(a.image_size),'--batch-size',str(a.batch_size),'--seed',str(seed),'--ce-weight',str(ce),'--dice-weight',str(dice),'--scheduler',scheduler,'--encoder-weights',weights,'--output',str(out),'--workers','0']
   if noaug:cmd.append('--no-augmentation')
   print('RUN',' '.join(cmd),flush=True);subprocess.run(cmd,check=True)
if __name__=='__main__':main()
