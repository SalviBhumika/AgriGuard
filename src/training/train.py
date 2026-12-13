from __future__ import annotations
import argparse,json,random,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from src.data.manifest_dataset import ManifestSegmentationDataset
from src.data.transforms import segmentation_transform
from src.models.build import build_model
from src.training.losses import combined_loss
from src.evaluation.metrics import confusion_matrix_np,metrics_from_confusion

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

def epoch_run(model,loader,opt,device,training,scaler,ce_w,dice_w):
    model.train(training);loss_sum=0.;n=0;cm=np.zeros((3,3),np.int64)
    amp=device.type=='cuda'
    for x,y in loader:
        x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True)
        if training: opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type,enabled=amp):
                logits=model(x);loss=combined_loss(logits,y,ce_w,dice_w)
            if training:
                scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        loss_sum+=float(loss.detach())*len(x);n+=len(x)
        cm+=confusion_matrix_np(y.detach().cpu().numpy(),logits.detach().argmax(1).cpu().numpy())
    return loss_sum/max(n,1),metrics_from_confusion(cm),cm

def save_plots(rows,out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.DataFrame(rows)
    for key,title,series in [('loss','Loss',['train_loss','val_loss']),('accuracy','Pixel accuracy',['train_pixel_accuracy','val_pixel_accuracy']),('scores','Validation metrics',['val_mean_iou','val_weed_f1']),('lr','Learning rate',['learning_rate'])]:
        fig,ax=plt.subplots(figsize=(7,4))
        for s in series:ax.plot(df.epoch,df[s],label=s)
        ax.set(xlabel='Epoch',title=title);ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/f'{key}.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--train-manifest',required=True);p.add_argument('--val-manifest',required=True)
    p.add_argument('--image-size',type=int,default=512);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--patience',type=int,default=8);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--weight-decay',type=float,default=1e-4)
    p.add_argument('--architecture',default='unet');p.add_argument('--encoder',default='resnet34');p.add_argument('--encoder-weights',default='imagenet')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--workers',type=int,default=2);p.add_argument('--output',default='runs/main/best.pt')
    p.add_argument('--scheduler',choices=['cosine','plateau','none'],default='cosine');p.add_argument('--ce-weight',type=float,default=1.);p.add_argument('--dice-weight',type=float,default=1.)
    p.add_argument('--no-augmentation',action='store_true');p.add_argument('--max-train-samples',type=int,default=0);a=p.parse_args()
    seed_all(a.seed);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tr=ManifestSegmentationDataset(a.train_manifest,a.image_size,segmentation_transform(a.image_size,not a.no_augmentation))
    va=ManifestSegmentationDataset(a.val_manifest,a.image_size,segmentation_transform(a.image_size,False))
    if a.max_train_samples:tr.df=tr.df.iloc[:a.max_train_samples].reset_index(drop=True)
    batch=a.batch_size
    while True:
        try:
            tl=DataLoader(tr,batch_size=batch,shuffle=True,num_workers=a.workers,pin_memory=device.type=='cuda')
            vl=DataLoader(va,batch_size=batch,shuffle=False,num_workers=a.workers,pin_memory=device.type=='cuda')
            next(iter(tl));break
        except RuntimeError as e:
            if 'out of memory' not in str(e).lower() or batch==1:raise
            batch=max(1,batch//2);print(f'CUDA OOM: reducing batch size to {batch}',flush=True)
    ew=None if str(a.encoder_weights).lower() in {'none','null'} else a.encoder_weights
    model=build_model(a.architecture,a.encoder,ew).to(device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs) if a.scheduler=='cosine' else (torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=3,factor=.5) if a.scheduler=='plateau' else None)
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);(out.parent/'config.json').write_text(json.dumps(vars(a)|{'device':str(device),'batch_effective':batch},indent=2))
    rows=[];best=-1.;stale=0;print(f'START device={device} train={len(tr)} val={len(va)} batch={batch}',flush=True)
    for ep in range(1,a.epochs+1):
        t=time.time();lt,mt,_=epoch_run(model,tl,opt,device,True,scaler,a.ce_weight,a.dice_weight);lv,mv,cm=epoch_run(model,vl,opt,device,False,scaler,a.ce_weight,a.dice_weight)
        lr=float(opt.param_groups[0]['lr']);row={'epoch':ep,'train_loss':lt,'val_loss':lv,'train_pixel_accuracy':mt['pixel_accuracy'],'val_pixel_accuracy':mv['pixel_accuracy'],'val_mean_iou':mv['mean_iou'],'val_weed_iou':mv['weed_iou'],'val_weed_precision':mv['weed_precision'],'val_weed_recall':mv['weed_recall'],'val_weed_f1':mv['weed_f1'],'learning_rate':lr,'seconds':time.time()-t}
        rows.append(row);pd.DataFrame(rows).to_csv(out.parent/'history.csv',index=False)
        if row['val_weed_f1']>best:
            best=row['val_weed_f1'];stale=0
            torch.save({'state_dict':model.state_dict(),'architecture':a.architecture,'encoder':a.encoder,'num_classes':3,'image_size':a.image_size,'epoch':ep,'metrics':row,'confusion_matrix':cm.tolist()},out)
        else:stale+=1
        np.savetxt(out.parent/'confusion_matrix.csv',cm,delimiter=',',fmt='%d');save_plots(rows,out.parent)
        if sched:sched.step(lv) if a.scheduler=='plateau' else sched.step()
        print(f"Epoch {ep:02d}/{a.epochs} | train_loss={lt:.4f} val_loss={lv:.4f} | train_acc={mt['pixel_accuracy']:.4f} val_acc={mv['pixel_accuracy']:.4f} | mIoU={mv['mean_iou']:.4f} weed_IoU={mv['weed_iou']:.4f} weed_F1={mv['weed_f1']:.4f} P={mv['weed_precision']:.4f} R={mv['weed_recall']:.4f} | LR={lr:.2e} | {row['seconds']:.1f}s",flush=True)
        if stale>=a.patience:print('Early stopping',flush=True);break
    (out.parent/'summary.json').write_text(json.dumps({'best_val_weed_f1':best,'epochs_completed':len(rows),'device':str(device)},indent=2))
    print(f'FINISHED best weed F1={best:.4f} checkpoint={out}',flush=True)

if __name__=='__main__':main()
