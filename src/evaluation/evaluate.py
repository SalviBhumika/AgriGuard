from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from src.data.manifest_dataset import ManifestSegmentationDataset
from src.data.transforms import segmentation_transform
from src.models.build import build_model
from src.evaluation.metrics import confusion_matrix_np,metrics_from_confusion
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--image-size',type=int,default=512);p.add_argument('--batch-size',type=int,default=1);p.add_argument('--output-dir',default='results/eval');a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');ck=torch.load(a.checkpoint,map_location=device,weights_only=False)
    model=build_model(ck['architecture'],ck['encoder'],encoder_weights=None).to(device);model.load_state_dict(ck['state_dict']);model.eval()
    ds=ManifestSegmentationDataset(a.manifest,a.image_size,segmentation_transform(a.image_size,False));loader=DataLoader(ds,batch_size=a.batch_size,shuffle=False)
    cm=np.zeros((3,3),np.int64);lat=[]
    with torch.inference_mode():
        for x,y in loader:
            x=x.to(device);t=time.perf_counter();z=model(x)
            if device.type=='cuda':torch.cuda.synchronize()
            lat.append((time.perf_counter()-t)/len(x));cm+=confusion_matrix_np(y.numpy(),z.argmax(1).cpu().numpy())
    m=metrics_from_confusion(cm);m.update({'samples':len(ds),'device':str(device),'mean_latency_s':float(np.mean(lat)),'fps':float(1/np.mean(lat)),'parameters':sum(p.numel() for p in model.parameters())})
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);(out/'metrics.json').write_text(json.dumps(m,indent=2));np.savetxt(out/'confusion_matrix.csv',cm,delimiter=',',fmt='%d')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5,4));im=ax.imshow(cm,cmap='Blues');ax.set_xticks(range(3),['background','crop','weed']);ax.set_yticks(range(3),['background','crop','weed']);ax.set(xlabel='Predicted',ylabel='Truth',title='Confusion matrix')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=160);plt.close(fig);print(json.dumps(m,indent=2))
if __name__=='__main__':main()
