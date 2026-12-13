from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from src.inference.predict import load_checkpoint,predict_image
COLORS=np.array([[0,0,0],[0,210,0],[240,60,30]],dtype=np.uint8)
def main():
    p=argparse.ArgumentParser();p.add_argument('--image',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--mask');p.add_argument('--out',default='results/visualizations/prediction.png');a=p.parse_args()
    model,ck,device=load_checkpoint(a.checkpoint);im=Image.open(a.image).convert('RGB');pred,prob=predict_image(im,model,device,ck['image_size'])
    rgb=np.asarray(im.resize((ck['image_size'],ck['image_size'])));overlay=(.55*rgb+.45*COLORS[pred]).astype(np.uint8)
    cols=4 if a.mask else 3;fig,ax=plt.subplots(1,cols,figsize=(4*cols,4));ax=np.asarray(ax).reshape(-1)
    ax[0].imshow(rgb);ax[0].set_title('Image');ax[1].imshow(COLORS[pred]);ax[1].set_title('Prediction');ax[2].imshow(overlay);ax[2].set_title('Overlay')
    if a.mask:ax[3].imshow(COLORS[np.asarray(Image.open(a.mask).resize((ck['image_size'],ck['image_size']),Image.Resampling.NEAREST))]);ax[3].set_title('Ground truth')
    for x in ax:x.axis('off')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(out,dpi=160);plt.close(fig);print(out)
if __name__=='__main__':main()
