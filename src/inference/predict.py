from __future__ import annotations
from pathlib import Path
import numpy as np,torch
from PIL import Image
from src.models.build import build_model

def load_checkpoint(path,device=None):
    device=device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(path,map_location=device,weights_only=False)
    model=build_model(ck['architecture'],ck['encoder'],encoder_weights=None).to(device)
    model.load_state_dict(ck['state_dict']);model.eval()
    return model,ck,device

def predict_image(image,model,device,image_size=512):
    if not isinstance(image,Image.Image):image=Image.open(image)
    image=image.convert('RGB');resized=image.resize((image_size,image_size),Image.Resampling.BILINEAR)
    arr=np.asarray(resized,dtype=np.float32)/255.;arr=(arr-[.485,.456,.406])/[.229,.224,.225]
    x=torch.from_numpy(arr.transpose(2,0,1).copy()).float().unsqueeze(0).to(device)
    with torch.inference_mode():prob=model(x).softmax(1)[0].cpu().numpy()
    pred=prob.argmax(0).astype(np.uint8);return pred,prob
