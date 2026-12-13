from __future__ import annotations
import numpy as np
import torch

class BasicTransform:
    def __init__(self,size,training=False): self.size=size; self.training=training
    def __call__(self,image,mask):
        from PIL import Image,ImageEnhance
        im=Image.fromarray(image).resize((self.size,self.size),Image.Resampling.BILINEAR)
        ma=Image.fromarray(mask.astype(np.uint8)).resize((self.size,self.size),Image.Resampling.NEAREST)
        if self.training:
            if np.random.rand()<.5: im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT); ma=ma.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if np.random.rand()<.5: im=ImageEnhance.Brightness(im).enhance(float(np.random.uniform(.8,1.2)))
            if np.random.rand()<.5: im=ImageEnhance.Contrast(im).enhance(float(np.random.uniform(.8,1.2)))
        x=np.asarray(im,dtype=np.float32)/255.
        x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return {'image':torch.from_numpy(x.transpose(2,0,1).copy()).float(),'mask':torch.from_numpy(np.asarray(ma).astype(np.int64).copy())}

def segmentation_transform(image_size,training=False):
    try:
        import albumentations as A
        from albumentations.pytorch import ToTensorV2
        ops=[A.Resize(image_size,image_size)]
        if training:
            ops += [A.HorizontalFlip(p=.5),A.RandomBrightnessContrast(.2,.25,p=.7),A.HueSaturationValue(8,12,12,p=.25)]
        ops += [A.Normalize(mean=(.485,.456,.406),std=(.229,.224,.225)),ToTensorV2()]
        return A.Compose(ops)
    except ImportError:
        return BasicTransform(image_size,training)
