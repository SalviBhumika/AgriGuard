from __future__ import annotations
import torch
from torch import nn

class ConvBlock(nn.Module):
    def __init__(self,cin,cout):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(cin,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True),
                               nn.Conv2d(cout,cout,3,padding=1,bias=False),nn.BatchNorm2d(cout),nn.ReLU(inplace=True))
    def forward(self,x): return self.net(x)

class TinyUNet(nn.Module):
    """Dependency-light smoke-test model. Not the research baseline."""
    def __init__(self,n=3,b=16):
        super().__init__(); self.e1=ConvBlock(3,b); self.e2=ConvBlock(b,b*2); self.e3=ConvBlock(b*2,b*4)
        self.pool=nn.MaxPool2d(2); self.mid=ConvBlock(b*4,b*8); self.d3=ConvBlock(b*12,b*4)
        self.d2=ConvBlock(b*6,b*2); self.d1=ConvBlock(b*3,b); self.out=nn.Conv2d(b,n,1)
    def forward(self,x):
        import torch.nn.functional as F
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); z=self.mid(self.pool(c))
        z=F.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False); z=self.d3(torch.cat([z,c],1))
        z=F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False); z=self.d2(torch.cat([z,b],1))
        z=F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False); z=self.d1(torch.cat([z,a],1))
        return self.out(z)

def build_model(architecture='unet',encoder_name='resnet34',encoder_weights='imagenet',num_classes=3):
    if architecture in {'tiny_unet','smoke_unet'}: return TinyUNet(num_classes)
    try: import segmentation_models_pytorch as smp
    except ImportError as e: raise RuntimeError('Install requirements.txt; segmentation-models-pytorch is needed for ResNet baselines') from e
    args=dict(encoder_name=encoder_name,encoder_weights=encoder_weights,in_channels=3,classes=num_classes,activation=None)
    if architecture=='unet': return smp.Unet(**args)
    if architecture in {'deeplabv3plus','deeplabv3+'}: return smp.DeepLabV3Plus(**args)
    raise ValueError(f'Unsupported architecture {architecture}')
