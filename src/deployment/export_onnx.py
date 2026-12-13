from __future__ import annotations
import argparse,torch
from src.inference.predict import load_checkpoint
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--out',default='runs/model.onnx');p.add_argument('--opset',type=int,default=17);a=p.parse_args()
    model,ck,device=load_checkpoint(a.checkpoint);model.eval();x=torch.randn(1,3,ck['image_size'],ck['image_size'],device=device)
    torch.onnx.export(model,x,a.out,input_names=['image'],output_names=['logits'],dynamic_axes={'image':{0:'batch'},'logits':{0:'batch'}},opset_version=a.opset)
    print(a.out)
if __name__=='__main__':main()
