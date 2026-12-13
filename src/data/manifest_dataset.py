from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset

VALID={0,1,2,255}
class ManifestSegmentationDataset(Dataset):
    def __init__(self,manifest,image_size=512,transform=None):
        self.manifest_path=Path(manifest)
        if not self.manifest_path.is_file(): raise FileNotFoundError(self.manifest_path)
        self.df=pd.read_csv(self.manifest_path)
        if not {"image_path","mask_path"}.issubset(self.df.columns): raise ValueError("Manifest needs image_path, mask_path columns")
        if self.df.empty: raise ValueError("Manifest is empty")
        self.root=self.manifest_path.parent; self.image_size=int(image_size); self.transform=transform
    def __len__(self): return len(self.df)
    def _resolve(self,p):
        p=Path(str(p)); return p if p.is_absolute() else (self.root/p).resolve()
    def __getitem__(self,i):
        row=self.df.iloc[i]; ip=self._resolve(row.image_path); mp=self._resolve(row.mask_path)
        if not ip.is_file() or not mp.is_file(): raise FileNotFoundError(f"Missing pair row={i}: {ip} | {mp}")
        image=np.asarray(Image.open(ip).convert("RGB")); mask=np.asarray(Image.open(mp))
        if mask.ndim!=2: raise ValueError(f"Mask must be single-channel canonical labels: {mp}")
        ids=set(np.unique(mask).astype(int).tolist())
        if not ids.issubset(VALID): raise ValueError(f"Mask {mp} has unharmonised IDs {sorted(ids-VALID)}")
        if self.transform: out=self.transform(image=image,mask=mask); image,mask=out["image"],out["mask"]
        else:
            im=Image.fromarray(image).resize((self.image_size,self.image_size),Image.Resampling.BILINEAR)
            ma=Image.fromarray(mask.astype(np.uint8)).resize((self.image_size,self.image_size),Image.Resampling.NEAREST)
            arr=np.asarray(im,dtype=np.float32)/255.; arr=(arr-[.485,.456,.406])/[.229,.224,.225]
            image=torch.from_numpy(arr.transpose(2,0,1).copy()).float(); mask=torch.from_numpy(np.asarray(ma).astype(np.int64).copy())
        if not torch.is_tensor(image): image=torch.from_numpy(np.asarray(image)).permute(2,0,1).float()
        if not torch.is_tensor(mask): mask=torch.from_numpy(np.asarray(mask).astype(np.int64))
        return image.float(),mask.long()
