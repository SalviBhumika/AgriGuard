from __future__ import annotations
import base64,io,os
from fastapi import FastAPI,File,HTTPException,UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
from src.inference.predict import load_checkpoint,predict_image
app=FastAPI(title='AgriGuard Inference API',version='0.2.0')
MODEL=None;CK=None;DEVICE=None
@app.on_event('startup')
def startup():
    global MODEL,CK,DEVICE
    path=os.getenv('AGRIGUARD_CHECKPOINT','runs/main/best.pt')
    if os.path.exists(path):MODEL,CK,DEVICE=load_checkpoint(path)
@app.get('/health')
def health():return {'status':'ok','model_loaded':MODEL is not None}
@app.post('/predict')
async def predict(file:UploadFile=File(...)):
    if MODEL is None:raise HTTPException(503,'Model checkpoint not configured. Set AGRIGUARD_CHECKPOINT.')
    try:
        image=Image.open(io.BytesIO(await file.read())).convert('RGB')
        mask,prob=predict_image(image,MODEL,DEVICE,CK['image_size'])
        out=io.BytesIO();Image.fromarray(mask).save(out,format='PNG')
        encoded=base64.b64encode(out.getvalue()).decode('ascii')
        counts={str(i):int((mask==i).sum()) for i in range(3)}
        return JSONResponse({'classes':{'0':'background','1':'crop','2':'weed'},'pixel_counts':counts,'mask_png_base64':encoded})
    except Exception as e:raise HTTPException(400,str(e))
