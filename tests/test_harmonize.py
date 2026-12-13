import numpy as np
from PIL import Image
from src.data.harmonize_mask import convert_mask

def test_phenobench_ignore_partial(tmp_path):
    src=tmp_path/'raw.png';dst=tmp_path/'mapped.png'
    Image.fromarray(np.array([[0,1,2,3,4]],dtype=np.uint16)).save(src)
    convert_mask(src,dst,'phenobench','ignore')
    assert np.asarray(Image.open(dst)).tolist()==[[0,1,2,255,255]]

def test_phenobench_merge_partial(tmp_path):
    src=tmp_path/'raw.png';dst=tmp_path/'mapped.png'
    Image.fromarray(np.array([[0,1,2,3,4]],dtype=np.uint16)).save(src)
    convert_mask(src,dst,'phenobench','merge')
    assert np.asarray(Image.open(dst)).tolist()==[[0,1,2,1,2]]

def test_ewis1_rgb_mask(tmp_path):
    src=tmp_path/'raw.png';dst=tmp_path/'mapped.png'
    a=np.zeros((1,3,4),dtype=np.uint8);a[0,0]=[31,119,180,255];a[0,1]=[255,127,14,255];a[0,2]=[0,0,0,0]
    Image.fromarray(a).save(src);convert_mask(src,dst,'ewis1')
    assert np.asarray(Image.open(dst)).tolist()==[[1,2,0]]
