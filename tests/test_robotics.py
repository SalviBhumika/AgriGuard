import numpy as np
from src.robotics.coordinate_mapping import image_to_ground
from src.robotics.spraying_simulator import simulate_spraying

def test_homography_identity():
    pts=np.array([[0,0],[10,20]],dtype=float)
    assert np.allclose(image_to_ground(pts,np.eye(3)),pts)

def test_spray_never_overlaps_crop_buffer():
    pred=np.zeros((16,16),dtype=np.uint8);pred[7,7]=1;pred[7,9]=2
    probs=np.zeros((3,16,16),dtype=float);probs[0]=.05;probs[1]=.05;probs[2]=.9;probs[1,7,7]=.9
    out=simulate_spraying(pred,probs,confidence=.7,crop_buffer=2)
    assert out['spray_mask'][7,9] == 0
