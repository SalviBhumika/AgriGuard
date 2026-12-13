from __future__ import annotations
import numpy as np

def image_to_ground(points_xy,homography):
    pts=np.asarray(points_xy,dtype=float)
    H=np.asarray(homography,dtype=float)
    if pts.ndim!=2 or pts.shape[1]!=2:raise ValueError('points must be Nx2')
    if H.shape!=(3,3):raise ValueError('homography must be 3x3')
    h=np.c_[pts,np.ones(len(pts))]@H.T
    if np.any(np.isclose(h[:,2],0)):raise ValueError('homogeneous projection has zero denominator')
    return h[:,:2]/h[:,2:3]
