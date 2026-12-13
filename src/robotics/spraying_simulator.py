from __future__ import annotations
import numpy as np
from scipy.ndimage import binary_dilation

def simulate_spraying(prediction,probabilities,confidence=.8,uncertainty=None,uncertainty_threshold=.45,crop_buffer=3,ground_truth=None):
    pred=np.asarray(prediction);probs=np.asarray(probabilities)
    if probs.ndim!=3 or probs.shape[0]<3:raise ValueError('probabilities must be [classes,H,W]')
    if pred.shape!=probs.shape[1:]:raise ValueError('prediction and probability sizes differ')
    weed_conf=probs[2]>=confidence;crop=pred==1
    crop_safe=binary_dilation(crop,iterations=max(0,int(crop_buffer))) if crop_buffer else crop
    uncertain=np.zeros(pred.shape,bool) if uncertainty is None else np.asarray(uncertainty)>=uncertainty_threshold
    reinspect=uncertain & (weed_conf| (pred==2))
    spray=weed_conf & ~crop_safe & ~uncertain
    result={'spray_mask':spray,'reinspect_mask':reinspect,'no_spray_mask':~(spray|reinspect),
            'spray_pixels':int(spray.sum()),'reinspect_pixels':int(reinspect.sum()),
            'crop_buffer_pixels':int(crop_safe.sum())}
    if ground_truth is not None:
        gt=np.asarray(ground_truth);weed=gt==2;crop_gt=gt==1
        result.update({'missed_weed_pixels':int((weed&~spray).sum()),'false_spray_pixels':int((spray&~weed).sum()),
                       'crop_overlap_pixels':int((spray&crop_gt).sum())})
    return result
