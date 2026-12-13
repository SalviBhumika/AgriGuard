import numpy as np
from src.evaluation.metrics import confusion_matrix_np,metrics_from_confusion

def test_confusion_ignores_255():
    y=np.array([[0,1,2,255]]);p=np.array([[0,2,2,1]])
    cm=confusion_matrix_np(y,p)
    assert cm.tolist()==[[1,0,0],[0,0,1],[0,0,1]]

def test_metrics_finite_when_class_not_predicted():
    m=metrics_from_confusion(np.array([[9,1,0],[2,3,0],[4,1,0]]))
    assert np.isfinite(m['weed_f1'])
    assert m['weed_f1']==0
