from __future__ import annotations
import numpy as np

def confusion_matrix_np(y_true,y_pred,num_classes=3):
    y_true=np.asarray(y_true).reshape(-1); y_pred=np.asarray(y_pred).reshape(-1)
    valid=(y_true>=0)&(y_true<num_classes)&(y_pred>=0)&(y_pred<num_classes)&(y_true!=255)
    return np.bincount(num_classes*y_true[valid].astype(int)+y_pred[valid].astype(int),minlength=num_classes**2).reshape(num_classes,num_classes)

def metrics_from_confusion(cm):
    cm=np.asarray(cm,dtype=np.float64); tp=np.diag(cm); fp=cm.sum(0)-tp; fn=cm.sum(1)-tp
    den=tp+fp+fn; iou=np.divide(tp,den,out=np.zeros_like(tp),where=den>0)
    dden=2*tp+fp+fn; dice=np.divide(2*tp,dden,out=np.zeros_like(tp),where=dden>0)
    precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)
    recall=np.divide(tp,tp+fn,out=np.zeros_like(tp),where=(tp+fn)>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros_like(tp),where=(precision+recall)>0)
    present=den>0
    return {"per_class_iou":iou.tolist(),"per_class_dice":dice.tolist(),"per_class_precision":precision.tolist(),
            "per_class_recall":recall.tolist(),"per_class_f1":f1.tolist(),
            "mean_iou":float(iou[present].mean()) if present.any() else 0.0,
            "weed_iou":float(iou[2]),"weed_precision":float(precision[2]),"weed_recall":float(recall[2]),
            "weed_f1":float(f1[2]),"pixel_accuracy":float(tp.sum()/max(cm.sum(),1)),"confusion_matrix":cm.astype(int).tolist()}
