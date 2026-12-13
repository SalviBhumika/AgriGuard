import torch
import torch.nn.functional as F

def dice_loss(logits,targets,num_classes=3,ignore_index=255):
    probs=logits.softmax(1); valid=targets!=ignore_index; safe=targets.masked_fill(~valid,0)
    onehot=F.one_hot(safe.clamp(0,num_classes-1),num_classes).permute(0,3,1,2).float()
    valid=valid.unsqueeze(1).float(); probs=probs*valid; onehot=onehot*valid
    inter=(probs*onehot).sum((0,2,3)); den=probs.sum((0,2,3))+onehot.sum((0,2,3))
    score=(2*inter+1e-6)/(den+1e-6)
    return 1-score[1:].mean()

def combined_loss(logits,targets,ce_weight=1.,dice_weight=1.):
    ce=F.cross_entropy(logits,targets.long(),ignore_index=255)
    return ce_weight*ce+dice_weight*dice_loss(logits,targets)
