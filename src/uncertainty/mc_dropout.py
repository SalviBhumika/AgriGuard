from __future__ import annotations
import torch

def mc_predict(model,x,samples=20):
    if samples<2:raise ValueError('MC dropout needs at least two passes')
    original=model.training;model.eval()
    dropout=[]
    for m in model.modules():
        if isinstance(m,(torch.nn.Dropout,torch.nn.Dropout2d,torch.nn.Dropout3d)):m.train(True);dropout.append(m)
    probs=[]
    with torch.no_grad():
        for _ in range(samples):probs.append(model(x).softmax(1))
    for m in dropout:m.train(False)
    model.train(original)
    stack=torch.stack(probs);mean=stack.mean(0);entropy=-(mean.clamp_min(1e-8)*mean.clamp_min(1e-8).log()).sum(1)
    return {'mean_probability':mean,'predictive_entropy':entropy,'probability_variance':stack.var(0).mean(1)}
