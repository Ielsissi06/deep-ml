import torch

def cross_entropy(logits, targets):
    soft = torch.logsumexp(logits, dim=-1, keepdim=True)
    log_probs = logits - soft

    R, C = log_probs.shape
    targs = []
    for i in range(R):
        for j in range(C):
            if targets[i] == j: targs.append(log_probs[i][j])
    
    sum = 0
    for t in targs:
        sum += t
    
    return -sum/len(targs)
    

