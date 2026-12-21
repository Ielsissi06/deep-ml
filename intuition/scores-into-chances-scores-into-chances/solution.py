import numpy as np

import math

def chances(scores):
    sum = 0
    for i in range(len(scores)):
        sum += math.exp(scores[i])
    
    probs = []
    for x in scores:
        probs.append(math.exp(x)/sum)
    
    return probs
