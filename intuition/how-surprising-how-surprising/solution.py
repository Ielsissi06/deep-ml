import math

def uncertainty(chances):
    # chances: one chance per outcome, adding up to 1
    # return how uncertain the outcome is (0 = you already know)
    entropy = 0
    for prob in chances:
        if prob == 0: continue
        entropy -= prob * math.log(prob, 2)
    
    return entropy
