import math

def softmax(scores: list[float]) -> list[float]:
    soft = []
    denom = 0
    for i in range(len(scores)):
        soft.append(math.exp(scores[i]-scores[len(scores)-1]))
        denom += math.exp(scores[i]-scores[len(scores)-1])
    
    for i in range(len(soft)):
        soft[i] /= denom

    return soft