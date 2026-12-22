import math

def cross_entropy_derivative(logits: list[float], target: int) -> list[float]:
    """
    Compute the derivative of cross-entropy loss with respect to logits.
    
    Args:
        logits: Raw model outputs (before softmax)
        target: Index of the true class (0-indexed)
        
    Returns:
        Gradient vector where gradient[i] = dL/d(logits[i])
    """
    soft = []
    denom = 0
    for i in range(len(logits)):
        soft.append(math.exp(logits[i]-max(logits)))
        denom += math.exp(logits[i]-max(logits))
    
    for i in range(len(soft)):
        soft[i] /= denom
    
    for i in range(len(soft)):
        if i == target: soft[i] -= 1

    return soft

