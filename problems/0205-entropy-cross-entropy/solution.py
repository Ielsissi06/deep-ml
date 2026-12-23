import numpy as np
import math

def entropy_and_cross_entropy(P: list[float], Q: list[float]) -> tuple[float, float]:
    """
    Compute entropy of P and cross-entropy between P and Q.
    
    Args:
        P: True probability distribution
        Q: Predicted probability distribution
    
    Returns:
        Tuple of (entropy H(P), cross-entropy H(P,Q))
    """
    ent = 0
    cross = 0
    for p,q in zip(P,Q):
        if p == 0: continue
        ent -= p * math.log(p, math.exp(1))
        if q == 0: continue
        cross -= p * math.log(q, math.exp(1))
        
    
    return (ent, cross)

