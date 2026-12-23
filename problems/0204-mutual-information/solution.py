import numpy as np
import math

def mutual_information(joint_prob: list[list[float]]) -> float:
    """
    Compute the mutual information between two random variables.
    
    Args:
        joint_prob: 2D joint probability distribution P(X,Y)
    
    Returns:
        Mutual information I(X;Y)
    """
    info = 0
    px = np.sum(joint_prob, axis=1)
    py = np.sum(joint_prob, axis=0)
    for i in range(len(joint_prob)):
        for j in range(len(joint_prob)):
            if (joint_prob[i][j] == 0): continue
            info += joint_prob[i][j] * math.log(joint_prob[i][j] / (px[i]*py[j]), math.exp(1))
    
    return info