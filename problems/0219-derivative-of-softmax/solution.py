import math

def softmax_derivative(x: list[float]) -> list[list[float]]:
    """
    Compute the Jacobian matrix of the softmax function.
    
    Args:
        x: Input vector of real numbers
        
    Returns:
        Jacobian matrix J where J[i][j] = d(softmax_i)/d(x_j)
    """
    soft = []
    denom = 0
    for i in range(len(x)):
        soft.append(math.exp(x[i]-x[len(x)-1]))
        denom += math.exp(x[i]-x[len(x)-1])
    
    for i in range(len(soft)):
        soft[i] /= denom

    jacob = []
    for i in range(len(x)):
        row = []
        for j in range(len(x)):
            if (i == j): row.append(soft[i] * (1-soft[i]))
            else: row.append(-soft[i] * soft[j])
        jacob.append(row)
    
    return jacob
    



