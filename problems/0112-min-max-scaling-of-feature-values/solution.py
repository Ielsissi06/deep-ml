import numpy as np

def min_max(x: list[float]) -> list[float]:
    """
    Perform Min-Max normalization to scale values to [0, 1].
    
    Args:
        x: A list of numerical values
    
    Returns:
        A new list with values normalized to [0, 1]
    """
    mini = np.min(x)
    maxi = np.max(x)
    if (maxi == mini): return [0.0] * len(x)

    out = []
    for i in range(len(x)):
        out.append((x[i] - mini) / (maxi - mini))
    
    return out