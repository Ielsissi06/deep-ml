import numpy as np

def roll(a: np.ndarray) -> np.ndarray:
    """Circular left shift by one."""
    n = len(a)
    b = a[0]
    for i in range(n-1):
        a[i] = a[i+1]
    a[n-1] = b
    return a
