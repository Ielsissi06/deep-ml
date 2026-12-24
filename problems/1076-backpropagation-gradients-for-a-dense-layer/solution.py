import numpy as np

def dense_backward(a_prev: np.ndarray, W: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    """
    Compute gradients of the squared-error cost w.r.t. W, b, and a_prev
    for a dense layer z = W @ a_prev + b followed by sigmoid activation.

    Args:
        a_prev: activations from previous layer, shape (K,)
        W: weight matrix, shape (J, K)
        b: bias vector, shape (J,)
        y: target vector, shape (J,)

    Returns:
        dict with keys 'dW' (J x K nested list), 'db' (list of length J),
        and 'da_prev' (list of length K).
    """
    z = W @ a_prev + b
    a = 1 / (1 + np.exp(-z))
    C = 0
    for i in range(len(y)):
        C += (a[i] - y[i])**2

    dCda = 2 * (a - y)
    dCdz = dCda * a * (1-a)
    db = dCdz * 1
    dW = np.outer(dCdz, a_prev)
    da_prev = W.T @ dCdz

    return {
        'dW': dW,
        'db': db,
        'da_prev': da_prev
    }



    
