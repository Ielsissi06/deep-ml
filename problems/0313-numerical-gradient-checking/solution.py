import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    array = []
    err = 0
    for i in range(len(x)):
        x_min = x.copy()
        x_min[i] -= epsilon
        x_plus = x.copy()
        x_plus[i] += epsilon
        num = f(x_plus) - f(x_min)
        num = num / (2 * epsilon)
        array.append(num)
    
    num_norm = np.linalg.norm(array)
    an_norm = np.linalg.norm(analytical_grad)
    if (num_norm == 0 and an_norm == 0): err = 0
    else:
        err = np.linalg.norm(np.array(array) - analytical_grad) / (num_norm + an_norm)

    return (array, err)