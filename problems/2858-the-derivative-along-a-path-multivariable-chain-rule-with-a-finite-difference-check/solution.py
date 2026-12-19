import math


def path_derivative(grad_f, x, dx, y, dy, t):
    """[f_x * x'(t), f_y * y'(t), their sum] at the point (x(t), y(t)), each rounded to 4 decimals."""
    fx, fy = grad_f(x(t), y(t))
    return [round(fx*dx(t),4), round(fy*dy(t),4), round(fx*dx(t) + fy*dy(t),4)]


def numeric_path_derivative(f, x, y, t, h=1e-5):
    """Centered finite difference of g(t) = f(x(t), y(t)), rounded to 4 decimals."""
    if h <= 0: raise ValueError("h must be positive")
    ans = f(x(t+h), y(t+h)) - f(x(t-h), y(t-h))
    if (h == 0): ans = 0.0
    else: ans = ans / (2*h)
    return round(ans,4)


def chain_rule_check(f, grad_f, x, dx, y, dy, ts, h=1e-5, tol=1e-3):
    """(max_gap, passed): the largest |chain rule - finite difference| over ts, and whether it is <= tol."""
    if not ts: raise ValueError("ts cannot be empty")
    maxi = 0
    truth = 0
    for time in ts:
        path = path_derivative(grad_f, x , dx, y, dy, time)
        num_path = numeric_path_derivative(f, x, y, time, h)
        if (abs(path[2]-num_path) > maxi): maxi = abs(path[2]-num_path)
    
    truth = maxi <= tol
    return round(maxi, 4), truth
    


