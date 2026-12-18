import numpy as np
import math

def compute_chain_rule_gradient(functions: list[str], x: float) -> float:
    """
    Compute derivative of composite functions using chain rule.
    
    Args:
        functions: List of function names (applied right to left)
                  Available: 'square', 'sin', 'exp', 'log'
        x: Point at which to evaluate derivative
    
    Returns:
        Derivative value at x
    
    Example:
        ['sin', 'square'] represents sin(x²)
        ['exp', 'sin', 'square'] represents exp(sin(x²))
    """
    prime = 1
    reg = x
    for i in range(len(functions)-1, -1, -1):
        if functions[i] == 'square': 
            prime *= 2*reg
            reg = reg**2
        elif functions[i] == 'sin': 
            prime *= math.cos(reg)
            reg = math.sin(reg)
        elif functions[i] == 'exp': 
            prime *= math.exp(reg)
            reg = math.exp(reg)
        elif functions[i] == 'log': 
            prime *= 1 / reg
            reg = math.log(reg)
    
    return prime




