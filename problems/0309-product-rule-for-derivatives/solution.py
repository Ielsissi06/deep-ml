import numpy as np

def product_rule_derivative(f_coeffs: list, g_coeffs: list) -> list:
    """
    Compute the derivative of the product of two polynomials.
    
    Args:
        f_coeffs: Coefficients of polynomial f, where f_coeffs[i] is the coefficient of x^i
        g_coeffs: Coefficients of polynomial g, where g_coeffs[i] is the coefficient of x^i
    
    Returns:
        Coefficients of (f*g)' as a list of floats rounded to 4 decimal places
    """
    if (len(f_coeffs) == 1 and len(g_coeffs) == 1): return [0]

    product = [0] * (len(f_coeffs) + len(g_coeffs) - 1)
    for i in range(len(f_coeffs)):
        for j in range(len(g_coeffs)):
            product[i+j] += f_coeffs[i] * g_coeffs[j]
    
    deriv = [0] * (len(product) - 1)
    for i in range(1,len(product)):
        deriv[i-1] = product[i] * i

    return deriv
    