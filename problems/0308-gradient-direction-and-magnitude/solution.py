import numpy as np
import math

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    mag = 0
    for i in range(len(gradient)):
        mag += gradient[i] ** 2
    mag = math.sqrt(mag)

    if (mag == 0):
        ascent = [0 for x in gradient]
        descent = [0 for x in gradient]
    else:
        ascent = [x/mag for x in gradient]
        descent = [-x for x in ascent]

    return {
        "magnitude": mag, 
        "direction": ascent,
        "descent_direction": descent
        }