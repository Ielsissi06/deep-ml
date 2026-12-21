def dice_statistics(n: int) -> tuple[float, float]:
    """
    Compute the expected value and variance of a fair n-sided die roll.

    Args:
        n (int): Number of sides of the die

    Returns:
        tuple: (expected_value, variance)
    """
    sum = 0
    for i in range(n):
        sum += i+1
    mean = sum / n

    sum = 0
    for i in range(n):
        sum += (i+1 - mean) ** 2
    variance = sum / n
    
    return (mean, variance)