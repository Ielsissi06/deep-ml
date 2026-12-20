def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    total = 0
    found = 0
    for X, Y in data:
      if (X == x):
        total += 1
        if (Y == y):
          found += 1
    
    if total == 0: return 0.0
    return found / total