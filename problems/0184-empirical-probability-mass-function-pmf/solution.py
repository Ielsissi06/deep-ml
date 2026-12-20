import numpy as np

def empirical_pmf(samples):
    """
    Given an iterable of integer samples, return a list of (value, probability)
    pairs sorted by value ascending.
    """
    values, counts = np.unique(samples, return_counts=True)
    n = len(samples)
    pmf = []

    for val, count in zip(values, counts):
        prob = count / n
        pmf.append((val, prob))
    
    return pmf
