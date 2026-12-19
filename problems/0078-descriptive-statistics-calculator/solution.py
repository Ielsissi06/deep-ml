import numpy as np
import math

def descriptive_statistics(data: list | np.ndarray) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset.
    
    Args:
        data: List or numpy array of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    
    mean = 0
    n = len(data)
    for i in range(n):
        mean += data[i]
    
    mean = mean / n
    if n % 2 == 1: median = data[n//2]
    else: median = (data[n//2] + data[n//2 - 1]) / 2

    values, counts = np.unique(data, return_counts=True)
    index = np.argmax(counts)
    mode = values[index]

    variance = 0
    for i in range(n):
        variance += (data[i] - mean)**2
    variance /= n
    standard_deviation = math.sqrt(variance)

    perc25 = np.percentile(data, 25)
    perc50 = median
    perc75 = np.percentile(data, 75)
    iqr = perc75 - perc25

    return {
        'mean': mean,
        'median': median,
        'mode': mode,
        'variance': variance,
        'standard_deviation': standard_deviation,
        '25th_percentile': perc25,
        '50th_percentile': perc50, 
        '75th_percentile': perc75, 
        'interquartile_range': iqr
    }

