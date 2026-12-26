import numpy as np

def calculate_latency_percentiles(latencies: list[float]) -> dict[str, float]:
    """
    Calculate P50, P95, and P99 latency percentiles.
    
    Args:
        latencies: List of latency measurements
    
    Returns:
        Dictionary with keys 'P50', 'P95', 'P99' containing
        the respective percentile values rounded to 4 decimal places
    """
    if len(latencies) == 0: return {'P50': 0.0, 'P95': 0.0, 'P99': 0.0}

    result = {}
    result['P50'] = round(float(np.percentile(latencies, 50)), 3)
    result['P95'] = round(float(np.percentile(latencies, 95)), 3)
    result['P99'] = round(float(np.percentile(latencies, 99)), 3)
    return result