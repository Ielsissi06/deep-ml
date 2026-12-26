import numpy as np

def decompose_latency(stage_latencies: dict, percentiles: list) -> dict:
    """
    Decompose end-to-end inference latency into component stages.
    
    Args:
        stage_latencies: dict mapping stage name -> np.ndarray of latency measurements (ms)
        percentiles: list of percentile values to compute (e.g., [50, 95, 99])
    
    Returns:
        Dictionary with keys: 'e2e_mean', 'e2e_percentiles', 'stage_stats',
                               'bottleneck', 'stage_pct'
    """
    e2e_mean = 0
    e2e_percentiles = {}
    stage_stats = {}
    max = 0
    maxkey = ""

    for key in stage_latencies:
        e2e_mean += np.mean(stage_latencies[key])
        if (np.mean(stage_latencies[key])) >= max:
            max = np.mean(stage_latencies[key])
            maxkey = key

        stage_stats[key] = {}
        stage_stats[key]['mean'] = round(np.mean(stage_latencies[key]), 2)
        stage_stats[key]['std'] = round(np.std(stage_latencies[key]), 2)

        stage_stats[key]['percentiles'] = {}
        for perc in percentiles:
            if perc not in e2e_percentiles: e2e_percentiles[perc] = 0
            e2e_percentiles[perc] += round(np.percentile(stage_latencies[key], perc), 2)
            stage_stats[key]['percentiles'][perc] = round(np.percentile(stage_latencies[key], perc), 2)

    result = {}
    result['e2e_mean'] = round(e2e_mean, 2)
    result['e2e_percentiles'] = e2e_percentiles
    result['stage_stats'] = stage_stats
    result['bottleneck'] = maxkey
    result['stage_pct'] = {}

    for key in stage_latencies:
        result['stage_pct'][key] = round(100 * stage_stats[key]['mean'] / e2e_mean, 2)

    return result