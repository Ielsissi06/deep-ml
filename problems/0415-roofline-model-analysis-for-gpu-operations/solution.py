def roofline_analysis(peak_gflops: float, peak_bandwidth_gbs: float, operations: list) -> dict:
    """
    Perform Roofline Model analysis for GPU operations.

    Args:
        peak_gflops: Peak compute throughput in GFLOPS
        peak_bandwidth_gbs: Peak memory bandwidth in GB/s
        operations: List of dicts with keys 'name', 'flops', 'bytes'

    Returns:
        Dict with 'ridge_point' and 'operations' list containing
        per-operation analysis results.
    """
    result = {}

    ridge_point = peak_gflops / peak_bandwidth_gbs
    result['ridge_point'] = ridge_point
    
    ops = []
    for dict in operations:
        newdict = {}
        newdict['name'] = dict['name']
        newdict['operational_intensity'] = dict['flops'] / dict['bytes']
        newdict['attainable_gflops'] = min(peak_gflops, peak_bandwidth_gbs * newdict['operational_intensity'])
        newdict['bottleneck'] = 'compute-bound' if newdict['operational_intensity'] >= ridge_point else 'memory-bound'
        newdict['efficiency'] = (newdict['attainable_gflops'] / peak_gflops) * 100
        ops.append(newdict)
    result['operations'] = ops

    return result
            