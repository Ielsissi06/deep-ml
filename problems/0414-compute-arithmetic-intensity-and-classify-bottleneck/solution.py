def compute_arithmetic_intensity(flops: float, bytes_accessed: float, peak_performance: float, peak_bandwidth: float) -> dict:
    """
    Analyze a computational kernel using the Roofline Model.
    
    Args:
        flops: Total floating-point operations of the kernel
        bytes_accessed: Total bytes transferred to/from memory
        peak_performance: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)
    
    Returns:
        Dictionary with arithmetic_intensity, ridge_point, bottleneck,
        achieved_performance, and utilization_percent
    """
    AI = flops / bytes_accessed
    R = peak_performance / peak_bandwidth
    if (AI < R): bottleneck = 'memory-bound'
    else: bottleneck = 'compute-bound'
    perf = min(AI * peak_bandwidth, peak_performance)

    return {
        'arithmetic_intensity': AI,
        'ridge_point': R,
        'bottleneck': bottleneck,
        'achieved_performance': perf,
        'utilization_percent': (perf / peak_performance) * 100
    }