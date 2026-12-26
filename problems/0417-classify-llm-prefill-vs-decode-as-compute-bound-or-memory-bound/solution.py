def classify_llm_phases(num_params: int, sequence_length: int, batch_size: int, bytes_per_param: int, peak_flops: float, peak_bandwidth: float) -> dict:
    """
    Analyze prefill and decode phases of LLM inference using the Roofline Model.

    Args:
        num_params: Total number of model parameters
        sequence_length: Number of input tokens processed during prefill
        batch_size: Number of sequences processed in parallel during decode
        bytes_per_param: Memory footprint per parameter (e.g., 2 for FP16)
        peak_flops: Hardware peak compute throughput (FLOP/s)
        peak_bandwidth: Hardware peak memory bandwidth (bytes/s)

    Returns:
        Dictionary containing ridge_point and analysis dicts for 'prefill' and 'decode',
        each with total_flops, memory_bytes, arithmetic_intensity, bottleneck,
        achieved_flops, and utilization_percent.
    """
    
    result = {}
    result['ridge_point'] = peak_flops / peak_bandwidth
    
    prefill = {}
    prefill['total_flops'] = num_params * 2 * sequence_length
    prefill['memory_bytes'] = bytes_per_param * num_params
    prefill['arithmetic_intensity'] = prefill['total_flops'] / prefill['memory_bytes']
    prefill['bottleneck'] = 'compute-bound' if prefill['arithmetic_intensity'] >= result['ridge_point'] else 'memory-bound'
    prefill['achieved_flops'] = min(prefill['arithmetic_intensity'] * peak_bandwidth, peak_flops)
    prefill['utilization_percent'] = 100 * prefill['achieved_flops'] / peak_flops

    decode = {}
    decode['total_flops'] = num_params * 2 * batch_size
    decode['memory_bytes'] = bytes_per_param * num_params
    decode['arithmetic_intensity'] = decode['total_flops'] / decode['memory_bytes']
    decode['bottleneck'] = 'compute-bound' if decode['arithmetic_intensity'] >= result['ridge_point'] else 'memory-bound'
    decode['achieved_flops'] = min(decode['arithmetic_intensity'] * peak_bandwidth, peak_flops)
    decode['utilization_percent'] = 100 * decode['achieved_flops'] / peak_flops

    result['prefill'] = prefill
    result['decode'] = decode

    return result
