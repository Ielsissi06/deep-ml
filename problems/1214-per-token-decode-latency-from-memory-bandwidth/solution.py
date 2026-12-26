def estimate_decode_latency(num_params, bytes_per_param, bandwidth_bytes_per_s):
    # Return [latency_ms, tokens_per_sec]
    return [1000 * num_params * bytes_per_param / bandwidth_bytes_per_s, 
    1 / (num_params * bytes_per_param / bandwidth_bytes_per_s)]