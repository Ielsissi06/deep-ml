def compute_mfu(num_params: float, throughput_tokens_per_sec: float, peak_flops: float) -> float:
    """
    Args:
        num_params: number of model parameters
        throughput_tokens_per_sec: achieved training throughput (tokens/sec)
        peak_flops: theoretical peak FLOPS of the hardware
    Returns:
        MFU as a ratio of peak (0.5 means 50%), rounded to 4 decimals
    """
    return num_params * 6 * throughput_tokens_per_sec / peak_flops