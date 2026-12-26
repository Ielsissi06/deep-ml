def attention_memory_flops(B: int, h: int, N: int, d: int, bytes_per_element: int = 2) -> dict:
    """
    Compute memory traffic and FLOPs for standard self-attention.

    Args:
        B: Batch size
        h: Number of attention heads
        N: Sequence length
        d: Head dimension
        bytes_per_element: Bytes per element (e.g., 2 for FP16, 4 for FP32)

    Returns:
        dict with keys:
            'qk_flops': int - FLOPs for Q @ K^T
            'softmax_flops': int - FLOPs for softmax
            'pv_flops': int - FLOPs for P @ V
            'total_flops': int - Total FLOPs
            'memory_bytes': int - Total memory traffic in bytes
            'arithmetic_intensity': float - FLOPs per byte, rounded to 2 decimal places
    """
    # bytes per head = 4bN(N+d)
    # *h for all heads
    # *B for all sequences
    # flops per matmul = 2NNd
    # + 5NN flops for softmax
    # + 2NNd
    # total = Bh(4d + 5)NN

    step1 = 2 * N * N * d * B * h
    step2 = 5 * N * N * B * h
    step3 = step1

    bytes = (4*bytes_per_element*h*B) * (N*(N+d))
    flops = step1 + step2 + step3
    #flops = B * h * N * N * (4*d + 5)

    intense = round(flops / bytes, 2)
    
    return {
        'qk_flops': step1, 
        'softmax_flops': step2, 
        'pv_flops': step3, 
        'total_flops': flops, 
        'memory_bytes': bytes, 
        'arithmetic_intensity': intense
        }







