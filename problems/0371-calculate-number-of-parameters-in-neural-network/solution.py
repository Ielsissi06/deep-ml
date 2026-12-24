def calculate_parameters(layers: list[dict]) -> int:
    """
    Calculate the total number of trainable parameters in a neural network.

    Args:
        layers: List of dictionaries, each describing a layer.

    Returns:
        Total number of trainable parameters (int).
    """
    params = 0
    for i in range(len(layers)):
        if layers[i]['type'] == 'dense':
            params += layers[i]['input_size'] * layers[i]['output_size'] + layers[i].get('bias', True) * layers[i]['output_size']
        else: 
            params += layers[i]['out_channels'] * (layers[i]['in_channels'] * layers[i]['kernel_size']**2 + layers[i].get('bias', True))

    return params