import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    wsum = np.array(features) @ np.array(weights) + bias
    probabilities = 1 / (1 + np.exp(-wsum))
    mse = np.mean((probabilities - labels)**2)

    return np.round(probabilities, 4).tolist(), np.round(mse, 4).tolist()