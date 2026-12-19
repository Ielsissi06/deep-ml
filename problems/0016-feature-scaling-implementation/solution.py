import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    
    standardized_data = np.zeros((len(data), len(data[0])))
    normalized_data = np.zeros((len(data), len(data[0])))
    for j in range(len(data[0])):
        mean = np.mean(data[:, j])
        std_dev = np.std(data[:, j])
        mini = np.min(data[:, j])
        maxi = np.max(data[:, j])
        for i in range(len(data)):
            standardized_data[i][j] = (data[i][j] - mean) / std_dev
            normalized_data[i][j] = (data[i][j] - mini) / (maxi - mini)

    return standardized_data, normalized_data