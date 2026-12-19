import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """

    m, n = X.shape
    if method == 'batch': batch_size = m

    for i in range(n_epochs):
        for i in range(0, m, batch_size):
            X_batch = X[i:i + batch_size]
            guess = X_batch @ weights
            diff = guess - y[i:i + batch_size]
            gradL = 2 * (X_batch.T @ diff) / len(X_batch)
            weights = weights - learning_rate * gradL

    return weights.flatten()

