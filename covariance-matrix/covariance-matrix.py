import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    X = np.array(X)

    N = X.shape[0]

    mean = np.mean(X, axis=0)

    X_centered = X - mean

    X_transposed = X_centered.T

    product = X_transposed @ X_centered

    covariance = product / (N - 1)

    return covariance