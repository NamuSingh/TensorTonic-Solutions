import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    """
    Returns a spatially averaged NumPy array with shape (C,) or (N, C).
    """
    if x.ndim==3:
        output = np.mean(x,axis=(1,2))

    elif x.ndim == 4:
        output = np.mean(x, axis=(2, 3))

    return output