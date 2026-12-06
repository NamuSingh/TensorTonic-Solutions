import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    x = np.array(x)
    mean = np.mean(x)
    differences = x-mean
    squared = differences**2
    total = np.sum(squared)
    variance = total / (len(x) - 1)

    standard_deviation = np.sqrt(variance)

    return {
        "variance": variance,
        "standard_deviation": standard_deviation
    }