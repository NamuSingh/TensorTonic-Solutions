from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    mean = sum(x) / len(x)

    sorted_x = sorted(x)
    n = len(x)

    if n % 2 == 0:
        median = (sorted_x[n//2 - 1] + sorted_x[n//2]) / 2
    else:
        median = sorted_x[n//2]

    counts = Counter(x)
    max_count = max(counts.values())

    mode = float(counts.most_common(1)[0][0])

    return {
        "mean": mean,
        "median": median,
        "mode": mode
    }