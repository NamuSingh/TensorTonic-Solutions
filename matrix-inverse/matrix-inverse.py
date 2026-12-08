import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    A = np.array(A, dtype=float)

    n = A.shape[0]

    I = np.eye(n)

    augmented = np.hstack((A, I))

    for i in range(n):

        # Find the row with the largest pivot
        pivot_row = i + np.argmax(np.abs(augmented[i:, i]))

        # Swap rows
        augmented[[i, pivot_row]] = augmented[[pivot_row, i]]

        # Check for a singular matrix
        if np.isclose(augmented[i, i], 0):
            return None

        # Normalize the pivot row
        augmented[i] = augmented[i] / augmented[i, i]

        # Eliminate other values in the pivot column
        for j in range(n):
            if j != i:
                augmented[j] = (
                    augmented[j] - augmented[j, i] * augmented[i]
                )

    # Extract the inverse matrix
    return augmented[:, n:]