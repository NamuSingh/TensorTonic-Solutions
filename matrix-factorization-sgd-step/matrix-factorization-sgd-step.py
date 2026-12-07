import numpy as np

def matrix_factorization_sgd_step(U: list, V: list, r: float, lr: float, reg: float) -> list:
    """
    Returns the updated user and item vectors in a two-item list.
    """
    prediction = np.dot(U,V)
    error = r-prediction
    user_gradient = error*np.array(V)-reg*np.array(U)
    U_new = np.array(U)+lr*user_gradient
    item_gradient = error*np.array(U)-reg*np.array(V)
    V_new = np.array(V)+lr*item_gradient
    return U_new.tolist(),V_new.tolist()