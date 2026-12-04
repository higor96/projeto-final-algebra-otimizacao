import numpy as np

X_DATA = np.array(
    [
        [5.0, 30.0],
        [7.0, 38.0],
        [9.0, 40.0],
        [3.5, 19.0],
        [8.0, 15.0],
        [2.0, 35.0],
    ]
)
Y_PRICE = np.array([2.5, 3.8, 4.2, 1.9, 4.5, 1.2])
C_PROFILE = np.array([0, 0, 1, 0, 1, 0])
X_QUERY = np.array([6.0, 20.0])

A_MAT = np.array(
    [
        [1.0, 1.0],
        [0.0, 1.0],
        [1.0, 0.0],
    ]
)
Y_A = np.array([4.0, 1.0, 1.0])

B_MAT = np.array(
    [
        [2.0, 1.0, 3.0],
        [0.0, 2.0, 2.0],
        [1.0, 0.0, 1.0],
    ]
)
Y_B = np.array([5.0, 2.0, 1.0])


def design_matrix(X):
    return np.column_stack([np.ones(X.shape[0]), X])


def zscore(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return (X - mean) / std, mean, std
