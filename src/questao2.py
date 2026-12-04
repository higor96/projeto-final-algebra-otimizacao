import numpy as np

from data import X_DATA, X_QUERY, Y_PRICE, design_matrix
from questao1 import distances, knn_regress


def rank(M, tol=1e-10):
    # Gaussian elimination with partial pivoting; the rank is the number of pivots
    R = M.astype(float).copy()
    r = 0
    for c in range(R.shape[1]):
        if r == R.shape[0]:
            break
        p = r + np.argmax(np.abs(R[r:, c]))
        if abs(R[p, c]) < tol:
            continue
        R[[r, p]] = R[[p, r]]
        R[r + 1 :] -= np.outer(R[r + 1 :, c] / R[r, c], R[r])
        r += 1
    return r


def main():
    np.set_printoptions(precision=6, suppress=True)
    print("== Questão 2 ==")

    X = design_matrix(X_DATA)
    Xy = np.column_stack([X, Y_PRICE])
    print(f"rk(X) = {rank(X)}, rk([X|y]) = {rank(Xy)}, det do menor 4x4 = {np.linalg.det(Xy[:4]):.4f}")
    assert rank(X) == np.linalg.matrix_rank(X) == 3
    assert rank(Xy) == np.linalg.matrix_rank(Xy) == 4

    X4 = np.column_stack([X, 2.5 * X_DATA[:, 0]])
    n = np.array([0, 2.5, 0, -1])
    w4 = np.linalg.lstsq(X4, Y_PRICE, rcond=None)[0]
    eigenvalues = np.linalg.eigvalsh(X4.T @ X4)
    print(f"rk(X4) = {rank(X4)}, autovalores de X4^T X4 = {eigenvalues} (o menor é {eigenvalues[0]:.1e})")
    print("w de norma mínima:", w4, " w + 3n:", w4 + 3 * n)
    diff = np.abs(X4 @ w4 - X4 @ (w4 + 3 * n)).max()
    print(f"diferença entre as previsões: {diff:.1e}")
    assert rank(X4) == 3

    w = np.linalg.solve(X.T @ X, X.T @ Y_PRICE)
    e = Y_PRICE - X @ w
    print("w =", w, " resíduo =", e, f" ||e||^2 = {e @ e:.6f}")
    print(f"||X^T e||_inf = {np.abs(X.T @ e).max():.1e}")
    assert np.allclose(w, [151043 / 233463, 382013 / 778210, -81 / 5276])
    assert np.allclose(w, np.linalg.lstsq(X, Y_PRICE, rcond=None)[0])
    assert np.abs(X.T @ e).max() < 1e-10

    y_linear = np.array([1, *X_QUERY]) @ w
    y_knn = knn_regress(distances(X_DATA, X_QUERY)["L2"], Y_PRICE, 3)
    print(f"previsão em x_novo: linear {y_linear:.4f}, 3-NN {y_knn:.4f}")


if __name__ == "__main__":
    main()
