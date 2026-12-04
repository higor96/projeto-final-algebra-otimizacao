import numpy as np

from data import A_MAT, Y_A
from plots import plt, save


def svd_from_gram(A):
    eigenvalues, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigenvalues)[::-1]
    V = V[:, order]
    V = V * np.sign(V[0])  # same sign choice as the hand computation (first entry positive)
    s = np.sqrt(eigenvalues[order])
    U = A @ V / s
    return U, s, V


def plot_svd(A, U, s, V):
    t = np.linspace(0, 2 * np.pi, 300)
    circle = np.vstack([np.cos(t), np.sin(t)])
    ellipse = U.T @ A @ circle  # image of the circle, written in the basis u1, u2
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    axes[0].plot(*circle, "k", lw=1.2)
    axes[1].plot(*ellipse, "k", lw=1.2)
    for i, color in enumerate(["tab:red", "tab:blue"]):
        tip = s[i] * np.eye(2)[i]
        axes[0].annotate("", V[:, i], (0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
        axes[0].text(*(1.2 * V[:, i]), f"$v_{i + 1}$", color=color, ha="center", va="center")
        axes[1].annotate("", tip, (0, 0), arrowprops=dict(arrowstyle="->", color=color, lw=2))
        axes[1].text(*(tip + 0.08), rf"$\sigma_{i + 1} u_{i + 1}$", color=color)
    axes[0].set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), title="círculo unitário")
    axes[1].set(xlim=(-2.3, 2.3), ylim=(-1.6, 1.6), title="imagem do círculo pela matriz")
    axes[1].set(xlabel=r"coordenada em $u_1$", ylabel=r"coordenada em $u_2$")
    for ax in axes:
        ax.set_aspect("equal")
    save(fig, "q3_svd_circle")


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Questão 3 ==")

    A, y = A_MAT, Y_A
    n = np.array([1, -1, -1])
    print("n^T A =", n @ A, " n^T y =", n @ y)

    S = A.T @ A
    w = np.linalg.solve(S, A.T @ y)
    e = y - A @ w
    print("w =", w, " y_chapeu =", A @ w, " e =", e)
    print(f"||A^T e||_inf = {np.abs(A.T @ e).max():.1e}")
    assert np.allclose(w, [5 / 3, 5 / 3])
    assert np.allclose(w, np.linalg.lstsq(A, y, rcond=None)[0])
    assert np.abs(A.T @ e).max() < 1e-14

    U, s, V = svd_from_gram(A)
    print("autovalores de A^T A:", s**2, " valores singulares:", s)
    print("V =\n", V, "\nU =\n", U)
    print(f"kappa(S) = {s[0] ** 2 / s[1] ** 2:.4f}, kappa(A)^2 = {(s[0] / s[1]) ** 2:.4f}")
    assert np.allclose(s, np.linalg.svd(A, compute_uv=False))
    assert np.allclose(U @ np.diag(s) @ V.T, A)

    A_pinv = V @ np.diag(1 / s) @ U.T
    print("A+ =\n", A_pinv)
    assert np.allclose(A_pinv, np.linalg.pinv(A))

    A1 = s[0] * np.outer(U[:, 0], V[:, 0])
    print("A1 =\n", A1, f"\n||A - A1||_2 = {np.linalg.norm(A - A1, 2):.4f}")
    assert np.isclose(np.linalg.norm(A - A1, 2), s[1])

    O = U @ V.T
    P_polar = V @ np.diag(s) @ V.T
    print("O =\n", O, "\nP =\n", P_polar)
    assert np.allclose(O.T @ O, np.eye(2))
    assert np.all(np.linalg.eigvalsh(P_polar) >= 0)

    plot_svd(A, U, s, V)


if __name__ == "__main__":
    main()
