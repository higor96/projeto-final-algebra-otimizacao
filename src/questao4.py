import numpy as np

from data import B_MAT as B
from data import Y_B as y
from plots import plt, save


def residual(beta):
    return B @ beta - y


def loss(beta, lam=0.0):
    r = residual(beta)
    return r @ r + lam * beta @ beta


def gradient(beta, lam=0.0):
    return 2 * B.T @ (B @ beta - y) + 2 * lam * beta


def gradient_by_hand(beta):
    r1, r2, r3 = B @ beta - y
    return np.array([4 * r1 + 2 * r3, 2 * r1 + 4 * r2, 6 * r1 + 4 * r2 + 2 * r3])


def central_difference(f, beta, h):
    return np.array([(f(beta + h * e) - f(beta - h * e)) / (2 * h) for e in np.eye(len(beta))])


def ridge(lam):
    return np.linalg.solve(B.T @ B + lam * np.eye(3), B.T @ y)


def plot_valley(beta_star, beta_ridge, n):
    t = np.linspace(-2, 2, 201)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    axes[0].plot(t, [loss(beta_star + ti * n) for ti in t], lw=2, label=r"$L(\beta^* + t\,n)$")
    axes[0].plot(t, [loss(beta_ridge + ti * n, lam=1) for ti in t], lw=2, label=r"$L_\lambda(\beta_\lambda + t\,n)$, $\lambda=1$")
    axes[0].set(xlabel="$t$", ylabel="perda")
    axes[0].legend()

    plain = np.clip(np.linalg.eigvalsh(2 * B.T @ B), 0, None)
    regularized = np.linalg.eigvalsh(2 * (B.T @ B + np.eye(3)))
    x = np.arange(3)
    axes[1].bar(x - 0.18, plain, width=0.36, label=r"$2\mathcal{B}^T\mathcal{B}$")
    axes[1].bar(x + 0.18, regularized, width=0.36, label=r"$2(\mathcal{B}^T\mathcal{B} + I)$")
    for xi, a, b in zip(x, plain, regularized):
        axes[1].text(xi - 0.18, a + 0.8, f"{a:.0f}", ha="center", fontsize=8)
        axes[1].text(xi + 0.18, b + 0.8, f"{b:.0f}", ha="center", fontsize=8)
    axes[1].set_xticks(x, [r"$\mu_3$", r"$\mu_2$", r"$\mu_1$"])
    axes[1].set_ylabel("autovalor da Hessiana")
    axes[1].legend()
    save(fig, "q4_flat_valley_ridge")


def plot_finite_difference(steps, errors, beta0):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.loglog(steps, errors, "o-", ms=3, lw=1.2, label="erro observado")
    ax.loglog(steps, np.finfo(float).eps * loss(beta0) / steps, "k--", lw=1, label=r"$\epsilon_{máq}\,L(\beta_0)/h$")
    ax.axvline(1e-5, color="tab:red", ls=":", lw=1)
    ax.invert_xaxis()
    ax.set(xlabel="$h$", ylabel=r"$\max_j |\,\mathrm{DF}_j - \partial L/\partial\beta_j\,|$")
    ax.legend()
    save(fig, "q4_finite_difference")


def main():
    np.set_printoptions(precision=6, suppress=True)
    print("== Questão 4 ==")

    beta0 = np.ones(3)
    g0 = gradient(beta0)
    print(f"L(beta0) = {loss(beta0)}, gradiente termo a termo = {gradient_by_hand(beta0)}, 2B^T r = {g0}")
    print(f"||grad|| = {np.linalg.norm(g0):.4f}, direção de maior descida = {-g0 / np.linalg.norm(g0)}")
    assert loss(beta0) == 6 and np.allclose(g0, [6, 10, 16])
    assert np.allclose(gradient_by_hand(beta0), g0)

    # numerical Jacobian of the residual; row j is the derivative with respect to beta_j
    J = central_difference(residual, np.array([0.3, -1.2, 2.0]), 1e-5)
    assert np.allclose(J, B.T)

    print("autovalores de 2B^T B:", np.linalg.eigvalsh(2 * B.T @ B))

    n = np.array([1.0, 1.0, -1.0])
    beta_star = np.array([37, 23, 0]) / 21
    print("B n =", B @ n, " beta* =", beta_star, " norma mínima =", np.linalg.pinv(B) @ y)
    assert np.allclose(B @ n, 0)
    assert np.allclose(np.linalg.pinv(B) @ y, np.array([17, 3, 20]) / 21)

    t = np.linspace(-2, 2, 9)
    valley = np.array([loss(beta_star + ti * n) for ti in t])
    print(f"L ao longo do vale: {valley[0]:.15f} (variação {np.ptp(valley):.1e})")
    assert np.isclose(valley[0], 16 / 21) and np.ptp(valley) < 1e-13

    beta_ridge = ridge(1)
    rise = np.array([loss(beta_ridge + ti * n, lam=1) for ti in t]) - loss(beta_ridge, lam=1)
    print("Ridge (lambda = 1):", beta_ridge, f" L = {loss(beta_ridge, lam=1):.4f}")
    print("autovalores de 2(B^T B + I):", np.linalg.eigvalsh(2 * (B.T @ B + np.eye(3))))
    assert np.allclose(beta_ridge, [31 / 44, 9 / 44, 10 / 11])
    assert np.allclose(rise, 3 * t**2)

    steps = np.logspace(-1, -13, 61)
    errors = np.array([np.abs(central_difference(loss, beta0, h) - g0).max() for h in steps])
    error_h5 = np.abs(central_difference(loss, beta0, 1e-5) - g0).max()
    print(f"diferença central com h = 1e-5: erro {error_h5:.2e}")
    for h, err in zip(steps[::10], errors[::10]):
        print(f"  h = {h:.0e}: erro {err:.1e}")

    plot_valley(beta_star, beta_ridge, n)
    plot_finite_difference(steps, errors, beta0)


if __name__ == "__main__":
    main()
