import numpy as np

from plots import plt, save

LAMBDA = 10.0
W_TRUE = np.array([3.0, -2.0, 1.5, 0, 0, 0, 0, 0, 0, 0])


def make_problem(seed=7, n=50, noise=0.5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(W_TRUE)))
    y = X @ W_TRUE + noise * rng.standard_normal(n)
    return X, y


def soft_threshold(v, threshold):
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0)


def objective(w, X, y, lam):
    r = X @ w - y
    return 0.5 * r @ r + lam * np.abs(w).sum()


def ista(X, y, lam, steps):
    L = np.linalg.eigvalsh(X.T @ X)[-1]
    w = np.zeros(X.shape[1])
    path = [w]
    for _ in range(steps):
        w = soft_threshold(w - X.T @ (X @ w - y) / L, lam / L)
        path.append(w)
    return np.array(path)


def fista(X, y, lam, steps):
    L = np.linalg.eigvalsh(X.T @ X)[-1]
    w = z = np.zeros(X.shape[1])
    t = 1.0
    path = [w]
    for _ in range(steps):
        w_next = soft_threshold(z - X.T @ (X @ z - y) / L, lam / L)
        t_next = (1 + np.sqrt(1 + 4 * t**2)) / 2
        z = w_next + (t - 1) / t_next * (w_next - w)
        w, t = w_next, t_next
        path.append(w)
    return np.array(path)


def plot_bonus(w_ols, ista_path, fista_path, X, y):
    F_ista = np.array([objective(w, X, y, LAMBDA) for w in ista_path])
    F_fista = np.array([objective(w, X, y, LAMBDA) for w in fista_path])
    F_star = min(F_ista.min(), F_fista.min())
    t = np.arange(1, len(F_ista))
    idx = np.arange(len(W_TRUE))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(idx - 0.27, W_TRUE, width=0.27, label=r"$\mathbf{w}_{\mathrm{true}}$", color="k")
    axes[0].bar(idx, w_ols, width=0.27, label="mínimos quadrados", color="tab:gray")
    axes[0].bar(idx + 0.27, ista_path[-1], width=0.27, label=r"ISTA ($\lambda = 10$)", color="tab:blue")
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xticks(idx, [f"$w_{{{i + 1}}}$" for i in idx])
    axes[0].legend(fontsize=8)
    axes[1].loglog(t, np.where(F_ista[1:] > F_star, F_ista[1:] - F_star, np.nan), lw=1.6, label="ISTA")
    axes[1].loglog(t, np.where(F_fista[1:] > F_star, F_fista[1:] - F_star, np.nan), lw=1.6, label="FISTA")
    axes[1].loglog(t, (F_ista[1] - F_star) / t, "k:", lw=1, label=r"$\propto 1/t$")
    axes[1].loglog(t, (F_fista[1] - F_star) / t**2, "k--", lw=1, label=r"$\propto 1/t^2$")
    axes[1].set(ylim=(1e-13, None), xlabel="iteração $t$", ylabel=r"$F(\mathbf{w}_t) - F^*$")
    axes[1].legend(fontsize=8)
    save(fig, "bonus_ista_fista")


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Bônus ==")

    print("soft-thresholding de [-2, -0.3, 0, 0.2, 1.5] com limiar 0,5:", soft_threshold(np.array([-2, -0.3, 0, 0.2, 1.5]), 0.5))

    X, y = make_problem()
    L = np.linalg.eigvalsh(X.T @ X)[-1]
    print(f"L_f = {L:.2f}, passo 1/L_f = {1 / L:.5f}, limiar lambda/L_f = {LAMBDA / L:.4f}")

    ista_path = ista(X, y, LAMBDA, 500)
    fista_path = fista(X, y, LAMBDA, 500)
    w = ista_path[-1]
    w_ols = np.linalg.solve(X.T @ X, X.T @ y)
    print("w_OLS  =", w_ols)
    print("w_ISTA =", w, " zeros exatos:", np.sum(w == 0))

    # optimality: grad_j f = -lambda sign(w_j) where w_j != 0, and |grad_j f| <= lambda where w_j = 0
    g = X.T @ (X @ w - y)
    active = w != 0
    assert np.all(w[3:] == 0) and np.all(w[:3] != 0)
    assert np.allclose(g[active], -LAMBDA * np.sign(w[active]))
    assert np.all(np.abs(g[~active]) <= LAMBDA)

    plot_bonus(w_ols, ista_path, fista_path, X, y)


if __name__ == "__main__":
    main()
