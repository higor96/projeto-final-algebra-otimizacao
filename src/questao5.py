import numpy as np

from data import C_PROFILE, X_DATA, Y_PRICE, design_matrix, zscore
from plots import plt, save

LAM = 0.1


def condition_number(M):
    eigenvalues = np.linalg.eigvalsh(M)
    return eigenvalues[-1] / eigenvalues[0]


def gd_least_squares(X, y, alpha, steps):
    w = np.zeros(X.shape[1])
    losses = [np.sum((X @ w - y) ** 2)]
    for _ in range(steps):
        w = w - alpha * 2 * X.T @ (X @ w - y)
        losses.append(np.sum((X @ w - y) ** 2))
    return w, np.array(losses)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def logistic_loss(w, X, c, lam):
    z = X @ w
    # log(1 + e^-z) and log(1 + e^z) written with logaddexp to avoid log(0)
    return np.mean(c * np.logaddexp(0, -z) + (1 - c) * np.logaddexp(0, z)) + lam * w @ w


def logistic_gradient(w, X, c, lam):
    return X.T @ (sigmoid(X @ w) - c) / len(c) + 2 * lam * w


def logistic_hessian(w, X, lam):
    p = sigmoid(X @ w)
    return X.T @ np.diag(p * (1 - p)) @ X / len(p) + 2 * lam * np.eye(X.shape[1])


def lipschitz_constant(X, lam):
    # p(1 - p) <= 1/4, so the Hessian is bounded by lambda_max(X^T X) / (4N) + 2 lambda
    return np.linalg.eigvalsh(X.T @ X)[-1] / (4 * len(X)) + 2 * lam


def gd_logistic(X, c, lam, alpha, steps):
    w = np.zeros(X.shape[1])
    history = []  # loss, ||w|| and ||grad|| at each iterate
    for _ in range(steps + 1):
        g = logistic_gradient(w, X, c, lam)
        history.append([logistic_loss(w, X, c, lam), np.linalg.norm(w), np.linalg.norm(g)])
        w = w - alpha * g
    return w, np.array(history)


def newton_logistic(X, c, lam, steps):
    w = np.zeros(X.shape[1])
    grad_norms = []
    for _ in range(steps):
        g = logistic_gradient(w, X, c, lam)
        grad_norms.append(np.linalg.norm(g))
        w = w - np.linalg.solve(logistic_hessian(w, X, lam), g)
    return w, np.array(grad_norms)


def plot_conditioning(raw, standardized, f_star, rho_raw, rho_std):
    k = np.arange(1, len(raw))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.loglog(k, raw[1:] - f_star, lw=2, label="dados brutos")
    ax.loglog(k, standardized[1:] - f_star, "o-", ms=3, lw=2, label="dados padronizados")
    ax.loglog(k, rho_raw ** (2 * k) * (raw[0] - f_star), "k:", lw=1, label=r"cota $(\rho^*)^{2k}(f_0 - f^*)$, brutos")
    ax.loglog(k[:20], rho_std ** (2 * k[:20]) * (standardized[0] - f_star), "k--", lw=1, label=r"cota $(\rho^*)^{2k}(f_0 - f^*)$, padronizados")
    ax.set(ylim=(1e-17, 1e3), xlabel="iteração $k$", ylabel=r"$f(\mathbf{w}_k) - f^*$")
    ax.legend(fontsize=8)
    save(fig, "q5_gd_raw_vs_standardized")


def plot_logistic(history, history_unregularized):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    gap = history[:, 0] - history[-1, 0]
    k = np.argmax(gap < 1e-14)  # after this the gap is just rounding error
    axes[0].semilogy(gap[:k], "o-", ms=3, lw=1.6)
    axes[0].set(xlabel="iteração $k$", title=r"GD com $\lambda = 0{,}1$")
    axes[0].set_ylabel(r"$\mathcal{L}(\mathbf{w}_k) - \mathcal{L}(\hat{\mathbf{w}})$")
    axes[1].plot(history[:, 1], lw=2, label=r"$\lambda = 0{,}1$")
    axes[1].plot(history_unregularized[:, 1], lw=2, label=r"$\lambda = 0$")
    axes[1].set(xlabel="iteração $k$", ylabel=r"$\|\mathbf{w}_k\|_2$")
    axes[1].legend()
    save(fig, "q5_logistic")


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Questão 5 ==")

    Z, mean, std = zscore(X_DATA)
    X_raw, X_std = design_matrix(X_DATA), design_matrix(Z)
    H_raw, H_std = 2 * X_raw.T @ X_raw, 2 * X_std.T @ X_std
    kappa_raw, kappa_std = condition_number(H_raw), condition_number(H_std)
    r = np.corrcoef(X_DATA.T)[0, 1]
    print("autovalores de 2X^T X: brutos", np.linalg.eigvalsh(H_raw), " padronizados", np.linalg.eigvalsh(H_std))
    print(f"kappa bruto = {kappa_raw:.1f}, kappa padronizado = {kappa_std:.4f}, r = {r:.5f}")
    H = (X_DATA - mean).T @ (X_DATA - mean) / len(X_DATA)
    assert np.allclose(np.diag(H / np.outer(std, std)), 1)
    assert np.isclose(kappa_std, (1 + r) / (1 - r))

    # gradient descent on ||Xw - y||^2 with the Chebyshev step of each Hessian
    w_ols = np.linalg.solve(X_raw.T @ X_raw, X_raw.T @ Y_PRICE)
    f_star = np.sum((X_raw @ w_ols - Y_PRICE) ** 2)
    rho_raw, rho_std = (kappa_raw - 1) / (kappa_raw + 1), (kappa_std - 1) / (kappa_std + 1)
    alpha_raw = 2 / (np.linalg.eigvalsh(H_raw)[[0, -1]].sum())
    alpha_std = 2 / (np.linalg.eigvalsh(H_std)[[0, -1]].sum())
    _, raw = gd_least_squares(X_raw, Y_PRICE, alpha_raw, 2000)
    _, standardized = gd_least_squares(X_std, Y_PRICE, alpha_std, 2000)
    print(f"f* = {f_star:.6f}")
    print(f"brutos: alfa = {alpha_raw:.3e}, rho = {rho_raw:.6f}")
    print(f"brutos: f - f* = {raw[0] - f_star:.2f} no início e {raw[-1] - f_star:.2f} depois de 2000 iterações")
    k_std = np.argmax(standardized - f_star < 1e-10)
    print(f"padronizados: alfa = {alpha_std:.4f}, rho = {rho_std:.5f}, f - f* < 1e-10 na iteração {k_std}")
    assert np.all(raw - f_star <= rho_raw ** (2 * np.arange(2001)) * (raw[0] - f_star) + 1e-12)

    # GD on standardized data equals preconditioned GD (M = D) on centered data
    Xc, yc = X_DATA - mean, Y_PRICE - Y_PRICE.mean()
    b_std, b, gap = np.zeros(2), np.zeros(2), 0.0
    for _ in range(300):
        b_std = b_std - 0.5 * Z.T @ (Z @ b_std - yc) / 6
        b = b - 0.5 * (Xc.T @ (Xc @ b - yc) / 6) / std**2
        gap = max(gap, np.abs(b_std / std - b).max())
    assert gap < 1e-12

    L = lipschitz_constant(X_std, LAM)
    w, history = gd_logistic(X_std, C_PROFILE, LAM, 1 / L, 2000)
    _, history_unregularized = gd_logistic(X_std, C_PROFILE, 0.0, 1 / lipschitz_constant(X_std, 0.0), 2000)
    p = sigmoid(X_std @ w)
    hessian_eigenvalues = np.linalg.eigvalsh(logistic_hessian(w, X_std, LAM))
    print(f"logística: L = {L:.4f}, alfa = 1/L = {1 / L:.4f}")
    print("w =", w, f" perda = {history[-1, 0]:.5f}")
    print("probabilidades:", p, " acurácia:", np.mean((p >= 0.5) == C_PROFILE))
    print(f"||w|| sem regularização depois de 2000 iterações: {history_unregularized[-1, 1]:.2f}")
    assert np.linalg.norm(logistic_gradient(w, X_std, C_PROFILE, LAM)) < 1e-10
    assert hessian_eigenvalues.min() >= 2 * LAM

    w_newton, newton = newton_logistic(X_std, C_PROFILE, LAM, 8)
    gd_grad_norms = history[:30, 2]
    newton_iters = np.argmax(newton < 1e-10)
    gd_iters = np.argmax(gd_grad_norms < 1e-10)
    print(f"||grad|| < 1e-10: Newton na iteração {newton_iters}, GD na iteração {gd_iters}")
    print(f"kappa da Hessiana no ótimo = {hessian_eigenvalues[-1] / hessian_eigenvalues[0]:.2f}")
    assert np.allclose(w_newton, w)

    # the same logistic regression with gradient descent on the raw data
    loss_std_opt = logistic_loss(w_newton, X_std, C_PROFILE, LAM)
    print(f"padronizados: perda a menos de 1e-10 do ótimo na iteração {np.argmax(history[:, 0] - loss_std_opt < 1e-10)}")
    L_raw = lipschitz_constant(X_raw, LAM)
    w_log_raw, history_raw = gd_logistic(X_raw, C_PROFILE, LAM, 1 / L_raw, 2000)
    loss_raw_opt = logistic_loss(newton_logistic(X_raw, C_PROFILE, LAM, 50)[0], X_raw, C_PROFILE, LAM)
    print(f"logística nos dados brutos: alfa = 1/L = {1 / L_raw:.4f}, ótimo = {loss_raw_opt:.4f}, "
          f"perda - ótimo depois de 2000 iterações = {history_raw[-1, 0] - loss_raw_opt:.1e}")
    p_raw = sigmoid(X_raw @ w_log_raw)
    print("dados brutos: w =", w_log_raw, " probabilidades:", p_raw, " acurácia:", np.mean((p_raw >= 0.5) == C_PROFILE))

    plot_conditioning(raw, standardized, f_star, rho_raw, rho_std)
    plot_logistic(history, history_unregularized)


if __name__ == "__main__":
    main()
