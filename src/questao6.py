import numpy as np

from data import X_DATA, Y_PRICE, design_matrix, zscore
from plots import plt, save

SEED = 2026
CURVATURES = np.array([100.0, 1.0])  # f(w) = (100 w1^2 + w2^2) / 2
W0 = np.array([10.0, 10.0])
TOL = 1e-6
X_STD = design_matrix(zscore(X_DATA)[0])


def quadratic_gradient(w):
    return CURVATURES * w


def gradient_descent(grad, w0, alpha, steps):
    w = w0.copy()
    path = [w]
    for _ in range(steps):
        w = w - alpha * grad(w)
        path.append(w)
    return np.array(path)


def polyak(grad, w0, alpha, beta, steps):
    w, v = w0.copy(), np.zeros_like(w0)
    path = [w]
    for _ in range(steps):
        v = beta * v + alpha * grad(w)
        w = w - v
        path.append(w)
    return np.array(path)


def nesterov(grad, w0, alpha, beta, steps):
    w, v = w0.copy(), np.zeros_like(w0)
    path = [w]
    for _ in range(steps):
        v = beta * v + alpha * grad(w - beta * v)
        w = w - v
        path.append(w)
    return np.array(path)


def adam(grad, w0, alpha, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    w, m, v = w0.copy(), np.zeros_like(w0), np.zeros_like(w0)
    path = [w]
    for t in range(1, steps + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        w = w - alpha * m_hat / (np.sqrt(v_hat) + eps)
        path.append(w)
    return np.array(path)


def sgd(X, y, batch_size, rng, epochs=200, alpha0=0.1, gamma=0.01):
    w = np.zeros(X.shape[1])
    per_epoch = [w]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            batch = order[start : start + batch_size]
            g = 2 * X[batch].T @ (X[batch] @ w - y[batch]) / len(batch)
            w = w - alpha0 / (1 + gamma * t) * g
            t += 1
        per_epoch.append(w)
    return np.array(per_epoch)


def plot_sgd(runs, w_star):
    colors = {1: "tab:red", 2: "tab:orange", 6: "tab:blue"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for B, paths in runs.items():
        errors = np.linalg.norm(paths - w_star, axis=2)
        low, high = np.percentile(errors, [10, 90], axis=0)
        axes[0].semilogy(np.median(errors, axis=0), color=colors[B], lw=2, label=f"B = {B}")
        axes[0].fill_between(range(errors.shape[1]), low, high, color=colors[B], alpha=0.2, lw=0)
        axes[1].plot(paths[0, :, 1], paths[0, :, 2], color=colors[B], lw=1, label=f"B = {B}")
    axes[1].plot(w_star[1], w_star[2], "k*", ms=12, label=r"$\mathbf{w}^*$ (eq. normais)")
    axes[0].set(xlabel="época", ylabel=r"$\|\mathbf{w} - \mathbf{w}^*\|_2$", title="mediana e faixa 10%–90% (50 execuções)")
    axes[1].set(xlabel=r"$w_1$ (área padronizada)", ylabel=r"$w_2$ (idade padronizada)", title="uma execução (fim de cada época)")
    axes[0].legend()
    axes[1].legend(fontsize=8)
    save(fig, "q6_sgd_minibatch")


def plot_methods(paths, first_hits):
    colors = {"GD (Chebyshev)": "tab:gray", "Polyak": "tab:red", "Nesterov": "tab:green", "Adam": "tab:purple"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    g1, g2 = np.meshgrid(np.linspace(-11, 11, 300), np.linspace(-4, 12, 300))
    axes[0].contour(g1, g2, 50 * g1**2 + 0.5 * g2**2, levels=np.geomspace(0.5, 6000, 14), colors="k", linewidths=0.4, alpha=0.5)
    for name, path in paths.items():
        axes[0].plot(path[:120, 0], path[:120, 1], color=colors[name], lw=1.1, label=name)
        k = first_hits[name]
        axes[1].semilogy(np.linalg.norm(path[: k + 1], axis=1), color=colors[name], lw=1.6, label=f"{name} ({k} it.)")
    axes[0].plot(0, 0, "k*", ms=10)
    axes[0].set(xlabel=r"$w_1$ (curvatura 100)", ylabel=r"$w_2$ (curvatura 1)", title="primeiras 120 iterações")
    axes[0].legend(fontsize=8, loc="lower left")
    axes[1].axhline(TOL, color="k", ls=":", lw=1)
    axes[1].set(xlabel="iteração $t$", ylabel=r"$\|\mathbf{w}_t\|_2$")
    axes[1].legend(fontsize=8)
    save(fig, "q6_methods_quadratic")


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Questão 6 ==")

    w_star = np.linalg.solve(X_STD.T @ X_STD, X_STD.T @ Y_PRICE)
    print("w* (equações normais) =", w_star)

    runs = {}
    for B in (1, 2, 6):
        rng = np.random.default_rng(SEED)
        runs[B] = np.array([sgd(X_STD, Y_PRICE, B, rng) for _ in range(50)])
        final_errors = np.linalg.norm(runs[B][:, -1] - w_star, axis=1)
        print(f"SGD B = {B}: ||w - w*|| após 200 épocas, mediana {np.median(final_errors):.2e}, máximo {final_errors.max():.2e}")
    assert np.allclose(runs[6][0], runs[6][1])  # B = N is plain gradient descent

    # ill-conditioned quadratic; Adam runs much longer to show what happens after it reaches the tolerance
    adam_path = adam(quadratic_gradient, W0, 0.1, 30_000)
    paths = {
        "GD (Chebyshev)": gradient_descent(quadratic_gradient, W0, 2 / 101, 1000),
        "Polyak": polyak(quadratic_gradient, W0, 0.01, 0.9, 1000),
        "Nesterov": nesterov(quadratic_gradient, W0, 0.01, 0.9, 1000),
        "Adam": adam_path,
    }
    first_hits = {}
    for name, path in paths.items():
        first = np.argmax(np.linalg.norm(path, axis=1) < TOL)
        w1 = path[: first + 1, 0]
        w1 = w1[w1 != 0]  # landing exactly on 0 is not a sign change
        sign_changes = np.sum(w1[:-1] * w1[1:] < 0)
        first_hits[name] = first
        print(f"{name}: ||w|| < 1e-6 na iteração {first}, trocas de sinal em w1 = {sign_changes}")
    assert first_hits["GD (Chebyshev)"] == np.ceil(np.log(TOL / np.linalg.norm(W0)) / np.log(99 / 101))

    adam_norms = np.linalg.norm(adam_path, axis=1)
    burst = 5000 + np.argmax(adam_norms[5000:])
    print(f"Adam: norma {adam_norms[1000]:.1e} em t = 1000 e {adam_norms[burst]:.3f} no maior surto, em t = {burst}")

    w1_newton = W0 - np.linalg.solve(np.diag(CURVATURES), quadratic_gradient(W0))
    print("Newton: w1 =", w1_newton)
    assert np.all(w1_newton == 0)

    plot_sgd(runs, w_star)
    plot_methods(paths, first_hits)


if __name__ == "__main__":
    main()
