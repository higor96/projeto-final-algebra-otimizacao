import numpy as np

from data import C_PROFILE, X_DATA, X_QUERY, Y_PRICE, zscore
from plots import plt, save


def distances(X, q):
    diff = X - q
    return {
        "L1": np.abs(diff).sum(axis=1),
        "L2": np.sqrt((diff**2).sum(axis=1)),
        "Linf": np.abs(diff).max(axis=1),
    }


def mahalanobis(X, q, S_inv):
    diff = X - q
    return np.sqrt(np.sum(diff @ S_inv * diff, axis=1))


def minmax(X):
    low, high = X.min(axis=0), X.max(axis=0)
    return (X - low) / (high - low), low, high


def ranking(d):
    # stable sort keeps the original order on ties (samples 2 and 6 in L1)
    return np.argsort(d, kind="stable")


def knn_classify(d, labels, k):
    return np.bincount(labels[ranking(d)[:k]]).argmax()


def knn_regress(d, targets, k):
    return targets[ranking(d)[:k]].mean()


def cosine_dissimilarity(u, v):
    return 1 - u @ v / (np.linalg.norm(u) * np.linalg.norm(v))


def unit_vector(degrees):
    t = np.deg2rad(degrees)
    return np.array([np.cos(t), np.sin(t)])


def plot_scale():
    Z, mean, std = zscore(X_DATA)
    panels = [
        (X_DATA, X_QUERY, "Dados brutos (mesma escala nos eixos)", "área (dezenas de m²)", "idade (anos)"),
        (Z, (X_QUERY - mean) / std, "Dados padronizados (z-score)", "área padronizada", "idade padronizada"),
    ]
    colors = np.where(C_PROFILE == 1, "tab:orange", "tab:blue")
    angles = np.linspace(0, 2 * np.pi, 400)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, (points, q, title, xlabel, ylabel) in zip(axes, panels):
        radius = np.sort(distances(points, q)["L2"])[2]  # circle through the 3rd nearest neighbor
        ax.scatter(points[:, 0], points[:, 1], c=colors, s=45, zorder=3)
        for i, p in enumerate(points, start=1):
            ax.annotate(str(i), p, textcoords="offset points", xytext=(5, 4))
        ax.scatter(*q, marker="*", s=180, c="k", zorder=4)
        ax.plot(q[0] + radius * np.cos(angles), q[1] + radius * np.sin(angles), "k--", lw=1)
        ax.set_aspect("equal")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    save(fig, "q1_scale_balls")


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Questão 1 ==")

    d = distances(X_DATA, X_QUERY)
    for name, values in d.items():
        print(f"{name}: {values}  ranking {ranking(values) + 1}")
    assert np.allclose(d["L2"] ** 2, [101, 325, 409, 7.25, 29, 241])
    assert np.allclose(d["L1"], [11, 19, 23, 3.5, 7, 19])

    for k in (1, 3, 6):
        print(f"k = {k}: classe {knn_classify(d['L2'], C_PROFILE, k)}, preço {knn_regress(d['L2'], Y_PRICE, k):.4f}")

    Z, mean, std = zscore(X_DATA)
    M, low, high = minmax(X_DATA)
    S = np.cov(X_DATA, rowvar=False)
    other_metrics = {
        "z-score": distances(Z, (X_QUERY - mean) / std)["L2"],
        "MinMax": distances(M, (X_QUERY - low) / (high - low))["L2"],
        "Mahalanobis": mahalanobis(X_DATA, X_QUERY, np.linalg.inv(S)),
    }
    for name, values in other_metrics.items():
        print(f"{name}: {values}  ranking {ranking(values) + 1}  1-NN: classe {knn_classify(values, C_PROFILE, 1)}")
    d_m = other_metrics["Mahalanobis"]
    assert np.isclose(d_m[3] ** 2, 659.5 / 778.21) and np.isclose(d_m[4] ** 2, 670.175 / 778.21)

    u, v, w = unit_vector(0), unit_vector(60), unit_vector(120)
    d_uv, d_vw, d_uw = cosine_dissimilarity(u, v), cosine_dissimilarity(v, w), cosine_dissimilarity(u, w)
    print(f"cosseno: d(u,v) = {d_uv:.4f}, d(v,w) = {d_vw:.4f}, d(u,w) = {d_uw:.4f}")
    assert d_uw > d_uv + d_vw

    plot_scale()


if __name__ == "__main__":
    main()
