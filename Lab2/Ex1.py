import numpy as np
import matplotlib.pyplot as plt

def generate_linear_model(coefs, intercept, mu=0.0, var=1.0, n_samples=50, scale=5.0, seed=42):
    rng = np.random.default_rng(seed)
    coefs = np.atleast_1d(coefs)
    X, y, labels = [], [], []
    for label, (sx, sy) in enumerate([(1, 1), (scale, 1), (1, scale), (scale, scale)]):
        x = rng.normal(0, sx, (n_samples, len(coefs)))
        eps = rng.normal(mu, sy * np.sqrt(var), n_samples)
        X.append(x)
        y.append(x @ coefs + intercept + eps)
        labels.append(np.full(n_samples, label))
    return np.vstack(X), np.concatenate(y), np.concatenate(labels)


def compute_leverage_scores(X):
    X1 = np.column_stack((np.ones(len(X)), X))
    return np.diag(X1 @ np.linalg.inv(X1.T @ X1) @ X1.T)


types = ["regular", "high x variance", "high y variance", "high x & y variance"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]
noise_settings = [(0, 0.5), (0, 2), (0, 5), (3, 3)]

# 1D
fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
for ax, (mu, var)in zip(axes.flatten(), noise_settings):
    X, y, labels = generate_linear_model([2], 1, mu=mu, var=var)
    top_leverage_indices = np.argsort(compute_leverage_scores(X))[-10:]
    for lab, (name, color) in enumerate(zip(types, colors)):
        m = labels == lab
        ax.scatter(X[m, 0], y[m], s=10, color=color, label=name)
    ax.scatter(X[top_leverage_indices, 0], y[top_leverage_indices], s=50, facecolors='none', edgecolors='red', label='Top leverage points')
    xs = np.linspace(X.min(), X.max(), 2)
    ax.plot(xs, 2 * xs + 1, color='black', label='True model')
    ax.set_title(f"mu={mu}, var={var}")

axes[0, 0].legend()
fig.suptitle("Leverage points in 1D linear model", fontsize=16)
plt.show()