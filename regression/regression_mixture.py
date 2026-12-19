import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture


def fit_gate(x, weights, start):
    def objective(flat):
        params = flat.reshape(start.shape)
        logp = log_softmax(x @ params[:-1] + params[-1], axis=1)
        delta = np.exp(logp) - weights
        loss = -(weights * logp).sum() + 2.5 * np.square(params[:-1]).sum()
        grad = np.vstack([x.T @ delta + 5 * params[:-1], delta.sum(axis=0)])
        return loss, grad.ravel()

    result = minimize(objective, start.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    if not np.isfinite(result.fun) or (not result.success and result.status != 1):
        raise RuntimeError(result.message)
    return result.x.reshape(start.shape)


def mixture(x, pool, y, k):
    train = x[pool]
    if k == 1 or np.ptp(y) == 0:
        return Ridge(alpha=10, solver="lsqr", tol=1e-5).fit(train, y).predict(x)
    center, scale = y.mean(), y.std()
    target = (y - center) / scale
    initial = max(
        (
            GaussianMixture(k, n_init=n, random_state=11, init_params=init).fit(target[:, None])
            for n, init in ((3, "kmeans"), (32, "k-means++"))
        ),
        key=lambda model: model.lower_bound_,
    )
    weights = initial.predict_proba(target[:, None])
    gate = np.zeros((x.shape[1] + 1, k))
    for _ in range(8):
        gate = fit_gate(train, weights, gate)
        predictions = np.column_stack(
            [
                Ridge(alpha=10, solver="lsqr", tol=1e-5).fit(train, target, sample_weight=w).predict(x)
                for w in weights.T
            ]
        )
        logits = x @ gate[:-1] + gate[-1]
        errors = (target[:, None] - predictions[pool]) ** 2
        variance = (weights * errors).sum(axis=0) / weights.sum(axis=0)
        variance = np.maximum(variance, initial.reg_covar)
        posterior = softmax(logits[pool] - 0.5 * (np.log(variance) + errors / variance), axis=1)
        if np.max(np.abs(posterior - weights)) < 1e-3:
            break
        weights = np.maximum(posterior, np.finfo(float).eps)
    return center + scale * np.sum(softmax(logits, axis=1) * predictions, axis=1)


def expert_estimates(x, pool, query, y):
    return {f"mixture{k}": mixture(x, pool, y, k)[query].clip(y.min(), y.max()) for k in (2, 4)}
