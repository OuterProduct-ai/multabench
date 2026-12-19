import numpy as np
import torch

REGRESSION_BINS = 64


def fit_knots(values: np.ndarray, max_bins: int = REGRESSION_BINS) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    uniq = np.unique(arr.astype(np.float32)).astype(np.float64)
    if len(uniq) <= max_bins:
        knots = uniq
    else:
        q_all = np.quantile(arr, np.linspace(0.0, 1.0, max_bins))
        q_uniq = np.quantile(uniq, np.linspace(0.0, 1.0, max(2, max_bins // 2)))
        knots = np.unique(np.concatenate([q_all, q_uniq]).astype(np.float32)).astype(np.float64)
    if len(knots) < 2:
        v = float(knots[0]) if len(knots) == 1 else 0.0
        knots = np.array([v, v + 1.0], dtype=np.float64)
    return knots


def two_hot_encode(values: np.ndarray, knots: np.ndarray) -> np.ndarray:
    y = np.clip(np.asarray(values, dtype=np.float64), knots[0], knots[-1])
    idx = np.clip(np.searchsorted(knots, y, side="right") - 1, 0, len(knots) - 2)
    lo, hi = knots[idx], knots[idx + 1]
    w_hi = np.clip((y - lo) / (hi - lo), 0.0, 1.0)
    w_lo = 1.0 - w_hi
    out = np.zeros((len(y), len(knots)), dtype=np.float32)
    rows = np.arange(len(y))
    out[rows, idx] = w_lo.astype(np.float32)
    out[rows, idx + 1] = w_hi.astype(np.float32)
    return out


def cumbce_interval_weights(targets: np.ndarray, knots: np.ndarray) -> np.ndarray:
    p_emp = np.asarray(targets, dtype=np.float64).mean(axis=0)
    c_emp = np.clip(np.cumsum(p_emp)[:-1], 1e-7, 1.0 - 1e-7)
    h_emp = -(c_emp * np.log(c_emp) + (1.0 - c_emp) * np.log(1.0 - c_emp))
    raw_w = np.diff(np.asarray(knots, dtype=np.float64))
    marg = float((raw_w * h_emp).sum()) or 1.0
    return (raw_w / marg).astype(np.float32)


def cumulative_ordinal_bce_loss_sum(
    logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    log_p = torch.log_softmax(logits, -1)
    log_c = torch.logcumsumexp(log_p, dim=-1)[:, :-1]
    log_1mc = torch.logcumsumexp(log_p.flip(-1), dim=-1).flip(-1)[:, 1:]
    t_cdf = torch.cumsum(targets, dim=-1)[:, :-1].clamp(0.0, 1.0)
    term1 = torch.where(t_cdf > 0.0, t_cdf * log_c, torch.zeros_like(log_c))
    term2 = torch.where(t_cdf < 1.0, (1.0 - t_cdf) * log_1mc, torch.zeros_like(log_1mc))
    bce = -(term1 + term2)
    return (bce * weights[None, :]).sum()
