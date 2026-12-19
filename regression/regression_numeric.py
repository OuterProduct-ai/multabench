from itertools import combinations

import numpy as np
import pandas as pd

NUMBER = r"(?u)(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)"


def reliable_keys(fit, labels):
    columns = [key for key, c in fit.items() if 1 < c.nunique() < 0.98 * len(fit)]
    for width in (1, 2):
        for keys in combinations(columns, width):
            codes = (
                fit.groupby(list(keys), observed=True, sort=False).ngroup().fillna(-1).to_numpy(dtype=int) + 1
            )
            count = np.bincount(codes)[codes]
            valid = (codes > 0) & (count > 1)
            if valid.mean() < 0.15 or codes.max() < 10:
                continue
            other = np.bincount(codes, weights=labels)[codes] - labels
            error = labels[valid] - other[valid] / (count[valid] - 1)
            relative = np.sqrt(np.mean(error**2)) / max(np.std(labels[valid]), 1e-6)
            if relative <= 0.12:
                yield relative, keys


def exact_estimates(frame, pool, query, labels):
    fit = frame.iloc[pool]
    pred = np.full(len(query), np.nan)
    candidates = sorted(reliable_keys(fit, labels), reverse=True)
    for _, keys in candidates:
        averages = pd.Series(labels, index=fit.index).groupby([fit[k] for k in keys], observed=True).mean()
        index = (
            pd.MultiIndex.from_frame(frame.iloc[query][list(keys)])
            if len(keys) > 1
            else frame.iloc[query][keys[0]]
        )
        candidate = averages.reindex(index).to_numpy()
        valid = np.isfinite(candidate)
        pred[valid] = candidate[valid]
    return pred, bool(candidates)
