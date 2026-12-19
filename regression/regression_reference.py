from itertools import combinations

import numpy as np
import pandas as pd
from kronecker import cell_text
from regression_config import NEIGHBOR_CELL_CHARS
from scipy.spatial import cKDTree
from sklearn.feature_extraction.text import TfidfVectorizer


def numbers(frame):
    for key, col in frame.items():
        if pd.api.types.is_datetime64_any_dtype(col):
            yield key, (col - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() / 86400
        elif pd.api.types.is_numeric_dtype(col):
            yield key, col.to_numpy(dtype=float, na_value=np.nan)


def expressions(frame):
    columns = dict(numbers(frame.select_dtypes(include="number")))
    for key, values in columns.items():
        yield key, values, {key}
    for (a, x), (b, y) in combinations(columns.items(), 2):
        for suffix, left, right in [("", x, y), (" (missing as zero)", np.nan_to_num(x), np.nan_to_num(y))]:
            missing = np.isnan(x) & np.isnan(y)
            yield f"{a} - {b}{suffix}", np.where(missing, np.nan, left - right), {a, b}
            yield f"{b} - {a}{suffix}", np.where(missing, np.nan, right - left), {a, b}
            yield f"{a} + {b}{suffix}", np.where(missing, np.nan, left + right), {a, b}


def numeric_proxy(frame, pool, labels):
    return select_proxy(expressions(frame), pool, labels)


def select_proxy(candidates, pool, labels):
    scale = np.median(abs(labels - np.median(labels)))
    best = 0.5 * scale
    chosen = None
    for name, values, keys in candidates:
        delta = labels - values[pool]
        valid = np.isfinite(delta)
        if valid.mean() < 0.7:
            continue
        bias = np.median(delta[valid])
        score = np.median(abs(delta[valid] - bias)) + 0.4 * scale * (1 - valid.mean())
        if score < best:
            best = score
            chosen = name, values, keys, bias
    return chosen


def calibrate(frame, pool, query, labels, proxy):
    _, values, keys, bias = proxy
    predicted = values[query] + bias
    fit = values[pool]
    if labels.min() <= 0 or np.nanmedian(fit) <= 0:
        return predicted
    ratio = fit / labels
    base = np.nanmean(abs(fit + bias - labels))
    best = base * 0.95
    for key, col in numbers(frame):
        if key in keys:
            continue
        valid = np.isfinite(col[pool]) & np.isfinite(ratio) & (ratio > 0)
        if valid.sum() < 32:
            continue
        rows = np.flatnonzero(valid)
        tree = cKDTree(col[pool[rows], None])
        _, matches = tree.query(col[pool[rows], None], k=16)
        sample = ratio[rows[matches]]
        sample[rows[matches] == rows[:, None]] = np.nan
        local = np.nanmedian(sample, axis=1)
        error = np.mean(abs(fit[rows] / local - labels[rows]))
        if error < best:
            best = error
            available = np.isfinite(col[query])
            _, matches = tree.query(col[query[available], None], k=15)
            predicted = values[query] + bias
            predicted[available] = values[query[available]] / np.median(ratio[rows[matches]], axis=1)
    return predicted


def residual_offsets(frame, pool, query, labels, reference):
    proxy = numeric_proxy(frame, pool, labels)
    if proxy is None:
        return reference
    estimate = calibrate(frame, pool, query, labels, proxy)
    ceiling = labels.max()
    use = (reference >= ceiling) & np.isfinite(estimate) & (estimate > ceiling)
    return np.where(use, estimate, reference)


def cohorts(frame, pool, labels):
    groups = []
    ranks = pd.Series(labels).rank().to_numpy()
    z = (ranks - ranks.mean()) / max(ranks.std(), 1e-6)
    for key, column in frame.items():
        if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column):
            continue
        values = column.astype("string").str.casefold()
        codes, uniques = pd.factorize(values.iloc[pool])
        if len(uniques) < 2:
            continue
        index = uniques.get_indexer(values)
        counts = np.bincount(codes + 1)[codes + 1]
        sums = np.bincount(codes + 1, weights=z)[codes + 1]
        strength = np.mean(np.where(codes >= 0, z * (sums - z) / (counts + 1), 0))
        if strength > 0.015:
            groups.append((strength, key, index))
    return sorted(groups, key=lambda item: -item[0])[:4]


def trend(frame, pool, labels, groups):
    if not groups:
        return None
    key = groups[0][2][pool]
    log = labels.min() > 0
    values = np.log(labels) if log else labels
    centered = values - pd.Series(values).groupby(key).transform("mean").to_numpy()
    best = 0.25
    result = None
    for name, col in numbers(frame):
        x = col[pool]
        if not np.isfinite(x).all() or np.unique(x).size < 3:
            continue
        x = x - pd.Series(x).groupby(key).transform("mean").to_numpy()
        corr = abs(x @ centered) / max(np.linalg.norm(x) * np.linalg.norm(centered), 1e-12)
        if corr > best:
            best = corr
            result = name, col, (x @ centered) / (x @ x), log
    return result


def comparison_fields(frame, fields, limit):
    selected = list(dict.fromkeys(fields))[:limit]
    selected.extend(k for k in frame if k not in selected)
    return selected


def compact(frame, labels, pool, query, important, similarities):
    groups = cohorts(frame, pool, labels)
    proxy = numeric_proxy(frame, pool, labels)
    adjusted = calibrate(frame, pool, query, labels, proxy) if proxy else None
    slope = trend(frame, pool, labels, groups) if not proxy else None
    extras = [key for key in frame if proxy and key in proxy[2]]
    if slope:
        extras.append(slope[0])
    fields = comparison_fields(frame, [*extras, *(k for _, k, _ in groups), *important], 8)
    heading = " | ".join(fields)
    examples = [
        " | ".join((cell_text(value) or "-")[:NEIGHBOR_CELL_CHARS].replace("\n", " ") for value in row)
        for row in frame.iloc[pool][fields].itertuples(index=False, name=None)
    ]
    spread = max(np.std(labels), 1e-8)
    for j, (row, scores) in enumerate(zip(query, similarities, strict=True)):
        target = labels
        if slope and np.isfinite(slope[1][row]):
            name, col, rate, log = slope
            shift = rate * (col[row] - col[pool])
            target = labels * np.exp(shift.clip(-1, 1)) if log else labels + shift.clip(-spread, spread)
        stats = []
        cohort = np.isfinite(scores)
        for strength, key, codes in groups:
            if codes[row] < 0:
                continue
            mask = (codes[pool] == codes[row]) & np.isfinite(scores)
            if not mask.any():
                continue
            scores[mask] += strength
            if (cohort & mask).sum() >= 5:
                cohort &= mask
            sample = target[mask]
            stats.append(f"{key} n={len(sample)} median={np.median(sample):.5g}")
        match = np.argsort(-scores, kind="stable")[:8]
        if proxy and np.isfinite(adjusted[j]):
            name, values, _, _ = proxy
            distance = np.abs(values[pool] - values[row]) / spread
            nearest = np.argsort(-scores + 0.4 * np.log1p(20 * distance), kind="stable")[:5]
            near = list(dict.fromkeys([*nearest, *match]))[:8]
            low, high = labels[cohort].min(), labels[cohort].max()
            ref = np.clip(adjusted[j], low - 0.1 * abs(low), high + 0.1 * abs(high))
            stats.append(f"{name}={values[row]:.6g}, calibrated={adjusted[j]:.6g}")
        else:
            near = match
            weights = np.exp(8 * (scores[match] - scores[match[0]]) / max(scores[match[0]], 1e-6))
            ref = np.clip(np.average(target[match], weights=weights), labels.min(), labels.max())
        table = [f"{heading} | target" + (f" | adjusted by {slope[0]}" if slope else "")]
        for i in reversed(near):
            table.append(f"{examples[i]} | {labels[i]:.6g}" + (f" | {target[i]:.6g}" if slope else ""))
        if stats:
            table.append("Matches on individual fields " + ", ".join(stats))
        yield "\n".join(table), ref, np.median(target[near])


def group_values(frame, pool, key):
    main = frame[key].astype("string")
    fit = main.iloc[pool]
    for name, column in frame.items():
        if name == key or pd.api.types.is_numeric_dtype(column):
            continue
        sparse = column.astype("string")
        subset = pool[sparse.iloc[pool].notna().to_numpy()]
        if not (20 < len(subset) < 0.5 * len(pool) and fit.notna().mean() > 0.85):
            continue
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        x = vec.fit_transform(sparse.iloc[subset])
        y = vec.transform(main.iloc[subset].fillna(""))
        if np.median(x.multiply(y).sum(axis=1).A1) > 0.5:
            return sparse.fillna(main)
    return main


def secondary_key(frame, pool, labels, primary):
    ranks = pd.Series(labels).rank()
    z = (ranks - ranks.groupby(primary[pool]).transform("mean")).to_numpy()
    z = z / max(z.std(), 1e-6)
    best = 0
    chosen = None
    for name, column in frame.items():
        if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column):
            continue
        codes, keys = pd.factorize(column.iloc[pool])
        n = np.bincount(codes + 1)[codes + 1]
        totals = np.bincount(codes + 1, weights=z)[codes + 1]
        gain = np.mean(z * (totals - z) / (n + 2)) / (1 + np.sqrt(np.log(max(2, len(keys)))))
        if gain > best:
            chosen, best = name, gain
    return chosen


def matched(frame, labels, pool, query, important, similarities, cell_chars=NEIGHBOR_CELL_CHARS):
    groups = cohorts(frame, pool, labels)
    if not groups:
        yield from compact(frame, labels, pool, query, important, similarities)
        return
    main = groups[0][1]
    rows = frame.assign(**{main: group_values(frame, pool, main)})
    primary = rows[main].str.casefold().fillna("").to_numpy()
    proxy = numeric_proxy(rows, pool, labels)
    slope = trend(rows, pool, labels, groups) if not proxy else None
    secondary = secondary_key(rows, pool, labels, primary) if proxy else None
    if secondary:
        category = rows[secondary].astype("string").fillna("").to_numpy()
    identity = next(
        ((k, c) for _, k, c in groups if k != main and np.unique(c[pool]).size > 0.4 * len(pool)), None
    )
    fields = [main]
    if secondary:
        fields.append(secondary)
    if slope:
        fields.append(slope[0])
    if proxy:
        adjusted = calibrate(rows, pool, query, labels, proxy)
        fields.extend(key for key in rows if key in proxy[2])
    fields.extend(key for key in important if (not identity or key != identity[0]))
    fields = comparison_fields(frame, fields, 6)
    header = " | ".join(fields)
    examples = [
        " | ".join((cell_text(c) or "-")[:cell_chars].replace("\n", " ") for c in record)
        for record in frame.iloc[pool][fields].itertuples(index=False, name=None)
    ]
    if proxy:
        header += f" | {proxy[0]}"
        examples = [f"{s} | {proxy[1][i]:.6g}" for s, i in zip(examples, pool, strict=True)]
    spread = max(np.std(labels), 1e-8)
    for j, (row, score) in enumerate(zip(query, similarities, strict=True)):
        same = (primary[pool] == primary[row]) & (primary[row] != "") & np.isfinite(score)
        score = score / max(score.max(), 1e-6) + same
        target = labels
        if secondary:
            equals = category[pool] == category[row]
            score += 0.6 * equals
            same &= equals
        if slope and np.isfinite(slope[1][row]):
            _, values, rate, log = slope
            shift = (values[row] - values[pool]) * rate
            target = labels * np.exp(shift.clip(-1, 1)) if log else labels + shift.clip(-spread, spread)
            score += 0.5 / (1 + abs(shift) * 20 / max(1 if log else spread, 1e-8))
        if identity:
            key, codes = identity
            related = (codes[row] >= 0) & (codes[pool] == codes[row]) & np.isfinite(score)
            score += 1.4 * related
        peers = np.argsort(-score, kind="stable")[:8]
        ref = np.median(target[peers[:5]])
        near = peers
        stats = []
        if same.any():
            sample = target[same]
            ref = np.median(sample) if len(sample) >= 3 else 0.5 * (ref + np.median(sample))
            stats.append(
                f"Matched group n={len(sample)}, target p10, p50, p90 "
                + ", ".join(f"{t:.6g}" for t in np.quantile(sample, [0.1, 0.5, 0.9]))
            )
        if proxy and np.isfinite(adjusted[j]):
            name, values, _, _ = proxy
            distance = abs(values[pool] - values[row]) / spread
            by_value = np.argsort(-score + np.log1p(distance * 20), kind="stable")[:5]
            near = list(dict.fromkeys([*by_value, *peers]))[:8]
            close = same & (distance < 0.15)
            ref = adjusted[j]
            if close.sum() >= 3:
                delta = np.median(labels[close] - values[pool[close]])
                if abs(delta) < 0.25 * spread:
                    ref = values[row] + delta
            if same.sum() >= 5:
                lo, hi = labels[same].min(), labels[same].max()
                ref = np.clip(ref, lo - 0.05 * abs(lo), hi + 0.05 * abs(hi))
            stats.append(f"{name}={values[row]:.6g}, calibrated={adjusted[j]:.6g}")
        elif identity and related.any():
            exact = related & same
            if exact.any():
                ref = 0.65 * np.median(target[exact]) + 0.35 * ref
            stats.append(f"Same {key} n={related.sum()}, median {np.median(target[related]):.6g}")
        table = [
            (f"Same {key}? | " if identity else "")
            + header
            + " | target"
            + (f" | adjusted by {slope[0]}" if slope else "")
        ]
        for i in reversed(near):
            flag = ("yes | " if related[i] else "no | ") if identity else ""
            table.append(
                flag + examples[i] + f" | {labels[i]:.6g}" + (f" | {target[i]:.6g}" if slope else "")
            )
        table.extend(stats)
        yield "\n".join(table), np.clip(ref, labels.min(), labels.max()), np.median(target[near])
