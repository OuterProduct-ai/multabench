from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
from regression_numeric import NUMBER, exact_estimates
from regression_reference import (
    calibrate,
    cohorts,
    expressions,
    numbers,
    select_proxy,
    trend,
)
from scipy.sparse import csr_matrix, diags, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)


def standardize(x, pool):
    x = SimpleImputer(strategy="median").fit(x[pool]).transform(x)
    return StandardScaler().fit(x[pool]).transform(x).clip(-5, 5)


def word_counts(text, n):
    analyzer = CountVectorizer(token_pattern=r"(?u)\b[^\W\d_]+(?:'[^\W\d_]+)?\b").build_analyzer()
    docs = [Counter(analyzer(row)) for row in text]
    matrix = DictVectorizer().fit(docs[:n]).transform(docs)
    lengths = [np.fromiter((len(w) for w in doc.elements()), float) for doc in docs]
    count = np.array([len(row) for row in lengths])
    sentences = text.str.count(r"[.!?]+").clip(lower=1).to_numpy(float)
    profile = np.array(
        [
            [len(doc), row.mean(), row.std(), *(np.mean(row > k) for k in range(3, 10))]
            if len(row)
            else [0.0] * 10
            for row, doc in zip(lengths, docs, strict=True)
        ]
    )
    return matrix, np.column_stack([count, count / sentences, profile])


def lexical_features(counts, stats, pool):
    df = np.asarray((counts[pool] > 0).sum(axis=0)).ravel()
    keep = np.flatnonzero(df >= 2)
    if len(keep) > 30000:
        total = np.asarray(counts[pool].sum(axis=0)).ravel()
        keep = keep[np.argsort(-total[keep], kind="stable")[:30000]]
    n = np.maximum(stats[:, 0], 1)

    def moments(freq):
        log = np.log1p(freq)
        return np.column_stack(
            [log, log**2, *(freq > k for k in (0, 1, 3, 6, 10, 15, 25, 40, 63, 100, 160, 250, 400))]
        )

    values = counts @ moments(df)
    values[pool] = counts[pool] @ moments(np.maximum(df - 1, 0))
    values /= n[:, None]
    values[:, 1] = np.sqrt(np.maximum(values[:, 1] - values[:, 0] ** 2, 0))
    terms = counts[:, keep]
    scale = np.minimum(stats[pool, 0].mean() / n, 5)
    return np.column_stack([stats, values]), diags(scale) @ terms


def recurring_numbers(text):
    pattern = r"(?:(\b\w+)\s+)?(" + NUMBER.removeprefix("(?u)") + ")"
    tokens = text.astype("string[python]").str.extractall(pattern)
    if tokens.empty:
        return None
    context = tokens[0].fillna("").str.casefold()
    values = pd.to_numeric(tokens[1].str.replace(",", "", regex=False), errors="coerce")
    valid = values.notna()
    return (
        tokens.index.get_level_values(0).to_numpy()[valid],
        context[valid].to_numpy(),
        values[valid].to_numpy(float),
    )


def number_profile(tokens, pool, size):
    rows, context, values = tokens
    fit = np.isin(rows, pool)
    if fit.sum() < len(pool):
        return None
    tag, mass = Counter(context[fit]).most_common(1)[0]
    if tag and mass > 0.25 * fit.sum():
        select = context == tag
        rows, values = rows[select], values[select]
        fit = fit[select]
    freq = Counter(values[fit])
    support = sorted(v for v, count in freq.most_common(16) if count >= 0.005 * fit.sum())
    if len(support) < 2 or sum(freq[v] for v in support) < 0.5 * fit.sum():
        return None
    hist = np.column_stack([np.bincount(rows[values == v], minlength=size) for v in support])
    count = hist.sum(axis=1)
    denom = np.maximum(count, 1)
    mean = (hist @ support) / denom
    sd = np.sqrt(np.maximum(0, hist @ np.square(support) / denom - mean**2))
    cumulative = (np.cumsum(hist, axis=1)[:, :-1] + 1) / (count[:, None] + 2)
    fields = np.column_stack([np.log1p(count), mean, sd, cumulative])
    fields[count == 0, 1:] = np.nan
    return fields, hist, support


def arithmetic(frame, pool, y):
    def candidates():
        yield from expressions(frame)
        for (a, x), (b, z) in combinations(numbers(frame.select_dtypes(include="number")), 2):
            for left, right, u, v in ((a, b, x, z), (b, a, z, x)):
                ratio = np.divide(u, v, out=np.full_like(u, np.nan, dtype=float), where=v != 0)
                yield f"{left} / {right}", ratio, {left, right}

    return select_proxy(candidates(), pool, y)


def ridge(x, pool, y, penalty):
    return Ridge(alpha=penalty, solver="lsqr", tol=1e-5).fit(x[pool], y).predict(x)


def grouped(frame, pool, y, fallback):
    groups = cohorts(frame, pool, y)
    if not groups:
        return fallback
    key = groups[0][2]
    slope = trend(frame, pool, y, groups)
    target = y
    if slope:
        _, time, beta, log = slope
        target = (np.log(y) if log else y) - beta * time[pool]
    means = pd.Series(target).groupby(key[pool]).mean()
    values = pd.Series(key).map(means).to_numpy()
    if slope:
        values = values + beta * time
        if log:
            values = np.exp(values.clip(-100, 100))
    return np.where((key >= 0) & np.isfinite(values), values, fallback)


def retrieval(frame, pool, query, y, coordinate, similarity):
    _, scores = similarity(frame, y, pool, query, text_limit=1500)
    scale = max(y.std(), 1e-8)
    estimates = {}
    neighbors = {}
    for strength in (0, 0.25, 1):
        for k in (8, 16):
            name = f"nn{k}_{strength}"
            estimates[name] = np.empty(len(query))
            neighbors[name] = np.empty((len(query), 4), dtype=int)
    for j, (row, score) in enumerate(zip(query, scores, strict=True)):
        raw = score / max(score.max(), 1e-6)
        distance = np.log1p(20 * np.abs(coordinate[pool] - coordinate[row]) / scale)
        for strength in (0, 0.25, 1):
            adjusted = raw - strength * distance
            closest = np.argsort(-adjusted, kind="stable")[:16]
            for k, beta in ((8, 8), (16, 12)):
                name = f"nn{k}_{strength}"
                idx = closest[:k]
                weights = np.exp(beta * (adjusted[idx] - adjusted[idx[0]]))
                estimates[name][j] = np.average(y[idx], weights=weights)
                neighbors[name][j] = pool[idx[:4]]
    return estimates, neighbors


class SharedReference:
    def __init__(self, frame, labels, similarity, experts):
        self.frame = frame.reset_index(drop=True)
        self.labels = labels
        self.similarity = similarity
        self.experts = experts
        self.strings = {}
        self.text = {}
        self.tokens = {}
        for key, col in self.frame.items():
            if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_datetime64_any_dtype(col):
                continue
            self.strings[key] = col.astype("string[python]").fillna("")

    def features(self, pool, query, render):
        assert not np.intersect1d(pool, query).size and pool.max() < len(self.labels)
        rows = self.frame
        dense = []
        numeric = []
        lexical = []
        text_terms = []
        categorical = []
        scales = []
        cues = [""] * len(query)
        for _, values in numbers(rows):
            valid = np.sort(values[pool][np.isfinite(values[pool])])
            if not len(valid):
                continue
            ranks = np.searchsorted(valid, values) / len(valid)
            logged = np.sign(values) * np.log1p(np.abs(values))
            numeric.append(logged)
            dense.extend([values, logged, ranks, ~np.isfinite(values)])
            lexical.append(values)
        for key, text in self.strings.items():
            length = text.str.len().to_numpy(float)
            fit = text.iloc[pool]
            if fit.nunique() == 2:
                numeric.append((text == fit.mode().iloc[0]).to_numpy(float))
            else:
                numeric.append(np.log1p(length))
            if np.median(length[pool]) < 100:
                categorical.append(text.str.slice(stop=256).to_numpy())
                continue
            if key not in self.text:
                self.text[key] = word_counts(text.str.slice(stop=6000), len(self.labels))
                self.tokens[key] = recurring_numbers(text)
            stats, terms = lexical_features(*self.text[key], pool)
            lexical.append(stats)
            dense.append(stats)
            if terms.shape[1]:
                text_terms.append(terms)
            if self.tokens[key] is None:
                continue
            profile = number_profile(self.tokens[key], pool, len(rows))
            if profile is None:
                continue
            fields, hist, support = profile
            scales.append(fields)
            dense.append(fields)
            if render:
                for j, row in enumerate(query):
                    if np.isfinite(fields[row, 1]):
                        counts = ", ".join(
                            f"{v:g} x {n}" for v, n in zip(support, hist[row], strict=True) if n
                        )
                        cues[j] += f"{key} recurring numbers, mean {fields[row, 1]:.3f}, counts {counts}. "
        dense.extend(numeric)
        x = standardize(np.column_stack(dense), pool)
        matrix = [csr_matrix(x)]
        if categorical:
            cats = np.column_stack(categorical)
            encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=2).fit(cats[pool])
            matrix.append(encoder.transform(cats))
        for block in text_terms:
            matrix.append(3 * TfidfTransformer(sublinear_tf=True).fit(block[pool]).transform(block))
        design = hstack(matrix, format="csr")
        text_design = None
        if text_terms:
            x = standardize(np.column_stack(lexical), pool)
            text_design = hstack([csr_matrix(x), *(0.8 * block for block in text_terms)], format="csr")
        return design, text_design, numeric, scales, cues

    def fit(self, pool, query, render):
        rows = self.frame
        y = self.labels[pool]
        design, text_design, numeric, scales, cues = self.features(pool, query, render)
        base = ridge(design, pool, y, 10)
        preds = {"ridge": base, "groups": grouped(rows, pool, y, base)}
        coordinate = base
        if text_design is not None:
            design = text_design
            coordinate = preds["lexical"] = ridge(design, pool, y, 10)
        if scales:
            feature = standardize(np.column_stack([*numeric, *scales]), pool)
            expanded = PolynomialFeatures(2, include_bias=False).fit(feature[pool]).transform(feature)
            coordinate = preds["numbers"] = ridge(expanded, pool, y, 100)
        proxy = arithmetic(rows, pool, y)
        if proxy:
            name, values, _, _ = proxy
            adjusted = calibrate(rows, pool, np.arange(len(rows)), y, proxy)
            coordinate = preds["arithmetic"] = np.where(np.isfinite(adjusted), adjusted, base)
            if render:
                for j, row in enumerate(query):
                    if np.isfinite(values[row]):
                        cues[j] += f"{name} = {values[row]:.6g}. "
        nearest, peers = retrieval(rows, pool, query, y, coordinate.clip(y.min(), y.max()), self.similarity)
        forecasts = {k: v[query].clip(y.min(), y.max()) for k, v in preds.items()}
        forecasts.update(self.experts(design, pool, query, y))
        forecasts.update(nearest)
        lookup, eligible = exact_estimates(rows, pool, query, y)
        if eligible:
            for name, pred in list(forecasts.items()):
                if name not in peers:
                    forecasts[name + "+keys"] = np.where(np.isfinite(lookup), lookup, pred)
        assert all(np.isfinite(v).all() for v in forecasts.values())
        return forecasts, peers, cues, proxy[0] if proxy else None

    def render(self, scores, peers, cues, selection):
        first, second = selection["primary"], selection["secondary"]
        weight, nn = selection["weight"], selection["neighbors"]
        estimates = scores[first] * (1 - weight) + scores[second] * weight
        prompts = []
        for j, cue in enumerate(cues):
            labels = ", ".join(f"{v:.6g}" for v in self.labels[peers[nn][j]])
            prompts.append(
                f"{cue}Nearest targets {labels}. Weighted neighbor mean {scores[nn][j]:.6g}. "
                "Reference estimate"
            )
        return estimates, prompts

    def predict(self, query, selection):
        scores, peers, cues, _ = self.fit(np.arange(len(self.labels)), query, True)
        return self.render(scores, peers, cues, selection)

    def crossfit(self):
        n = len(self.labels)
        blocks = [q for _, q in KFold(5, shuffle=True, random_state=11).split(np.arange(n))]
        inner = {}
        for i, j in combinations(range(5), 2):
            query = np.concatenate([blocks[i], blocks[j]])
            pool = np.setdiff1d(np.arange(n), query)
            scores = self.fit(pool, query, False)[0]
            inner[j, i] = {key: v[: len(blocks[i])] for key, v in scores.items()}
            inner[i, j] = {key: v[len(blocks[i]) :] for key, v in scores.items()}
        estimates = np.full(len(self.frame), np.nan)
        prompts = [""] * len(self.frame)
        report = []
        for i, query in enumerate([*blocks, np.arange(n, len(self.frame))]):
            others = [j for j in range(5) if j != i]
            pool = np.sort(np.concatenate([blocks[j] for j in others]))
            scores, peers, cues, formula = self.fit(pool, query, True)
            if i < 5:
                inner[5, i] = scores
            shared = sorted(set(scores).intersection(*(inner[i, j] for j in others)))
            validation = {k: np.concatenate([inner[i, j][k] for j in others]) for k in shared}
            target = self.labels[np.concatenate([blocks[j] for j in others])]
            loss = {k: float(np.mean((v - target) ** 2)) for k, v in validation.items()}
            nn = min((k for k in shared if k in peers), key=loss.get)
            first = min(shared, key=loss.get)
            best, second, weight = loss[first], first, 0.0
            for key, value in validation.items():
                for w in (0.25, 0.5):
                    pred = validation[first] * (1 - w) + value * w
                    mse = float(np.mean((pred - target) ** 2))
                    if mse < best and mse < 0.995 * loss[first]:
                        best, second, weight = mse, key, w
            report.append(
                {
                    "fold": i,
                    "primary": first,
                    "secondary": second,
                    "weight": weight,
                    "neighbors": nn,
                    "arithmetic": formula,
                    "inner_rmse": np.sqrt(best),
                    "candidates": loss,
                }
            )
            estimates[query], messages = self.render(scores, peers, cues, report[-1])
            for row, message in zip(query, messages, strict=True):
                prompts[row] = message
        return estimates, prompts, report
