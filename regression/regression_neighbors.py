import hashlib
import json

import numpy as np
import pandas as pd
from kronecker import Recipe, cell_text, row_evidence
from regression_config import LONG_LIMITS
from regression_mixture import expert_estimates
from regression_reference import cohorts, compact, matched, residual_offsets
from regression_shared import SharedReference
from scipy.sparse import csr_matrix, hstack
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import normalize


def column_vectors(column, pool):
    fit = column.iloc[pool]
    if pd.api.types.is_numeric_dtype(fit) and not pd.api.types.is_bool_dtype(fit):
        values = np.sort(fit.dropna().to_numpy(dtype=float))
        edges = np.linspace(0, 1, 24)
        data = column.to_numpy(dtype=float, na_value=np.nan)
        ranks = (np.searchsorted(values, data, "left") + np.searchsorted(values, data, "right")) / (
            2 * len(values)
        )
        block = np.maximum(0, 1 - np.abs(ranks[:, None] - edges) * 8)
        block[~np.isfinite(data)] = 0
        return normalize(csr_matrix(block.astype(np.float32)))
    texts = [cell_text(v) or "" for v in column]
    vec = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32
    )
    try:
        vec.fit(texts[i] for i in pool)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc):
            raise
        return csr_matrix((len(column), 1), dtype=np.float32)
    return vec.transform(texts)


def similarity_scores(frame, labels, pool, query, text_limit=None):
    assert not np.intersect1d(pool, query).size
    ranks = rankdata(labels).astype(np.float32)
    z = (ranks - ranks.mean()) / max(ranks.std(), 1e-6)
    blocks = {}
    weights = {}
    for key, column in frame.items():
        if column.iloc[pool].nunique() < 2:
            continue
        if text_limit and not (
            pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column)
        ):
            column = column.astype("string").str.slice(stop=text_limit)
        block = column_vectors(column, pool)
        fit = block[pool]
        diag = fit.multiply(fit).sum(axis=1).A1
        total = fit @ (fit.T @ z) - diag * z
        count = fit @ fit.sum(axis=0).A1 - diag
        agreement = np.mean(z * total / (count + 2))
        weights[key] = float(0.025 + max(0, agreement))
        blocks[key] = block * np.sqrt(weights[key])
    vectors = hstack(list(blocks.values()), format="csr", dtype=np.float32)
    index = vectors[pool].T.tocsr()
    important = sorted(weights, key=weights.get, reverse=True)[:8]

    def similarities():
        for start in range(0, len(query), 128):
            rows = query[start : start + 128]
            scores = (vectors[rows] @ index).toarray()
            yield from scores

    return important, similarities()


def text_fields(frame, pool):
    for name, col in frame.items():
        if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_datetime64_any_dtype(col):
            continue
        words = col.astype("string").fillna("")
        if words.iloc[pool].str.len().median() >= 100:
            yield name, words.str.slice(stop=6000)


def adaptive_reference(x, labels):
    pool = np.arange(len(x))
    if next(text_fields(x, pool), None) is not None:
        return "shared"
    groups = cohorts(x, pool, labels)
    return "matched" if groups and groups[0][0] >= 0.35 else "calibrated"


def encode_neighbors(task, folder, tokenizer, x, v, test, y, z):
    fit_frame = pd.concat([x, v], verify_integrity=True)
    frame = pd.concat([fit_frame, test], verify_integrity=True)
    n, m = len(x), len(v)
    labels = y.to_numpy(dtype=float)
    arm = adaptive_reference(x, labels)
    assert frame.dtypes.equals(fit_frame.dtypes)
    inputs = {"train_y": labels, "val_y": z.to_numpy(dtype=float)}
    instruction = "Estimate the target using the supplied fields and comparable records."
    shell = tokenizer.apply_chat_template(
        [{"role": "system", "content": instruction}, {"role": "user", "content": "%%"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    recipe = Recipe(**LONG_LIMITS, row_chars=6000)
    questions = [row_evidence(row, recipe) for part in (x, v, test) for row in part.to_dict("records")]
    offsets = np.full(len(frame), np.nan)
    requests = [None] * len(frame)
    parts = [("train", 0, n), ("val", n, n + m)]
    groups = list(KFold(5, shuffle=True, random_state=11).split(x))
    groups.append((np.arange(n), np.arange(n, n + m)))
    if len(test):
        parts.append(("test", n + m, len(frame)))
        groups.append((np.arange(n), np.arange(n + m, len(frame))))
    if arm == "shared":
        model = SharedReference(fit_frame, labels, similarity_scores, expert_estimates)
        estimates, descriptions, report = model.crossfit()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "selection.json").write_text(json.dumps(report, indent=2))
        if len(test):
            inference = SharedReference(frame, labels, similarity_scores, expert_estimates)
            values, messages = inference.predict(groups[-1][1], report[-1])
            estimates = np.concatenate([estimates, values])
            descriptions.extend(messages)
    for fit, query in groups:
        rows = fit_frame if query[0] < n + m else frame
        if arm == "shared":
            values = estimates[query]
            cues = [descriptions[i] for i in query]
            offsets[query] = np.clip(values, labels[fit].min(), labels[fit].max())
            for i, cue in zip(query, cues, strict=True):
                requests[i] = shell.replace(
                    "%%",
                    f"Predict {y.name} on the recorded scale.\n{questions[i]}\n"
                    f"{cue} {offsets[i]:.6g}.\n{y.name}?",
                )
            continue
        important, scores = similarity_scores(rows, labels[fit], fit, query)
        render = matched if arm == "matched" else compact
        neighbors = render(rows, labels[fit], fit, query, important, scores)
        for i, (examples, ref, median) in zip(query, neighbors, strict=True):
            offsets[i] = ref
            requests[i] = shell.replace(
                "%%",
                f"Predict {y.name} on the recorded scale. Comparable records, closest last, followed by {y.name}.\n"
                f"{examples}\nReference {ref:.6g}, median {median:.6g}.\n"
                f"Record to predict\n{questions[i]}\n{y.name}?",
            )
    for fit, query in groups:
        rows = fit_frame if query[0] < n + m else frame
        offsets[query] = residual_offsets(rows, fit, query, labels[fit], offsets[query])
    assert np.isfinite(offsets).all()
    folder.mkdir(parents=True, exist_ok=True)
    for part, start, end in parts:
        ids = [
            t.ids
            for t in tokenizer.backend_tokenizer.encode_batch_fast(
                requests[start:end], add_special_tokens=False
            )
        ]
        inputs[part] = np.concatenate(ids).astype(np.int32)
        lengths = inputs[part + "_lengths"] = np.array(list(map(len, ids)), dtype=np.int32)
        inputs[part + "_offset"] = offsets[start:end]
        task[part] = {
            "rows": len(ids),
            "tokens": int(lengths.sum()),
            "longest": int(lengths.max()),
            "examples": 0 if arm == "shared" else 8,
        }
    np.savez_compressed(folder / "input.npz", **inputs)
    task["sha256"] = hashlib.sha256((folder / "input.npz").read_bytes()).hexdigest()
    task["text_limits"] = dict(LONG_LIMITS)
    task["text_limits"]["example_tokens"] = max(recipe.example_tokens, task["train"]["longest"])
    return arm
