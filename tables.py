"""Builds results/ from Kronecker-9B's 120 result JSONs (60 core + 60 extended text classification) and seed metadata:

  python tables.py <MulTaBench checkout> <results_dir> results/ [adapters_or_ext_seeds]

`launch.py fetch` writes results and seeds.json under out/. Run with a Python that has MulTaBench's `leaderboard` extra
(bencheval). The other entries' results are the ones in the checkout's multabench/leaderboard/models/, and the boards
are the checkout's own export code: core (10 datasets), extended (10 datasets), and combined/all (20 datasets) text
classification, every entry scored on each (dataset, fold) by test_error.

- test_scores.csv: each (dataset, fold)'s tier, metric, value and test_error (120 rows).
- per_dataset.csv: each dataset's mean over the 6 folds, and our rank among entries with all 6 folds on it (20 rows).
- elo_core.csv: core text classification board (10 datasets, folds 0-5), top 20 and ours, 95% CI.
- elo_extended.csv: extended text classification board (10 datasets, folds 0-5), top 20 and ours, 95% CI.
- elo_combined.csv: combined text classification board (20 datasets, folds 0-5), top 20 and ours, 95% CI.
- seeds.csv: each seed's kept step and validation NLL (960 rows).
"""
import json
import os
import sys

import pandas as pd

ADAPTERS, REVISION = "outerproduct/kronecker-9b-multabench", "738ce9e55087b3124c49314ddbc34187a5503be5"
NAME = "Kronecker-9B"
BOARDS = {
    "elo_core.csv": dict(tier="core", task="classification", modality="text"),
    "elo_extended.csv": dict(tier="extended", task="classification", modality="text"),
    "elo_combined.csv": dict(tier="all", task="classification", modality="text"),
}
CORE_NAMES = {
    "BIN_TEXT_FAKE_JOB_POSTING": "Fake Job Posting",
    "BIN_TEXT_JIGSAW_TOXICITY": "Jigsaw Toxicity",
    "BIN_TEXT_KICKSTARTER_FUNDING": "Kickstarter Funding",
    "MUL_TEXT_DATA_SCIENTIST_SALARY": "Data Scientist Salary",
    "MUL_TEXT_MICHELIN_RESTAURANTS": "Michelin Restaurants",
    "MUL_TEXT_PRODUCT_SENTIMENT": "Product Sentiment",
    "MUL_TEXT_SPOTIFY_GENRES": "Spotify Genres",
    "MUL_TEXT_US_ACCIDENTS": "US Accidents",
    "MUL_TEXT_WINE_REVIEW": "Wine Review",
    "MUL_TEXT_WOMEN_CLOTHING_REVIEW": "Women Clothing Review",
}
EXTENDED_NAMES = {
    "BIN_TEXT_CALIFORNIA_PRICES": "California Prices",
    "BIN_TEXT_IMDB_GENRE": "IMDB Genre",
    "BIN_TEXT_OSHA_INJURY": "OSHA Injury",
    "MUL_TEXT_AMERICAN_EAGLE_PRICES": "American Eagle",
    "MUL_TEXT_BOOKS_GOODREADS": "Books Goodreads",
    "MUL_TEXT_BOX_OFFICE": "Box Office",
    "MUL_TEXT_CONSUMER_COMPLAINT": "Consumer Complaint",
    "MUL_TEXT_KOREAN_DRAMA": "Korean Drama",
    "MUL_TEXT_MELBOURNE_AIRBNB": "Melbourne Airbnb",
    "MUL_TEXT_NEWS_CHANNEL": "News Channel",
}
NAMES = {**CORE_NAMES, **EXTENDED_NAMES}
TIER = {**{d: "core" for d in CORE_NAMES}, **{d: "extended" for d in EXTENDED_NAMES}}


def value(metric: str, error: float) -> float:
    """The metric itself: AUC on the binary sets (test_error is 1 - AUC), log loss on the multiclass ones."""
    return 1 - error if metric == "roc_auc" else error


def main(checkout: str, results: str, out: str, adapters: str | None = None) -> None:
    sys.path.insert(0, checkout)
    from multabench.benchmark.collect import collect_results
    from multabench.leaderboard.export import ENTRY, _entry_board, _filters, entries, load_entries
    from multabench.result_keys import ResultKey, RunStatus

    os.makedirs(out, exist_ok=True)
    result_dirs = results.split(":")
    ours = pd.concat([collect_results(d) for d in result_dirs], ignore_index=True)
    ours[ResultKey.MODEL] = NAME
    expected = len(NAMES) * 6
    assert (ours[ResultKey.STATUS] == RunStatus.OK).all() and len(ours) == expected, (
        f"expected {expected} successful results, got {len(ours)}"
    )
    scores = ours[[ResultKey.DATASET, ResultKey.FOLD, ResultKey.METRIC, ResultKey.TEST_ERROR]].copy()
    scores.insert(0, "tier", scores[ResultKey.DATASET].map(TIER))
    scores.insert(4, "value", [value(m, e) for m, e in zip(scores[ResultKey.METRIC], scores[ResultKey.TEST_ERROR])])
    scores.sort_values(["tier", ResultKey.DATASET, ResultKey.FOLD]).to_csv(f"{out}/test_scores.csv", index=False)

    runs = pd.concat([load_entries(), entries({"frozen": ours})], ignore_index=True)
    filtered = {tuple(sorted(keys.items())): sub for keys, sub in _filters(runs)}

    all_runs = filtered[tuple(sorted(BOARDS["elo_combined.csv"].items()))]
    ok = all_runs[all_runs[ResultKey.STATUS] == RunStatus.OK]
    folds = ok.groupby([ENTRY, ResultKey.DATASET])[ResultKey.FOLD].nunique()
    mean = ok.groupby([ENTRY, ResultKey.DATASET])[ResultKey.TEST_ERROR].mean()[folds == 6].unstack()
    rows = []
    for tier, names in (("core", CORE_NAMES), ("extended", EXTENDED_NAMES)):
        for dataset in sorted(names):
            metric = scores.loc[scores[ResultKey.DATASET] == dataset, ResultKey.METRIC].iloc[0]
            column = mean[dataset].dropna()
            mine = column[NAME]
            rows.append({"tier": tier, "dataset": dataset, "name": names[dataset], "metric": metric,
                         "mean": value(metric, mine), "mean_test_error": mine,
                         "rank": int((column < mine).sum()) + 1, "entries": len(column),
                         "best_entry": column.idxmin(), "best_mean": value(metric, column.min())})
    per_ds = pd.DataFrame(rows)
    per_ds.to_csv(f"{out}/per_dataset.csv", index=False)

    from joblib import Parallel, delayed

    items = list(BOARDS.items())
    boards = Parallel(n_jobs=len(items))(
        delayed(_entry_board)(filtered[tuple(sorted(spec.items()))], 1000) for _, spec in items
    )
    for (filename, _), board in zip(items, boards, strict=True):
        board = board.copy()
        board.insert(0, "rank", range(1, len(board) + 1))
        keep = board[(board["rank"] <= 20) | (board[ENTRY] == NAME)]
        keep = keep[["rank", ENTRY, "elo", "elo_low", "elo_high", "datasets"]].assign(entries=len(board))
        for column in ("elo", "elo_low", "elo_high"):
            keep[column] = keep[column].round().astype(int)
        keep.to_csv(f"{out}/{filename}", index=False)
        print(f"=== {filename} ===", flush=True)
        print(keep.to_string(index=False), flush=True)

    if adapters and os.path.isfile(adapters):
        existing = pd.read_csv(f"{out}/seeds.csv") if os.path.exists(f"{out}/seeds.csv") else pd.DataFrame()
        extra = pd.DataFrame(json.load(open(adapters)))
        seeds_df = pd.concat([existing, extra], ignore_index=True).drop_duplicates(["dataset", "fold", "seed"])
        seeds_df.sort_values(["dataset", "fold", "seed"]).to_csv(f"{out}/seeds.csv", index=False)
    else:
        from huggingface_hub import hf_hub_download
        seeds = []
        for dataset in sorted(NAMES):
            for fold in range(6):
                name = f"{dataset}/fold{fold}/seeds.json"
                path = f"{adapters}/{name}" if adapters else hf_hub_download(ADAPTERS, name, revision=REVISION)
                for s in json.load(open(path)):
                    seeds.append({"dataset": dataset, "fold": fold, "seed": s["seed"], "kept_step": s["step"],
                                  "val_nll": s["val_nll"]})
        pd.DataFrame(seeds).to_csv(f"{out}/seeds.csv", index=False)
    print("=== per_dataset.csv ===", flush=True)
    print(per_ds.to_string(index=False), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
