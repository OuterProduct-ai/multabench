"""Builds results/ from Kronecker-9B's 60 result JSONs and the seeds.json of its 60 adapter folders:

  python tables.py <MulTaBench checkout> out/results results/ [out/adapters]

`launch.py fetch` writes both under out/. Without the last argument, the seeds.json files are read from the Hugging Face
repo at the revision this entry submitted.

Run it with a Python that has MulTaBench's `leaderboard` extra (bencheval). The other entries' results are the ones in
the checkout's multabench/leaderboard/models/, and the board is the checkout's own export code: the core text
classification board, every entry scored on each (dataset, fold) by test_error.

- test_scores.csv: each (dataset, fold)'s metric, its value and test_error.
- per_dataset.csv: each dataset's mean over the 6 folds, and our rank among the entries with all 6 folds on it.
- elo.csv: the 10-dataset board (folds 0-5), the top 20 entries and ours, with 95% intervals.
- seeds.csv: each seed's kept step and validation NLL.
"""
import json
import os
import sys

import pandas as pd

ADAPTERS, REVISION = "outerproduct/kronecker-9b-multabench", "6bb5d7feb23e06434bbdc3923a83ade9682cc0fe"
NAME = "Kronecker-9B"
BOARD = dict(tier="core", task="classification", modality="text")
NAMES = {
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


def value(metric: str, error: float) -> float:
    """The metric itself: AUC on the binary sets (test_error is 1 - AUC), log loss on the multiclass ones."""
    return 1 - error if metric == "roc_auc" else error


def main(checkout: str, results: str, out: str, adapters: str | None = None) -> None:
    sys.path.insert(0, checkout)
    from multabench.benchmark.collect import collect_results
    from multabench.leaderboard.export import ENTRY, _entry_board, _filters, entries, load_entries
    from multabench.result_keys import ResultKey, RunStatus

    os.makedirs(out, exist_ok=True)
    ours = collect_results(results)
    ours[ResultKey.MODEL] = NAME
    assert (ours[ResultKey.STATUS] == RunStatus.OK).all() and len(ours) == 60, "expected 60 successful results"
    scores = ours[[ResultKey.DATASET, ResultKey.FOLD, ResultKey.METRIC, ResultKey.TEST_ERROR]].copy()
    scores.insert(3, "value", [value(m, e) for m, e in zip(scores[ResultKey.METRIC], scores[ResultKey.TEST_ERROR])])
    scores.sort_values([ResultKey.DATASET, ResultKey.FOLD]).to_csv(f"{out}/test_scores.csv", index=False)

    runs = pd.concat([load_entries(), entries({"frozen": ours})], ignore_index=True)
    board_runs = next(sub for keys, sub in _filters(runs) if keys == BOARD)
    ok = board_runs[board_runs[ResultKey.STATUS] == RunStatus.OK]
    folds = ok.groupby([ENTRY, ResultKey.DATASET])[ResultKey.FOLD].nunique()
    mean = ok.groupby([ENTRY, ResultKey.DATASET])[ResultKey.TEST_ERROR].mean()[folds == 6].unstack()
    rows = []
    for dataset in sorted(NAMES):
        metric = scores.loc[scores[ResultKey.DATASET] == dataset, ResultKey.METRIC].iloc[0]
        column = mean[dataset].dropna()
        mine = column[NAME]
        rows.append({"dataset": dataset, "name": NAMES[dataset], "metric": metric, "mean": value(metric, mine),
                     "mean_test_error": mine, "rank": int((column < mine).sum()) + 1, "entries": len(column),
                     "best_entry": column.idxmin(), "best_mean": value(metric, column.min())})
    pd.DataFrame(rows).to_csv(f"{out}/per_dataset.csv", index=False)

    board = _entry_board(board_runs, 1000)
    board.insert(0, "rank", range(1, len(board) + 1))
    keep = board[(board["rank"] <= 20) | (board[ENTRY] == NAME)]
    keep = keep[["rank", ENTRY, "elo", "elo_low", "elo_high", "datasets"]].assign(entries=len(board))
    for column in ("elo", "elo_low", "elo_high"):
        keep[column] = keep[column].round().astype(int)
    keep.to_csv(f"{out}/elo.csv", index=False)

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
    print(keep.to_string(index=False))
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:5])
