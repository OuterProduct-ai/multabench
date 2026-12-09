# MulTaBench text classification with Kronecker-9B

License: [PolyForm Noncommercial 1.0.0](LICENSE).

Models: [huggingface.co/outerproduct/kronecker-9b-multabench](https://huggingface.co/outerproduct/kronecker-9b-multabench/tree/6bb5d7feb23e06434bbdc3923a83ade9682cc0fe)
at revision `6bb5d7fe`: the 480 LoRA adapters (CC BY-NC 4.0), 8 seeds for each of the 60 dataset-folds, with each
folder's `seeds.json`.

Kronecker-9B is our entry on [MulTaBench](https://github.com/alanarazi7/MulTaBench), submitted in
[alanarazi7/MulTaBench#338](https://github.com/alanarazi7/MulTaBench/pull/338). It fine-tunes
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) with LoRA on each fold's training rows and reads it as a decision
model. Blog post:
[Tabular classification with language models](https://www.outerproduct.com/blog/tabular-classification-with-language-models).

This repository holds our results and the code to run the entry on
[OuterProduct](https://docs.outerproduct.com/introduction), trimmed from the launcher that ran it.
It needs `OUTERPRODUCT_API_KEY` ([Quickstart](https://docs.outerproduct.com/quickstart)). Each seed and each
dataset-fold's test is one H100 [Run](https://docs.outerproduct.com/runs), and adapters and results live on a
[Volume](https://docs.outerproduct.com/volumes).

## Results

**#2 of 219** on MulTaBench's core text classification Elo board: **2291** (95% CI 2177–2510), 1 point behind
Causilo 1.5 (CASE) at 2292.

Kronecker-9B is currently designed for tabular and relational classification with optional text columns, so we only
consider that subset: MulTaBench's 10 core text classification datasets.

Test metric per dataset, the mean over folds 0–5 at `--size 10k`:

| Dataset | Metric | Kronecker-9B | Rank of 219 | Best entry | Its mean |
|---|---|---|---|---|---|
| Fake Job Posting | AUROC ↑ | 0.9692 | 39 | Causilo 1.5 (CASE) | 0.9781 |
| Jigsaw Toxicity | AUROC ↑ | **0.9688** | 1 | Kronecker-9B | 0.9688 |
| Kickstarter Funding | AUROC ↑ | 0.8181 | 27 | Causilo 1.5 (TILE) | 0.8324 |
| Data Scientist Salary | log loss ↓ | 1.0621 | 12 | Mitra-v2 (LightTAR) | 1.0401 |
| Michelin Restaurants | log loss ↓ | 0.5506 | 30 | Causilo 1.5 (LightTAR) | 0.5354 |
| Product Sentiment | log loss ↓ | **0.3299** | 1 | Kronecker-9B | 0.3299 |
| Spotify Genres | log loss ↓ | 1.2687 | 29 | LimiX-2 (CASE) | 0.9803 |
| US Accidents | log loss ↓ | 0.1666 | 106 | Causilo 1.5 (TILE) | 0.1317 |
| Wine Review | log loss ↓ | 0.5882 | 2 | TabFM (CASE) | 0.5863 |
| Women Clothing Review | log loss ↓ | **0.5946** | 1 | Kronecker-9B | 0.5946 |

- **Rank** is our place among the board's 219 entries by the dataset's mean test error over the 6 folds (1 − AUROC on
  the binary datasets, log loss on the others).
- Each fold trains on 10,000 rows and tests on 5,000, except Fake Job Posting (8,483–8,484 / 4,241–4,242) and Product
  Sentiment (3,394 / 1,697).

The board, top 20 and ours:

| # | Entry | Elo | 95% CI |
|---|---|---|---|
| 1 | Causilo 1.5 (CASE) | 2292 | 2128–2625 |
| 2 | **Kronecker-9B** | **2291** | 2177–2510 |
| 3 | Kumo-Tabular (CASE) | 2262 | 2106–2561 |
| 4 | TabFM (CASE) | 2260 | 2107–2547 |
| 5 | LimiX-2 (CASE) | 2255 | 2106–2532 |
| 6 | Kumo-Tabular-M (CASE) | 2225 | 2082–2494 |
| 7 | Kumo-Tabular (LightTAR) | 2224 | 2140–2394 |
| 8 | Causilo 1.5 (LightTAR) | 2223 | 2138–2405 |
| 9 | Kumo-Tabular-M (LightTAR) | 2214 | 2125–2395 |
| 10 | Causilo 1.5 (TAR-L) | 2213 | 2125–2382 |
| 11 | TabPFN-3.5 (CASE) | 2197 | 2062–2455 |
| 12 | LimiX-2 (LightTAR) | 2196 | 2094–2390 |
| 13 | Kumo-Tabular (TAR-L) | 2195 | 2104–2376 |
| 14 | Mitra-v2 (CASE) | 2175 | 2049–2400 |
| 15 | LimiX-2 (TAR-L) | 2175 | 2074–2345 |
| 16 | Kumo-Tabular-M (TAR-L) | 2158 | 2056–2329 |
| 17 | TabPFN-3.5 (LightTAR) | 2151 | 2066–2303 |
| 18 | Causilo (CASE) | 2148 | 2015–2390 |
| 19 | Mitra-v2 (LightTAR) | 2144 | 2044–2314 |
| 20 | TabFM (TAR-L) | 2142 | 2054–2284 |

- The board is our computation, not the maintainers'. We ran MulTaBench's own export code at upstream commit
  [`404f996`](https://github.com/alanarazi7/MulTaBench/tree/404f996bc16de82891ef3d0bd90a352656a7f3ae) over its 218
  entries plus our 60 results (`tables.py`).
- That code is bencheval's `compute_elo` with each dataset a task and each fold a split (`task_col=dataset`,
  `seed_column=fold`). It scores test error over folds 0–5, anchors RandomForest at 1000, and bootstraps the datasets
  1,000 times for the intervals.

[`results/`](results/):

- `test_scores.csv`: all 60 (dataset, fold) results, each with its metric name, value and test error.
- `per_dataset.csv`: each dataset's mean over folds, our rank, and the best entry.
- `elo.csv`: the board above.
- `seeds.csv`: each of the 480 seeds' kept step and validation NLL, as in the adapters' `seeds.json`.

## Method

- **Prompt.** Each row is written as `column: value` lines, each cell cut to 1,000 characters and the row to 6,000.
  It is preceded by its 8 nearest training rows and their answers, by TF-IDF (the mean of per-column cosines), with
  their cells cut to 256 characters and at most 2,048 tokens of examples. The options are listed after the row.
- **Model.** `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, read as a decision model. The
  prediction is the softmax over the options' key tokens. It reads the raw text, with no frozen encoders, so it is an
  end-to-end entry.
- **Training.** LoRA rank 64, α 128, dropout 0.1, on every linear layer of the language model. Learning rate 8e-5,
  batch 32, AdamW with weight decay 0.01, 0.15 epochs of warmup, then constant. A held-out 10% of each fold's training
  rows is the validation set.
- **Stopping.** Validation NLL every max(10, ⌈updates per epoch / 8⌉) updates. A seed stops once an EMA of it (weight
  0.3 on the newest) rises more than 10% above its lowest value, after at least 4 evaluations and max(300 updates, 2
  epochs); at most 4,000 updates or 900 minutes. Each seed is kept at its lowest-validation-NLL step.
- **Ensemble.** 8 seeds (42–49). The prediction is their mean log-probability, renormalized.

The wrapper that does all of this is not copied here. It is `multabench/baselines/kronecker.py` in PR #338, at commit
[`7446149`](https://github.com/alanarazi7/MulTaBench/blob/74461495f75c5dc84ee175f4cf52caf8916b49d6/multabench/baselines/kronecker.py),
with its lock `requirements-kronecker.txt`. Its `kron9b` trains the 8 seeds and predicts. Its `kron9b-adapters`
predicts with the adapters on Hugging Face instead of training.

## How our runs ran

- **One Run per seed.** `seed.py` trains one seed of `kron9b` on one dataset-fold and keeps its adapter, so the 8 seeds
  of a dataset-fold train on 8 GPUs at once.
- **Merged test predictions.** Our submitted results came from predicting with each seed in its own Run and taking the
  8 seeds' mean log-probability afterwards. That is the same computation as `kron9b-adapters`, which this repository's
  `test` job runs. On Product Sentiment fold 1 and Fake Job Posting fold 1, `kron9b-adapters` reproduces our stored
  test scores exactly.
- **Preemptible GPUs.** Our seeds saved resume checkpoints, and a preempted seed continued from its last one. This
  repository's launcher has no resume: a preempted seed restarts.

## Reproduce

**On one H100 with MulTaBench.** `kron9b` and `kron9b-adapters` are in MulTaBench once PR #338 lands; until then,
check out its commit. `kron9b-adapters` skips the training: about 8 to 92 minutes per dataset-fold, and about 54
H100-hours for all 60.

```sh
git clone https://github.com/alanarazi7/MulTaBench && cd MulTaBench
git fetch origin pull/338/head && git checkout 74461495f75c5dc84ee175f4cf52caf8916b49d6  # until #338 lands
source init.sh kronecker
python benchmark.py --model kron9b-adapters --dataset_name MUL_TEXT_WINE_REVIEW --fold 0  # our adapters
python benchmark.py --model kron9b --dataset_name MUL_TEXT_WINE_REVIEW --fold 0           # trains the 8 seeds
```

`kron9b` takes 4 h (Product Sentiment) to 31–33 h (Spotify Genres, US Accidents) per dataset-fold on one H100, and about
960–1,180 H100-hours for all 60.

**On OuterProduct with this repository.** `seeds` starts a Run for each of the 480 (dataset, fold, seed) whose adapter
is missing. `test` starts a Run for each dataset-fold whose 8 seeds are in and whose result isn't. Rerun either to
start only what is missing.

```sh
uv sync
export OUTERPRODUCT_API_KEY=...
git clone https://github.com/alanarazi7/MulTaBench ../MulTaBench
git -C ../MulTaBench fetch origin pull/338/head
git -C ../MulTaBench checkout 74461495f75c5dc84ee175f4cf52caf8916b49d6
uv run launch.py seeds --source ../MulTaBench
uv run launch.py status
uv run launch.py test --source ../MulTaBench
uv run launch.py fetch                    # out/results/ and out/adapters/
(cd ../MulTaBench && source init.sh)      # MulTaBench's venv, which has bencheval
../MulTaBench/.venv/bin/python tables.py ../MulTaBench out/results results out/adapters
```

- `--datasets` and `--folds` narrow a command to some datasets or folds.
- Each Run downloads Qwen3.5-9B and the dataset from Hugging Face at MulTaBench's pinned revisions. Pass
  `--hf_secret <name>`, an OuterProduct Secret holding a Hugging Face token, for authenticated downloads.
- Triton compiles fla's kernels on each Run's first step, which takes about 5 minutes.
