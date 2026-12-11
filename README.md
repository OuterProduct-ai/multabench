# MulTaBench text classification with Kronecker-9B

License: [PolyForm Noncommercial 1.0.0](LICENSE).

Models: [huggingface.co/outerproduct/kronecker-9b-multabench](https://huggingface.co/outerproduct/kronecker-9b-multabench/tree/6bb5d7feb23e06434bbdc3923a83ade9682cc0fe)
at revision `6bb5d7fe`: the 480 LoRA adapters (CC BY-NC 4.0) for the 10 core text classification datasets (8 seeds for
each of the 60 core dataset-folds, with each folder's `seeds.json`).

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

Kronecker-9B is currently designed for tabular and relational classification with optional text columns, so we evaluate
on MulTaBench's 20 text classification datasets (10 core + 10 extended, folds 0–5 at `--size 10k`):

| Board | Datasets | Kronecker-9B Rank | Kronecker-9B Elo | 95% CI | #1 Entry | #1 Elo |
|---|---:|---:|---:|---|---|---:|
| **Core text classification** | 10 | **2 / 219** | **2291** | 2177–2510 | Causilo 1.5 (CASE) | 2292 |
| **Extended text classification** | 10 | **69 / 219** | **1730** | 1556–1907 | Causilo 1.5 (CASE) | 2319 |
| **Combined text classification (all)** | 20 | **30 / 219** | **1895** | 1791–2022 | Causilo 1.5 (CASE) | 2163 |

### Per-dataset results

Test metric per dataset, the mean over folds 0–5 at `--size 10k`:

#### Core text classification (10 datasets)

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

#### Extended text classification (10 datasets)

| Dataset | Metric | Kronecker-9B | Rank | Best entry | Its mean |
|---|---|---|---|---|---|
| California Prices | AUROC ↑ | 0.9942 | 60 / 219 | LimiX-2 (LightTAR) | 0.9954 |
| IMDB Genre | AUROC ↑ | **0.9424** | **1 / 219** | Kronecker-9B | 0.9424 |
| OSHA Injury | AUROC ↑ | 0.6149 | 66 / 219 | Causilo 1.5 (CASE) | 0.6418 |
| American Eagle | log loss ↓ | 0.1100 | 99 / 219 | LimiX-2 (CASE) | 0.0795 |
| Books Goodreads | log loss ↓ | 0.8178 | 65 / 219 | LimiX-2 (CASE) | 0.7933 |
| Box Office | log loss ↓ | 0.8777 | 46 / 219 | Causilo 1.5 (TILE) | 0.7751 |
| Consumer Complaint | log loss ↓ | 0.5551 | 126 / 219 | Causilo 1.5 (Frozen-L) | 0.5136 |
| Korean Drama | log loss ↓ | 1.8782 | 35 / 219 | Causilo 1.5 (TILE) | 1.7982 |
| Melbourne Airbnb | log loss ↓ | 1.4150 | 47 / 218 | Causilo 1.5 (Frozen-L) | 1.3579 |
| News Channel | log loss ↓ | 1.3031 | 184 / 219 | Causilo 1.5 (CASE) | 1.1211 |

- **Rank** is our place among entries with all 6 folds on that dataset by mean test error over folds 0–5 (1 − AUROC on
  the binary datasets, log loss on the others; Melbourne Airbnb has 218 complete entries).
- Each fold trains on 10,000 rows and tests on 5,000, except smaller datasets (Fake Job Posting 8,483–8,484 /
  4,241–4,242; Product Sentiment 3,394 / 1,697; Box Office 4,938–4,939 / 2,469–2,470; OSHA Injury 3,231–3,232 /
  1,615–1,616; Books Goodreads 2,644–2,645 / 1,322–1,323; Korean Drama 1,098 / 549; IMDB Genre 533–534 / 266–267).

### Elo boards

#### Combined text classification (all 20 datasets, top 20 and ours)

| # | Entry | Elo | 95% CI |
|---|---|---|---|
| 1 | Causilo 1.5 (CASE) | 2163 | 2024–2370 |
| 2 | LimiX-2 (CASE) | 2120 | 1998–2303 |
| 3 | Kumo-Tabular (CASE) | 2103 | 1985–2270 |
| 4 | TabFM (CASE) | 2086 | 1973–2250 |
| 5 | Kumo-Tabular-M (CASE) | 2046 | 1945–2192 |
| 6 | Causilo 1.5 (TAR-L) | 2017 | 1941–2125 |
| 7 | Mitra-v2 (CASE) | 2003 | 1909–2151 |
| 8 | LimiX-2 (TAR-L) | 2002 | 1931–2094 |
| 9 | Causilo 1.5 (LightTAR) | 1993 | 1915–2119 |
| 10 | Causilo 1.5 (TILE) | 1992 | 1848–2261 |
| 11 | Kumo-Tabular (LightTAR) | 1973 | 1910–2072 |
| 12 | Kumo-Tabular (TAR-L) | 1961 | 1882–2059 |
| 13 | TabPFN-3.5 (CASE) | 1960 | 1869–2092 |
| 14 | Causilo 1.5 (Frozen-L) | 1957 | 1868–2085 |
| 15 | LimiX-2 (TILE) | 1954 | 1806–2186 |
| 16 | TabFM (TILE) | 1952 | 1826–2167 |
| 17 | Kumo-Tabular (TILE) | 1951 | 1816–2168 |
| 18 | Kumo-Tabular-M (LightTAR) | 1943 | 1883–2040 |
| 19 | Kumo-Tabular-M (TILE) | 1939 | 1803–2143 |
| 20 | TabFM (TAR-L) | 1934 | 1881–2018 |
| **30** | **Kronecker-9B** | **1895** | **1791–2022** |

#### Core text classification (10 datasets, top 20 and ours)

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

#### Extended text classification (10 datasets, top 10 and ours)

| # | Entry | Elo | 95% CI |
|---|---|---|---|
| 1 | Causilo 1.5 (CASE) | 2319 | 2223–2523 |
| 2 | LimiX-2 (CASE) | 2254 | 2158–2455 |
| 3 | Kumo-Tabular (CASE) | 2191 | 2111–2361 |
| 4 | TabFM (CASE) | 2148 | 2063–2335 |
| 5 | Causilo 1.5 (TILE) | 2142 | 2015–2438 |
| 6 | Causilo 1.5 (Frozen-L) | 2118 | 1980–2381 |
| 7 | LimiX-2 (Frozen-L) | 2096 | 1991–2291 |
| 8 | Kumo-Tabular-M (CASE) | 2096 | 2025–2254 |
| 9 | LimiX-2 (TILE) | 2076 | 1959–2314 |
| 10 | Mitra-v2 (CASE) | 2059 | 1950–2282 |
| **69** | **Kronecker-9B** | **1730** | **1556–1907** |

- The boards are our computation, not the maintainers'. We ran MulTaBench's own export code at upstream commit
  [`404f996`](https://github.com/alanarazi7/MulTaBench/tree/404f996bc16de82891ef3d0bd90a352656a7f3ae) over its 218
  entries plus our 120 results (`tables.py`).
- That code is bencheval's `compute_elo` with each dataset a task and each fold a split (`task_col=dataset`,
  `seed_column=fold`). It scores test error over folds 0–5, anchors RandomForest at 1000, and bootstraps the datasets
  1,000 times for the intervals.

[`results/`](results/):

- `test_scores.csv`: all 120 (dataset, fold) results (60 core + 60 extended), each with its tier, metric name, value and test error.
- `per_dataset.csv`: all 20 datasets' means over folds, our rank, and the best entry.
- `elo_core.csv`: core text classification Elo board (10 datasets, top 20 and ours).
- `elo_extended.csv`: extended text classification Elo board (10 datasets, top 20 and ours).
- `elo_combined.csv`: combined text classification Elo board (all 20 datasets, top 20 and ours).
- `seeds.csv`: all 960 seeds' kept step and validation NLL (480 core + 480 extended).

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
H100-hours for all 60 core dataset-folds.

```sh
git clone https://github.com/alanarazi7/MulTaBench && cd MulTaBench
git fetch origin pull/338/head && git checkout 74461495f75c5dc84ee175f4cf52caf8916b49d6  # until #338 lands
source init.sh kronecker
python benchmark.py --model kron9b-adapters --dataset_name MUL_TEXT_WINE_REVIEW --fold 0  # our adapters
python benchmark.py --model kron9b --dataset_name MUL_TEXT_WINE_REVIEW --fold 0           # trains the 8 seeds
```

`kron9b` takes 4 h (Product Sentiment) to 31–33 h (Spotify Genres, US Accidents) per dataset-fold on one H100, and about
960–1,180 H100-hours for all 60 core dataset-folds.

**On OuterProduct with this repository.** `seeds` starts a Run for each of the 960 (dataset, fold, seed) whose adapter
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
