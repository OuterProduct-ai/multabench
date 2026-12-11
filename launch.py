"""Kronecker-9B's MulTaBench runs on OuterProduct, one H100 Run per job:

  python launch.py seeds  --source ../MulTaBench   # a Run per (dataset, fold, seed) whose adapter is missing
  python launch.py test   --source ../MulTaBench   # a Run per (dataset, fold) whose 8 seeds are in and result isn't
  python launch.py status                          # adapters and results on the Volume
  python launch.py fetch                           # results and seeds.json to out/, for tables.py

--source is a MulTaBench checkout at PR #338's commit, which adds the wrapper (multabench/baselines/kronecker.py) and
its lock (requirements-kronecker.txt). Each job runs in that checkout, in an image with the lock's packages:

- seed: seed.py trains one seed, as `benchmark.py --model kron9b` trains each of its 8, and puts the seed's kept
  adapter and summary on the Volume at <dataset>/fold<k>/seed<s>.safetensors and seed<s>.json.
- test: writes the folder's seeds.json, then runs `benchmark.py --model kron9b-adapters` on that folder (predict.py):
  the 8 seeds' mean log-probabilities, scored by the benchmark. Its result JSON goes to results/<dataset>_<fold>.json.

The Volume's adapter folders have the layout of the Hugging Face repo outerproduct/kronecker-9b-multabench. Jobs
download the model and the datasets from the Hub at the revisions MulTaBench pins. A job whose output is on the Volume
is skipped, so rerunning a command starts only what is missing.
"""
import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import outerproduct as op

COMMIT = "74461495f75c5dc84ee175f4cf52caf8916b49d6"  # alanarazi7/MulTaBench PR #338
VOLUME = "multabench-kronecker-9b"
REMOTE = "/root/MulTaBench"
HERE = Path(__file__).resolve().parent
CORE_DATASETS = [
    "MUL_TEXT_SPOTIFY_GENRES", "MUL_TEXT_US_ACCIDENTS", "MUL_TEXT_WINE_REVIEW", "BIN_TEXT_KICKSTARTER_FUNDING",
    "MUL_TEXT_MICHELIN_RESTAURANTS", "MUL_TEXT_WOMEN_CLOTHING_REVIEW", "MUL_TEXT_DATA_SCIENTIST_SALARY",
    "BIN_TEXT_JIGSAW_TOXICITY", "BIN_TEXT_FAKE_JOB_POSTING", "MUL_TEXT_PRODUCT_SENTIMENT",
]  # longest first
EXTENDED_DATASETS = [
    "BIN_TEXT_CALIFORNIA_PRICES", "BIN_TEXT_IMDB_GENRE", "BIN_TEXT_OSHA_INJURY",
    "MUL_TEXT_AMERICAN_EAGLE_PRICES", "MUL_TEXT_BOOKS_GOODREADS", "MUL_TEXT_BOX_OFFICE",
    "MUL_TEXT_CONSUMER_COMPLAINT", "MUL_TEXT_KOREAN_DRAMA", "MUL_TEXT_MELBOURNE_AIRBNB",
    "MUL_TEXT_NEWS_CHANNEL",
]
DATASETS = CORE_DATASETS + EXTENDED_DATASETS
FOLDS = range(6)
SEEDS = range(42, 50)
# The allocator only: fewer out-of-memory errors from fragmentation, the same math.
ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def paths(volume, prefix: str = "") -> set[str]:
    async def gather():
        return {entry["path"] async for batch in volume.list(prefix) for entry in batch}
    return asyncio.run(gather())


def run(command: list[str], log: list[str]) -> None:
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.append(line)
    if proc.returncode:
        raise RuntimeError(f"{' '.join(command)} exited with {proc.returncode}")


def seed_job(client: op.OuterProductClient, dataset: str, fold: int, seed: int) -> None:
    volume = client.volumes.from_name(VOLUME)
    os.chdir(REMOTE)
    out, folder, log = Path("/tmp/out"), f"{dataset}/fold{fold}", []
    try:
        run([sys.executable, "seed.py", "--dataset_name", dataset, "--fold", str(fold), "--seed", str(seed),
             "--output_dir", str(out)], log)
    finally:
        volume.put(f"logs/{dataset}_{fold}_seed{seed}.log", "".join(log).encode())
    volume.put(f"{folder}/seed{seed}.safetensors", (out / f"seed{seed}.safetensors").read_bytes())
    volume.put(f"{folder}/seed{seed}.json", (out / f"seed{seed}.json").read_bytes())


def test_job(client: op.OuterProductClient, dataset: str, fold: int) -> None:
    volume = client.volumes.from_name(VOLUME)
    os.chdir(REMOTE)
    adapters, folder, log = Path("/tmp/adapters"), f"{dataset}/fold{fold}", []
    (adapters / folder).mkdir(parents=True, exist_ok=True)
    seeds = []
    for seed in SEEDS:
        (adapters / folder / f"seed{seed}.safetensors").write_bytes(
            bytes(volume.get(f"{folder}/seed{seed}.safetensors").bytes()))
        s = json.loads(bytes(volume.get(f"{folder}/seed{seed}.json").bytes()))
        seeds.append(dict(seed=s["seed"], step=s["step"], val_nll=s["val_nll"], val_error=s["val_error"]))
    meta = json.dumps(seeds, indent=1).encode()
    (adapters / folder / "seeds.json").write_bytes(meta)
    volume.put(f"{folder}/seeds.json", meta)
    try:
        run([sys.executable, "predict.py", "--adapters", str(adapters), "benchmark.py", "--model", "kron9b-adapters",
             "--dataset_name", dataset, "--fold", str(fold), "--size", "10k", "--output_dir", "/tmp/results",
             "--verbose"], log)
    finally:
        volume.put(f"logs/{dataset}_{fold}.log", "".join(log).encode())
    result = next(Path("/tmp/results").glob("*.json"))
    volume.put(f"results/{dataset}_{fold}.json", result.read_bytes())


def image(source: Path) -> op.Image:
    """The lock's packages, and the checkout's tracked files with seed.py and predict.py."""
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    if head != COMMIT:
        sys.exit(f"{source} is at {head}, not PR #338's commit {COMMIT}")
    tree = Path(tempfile.mkdtemp()) / "MulTaBench"
    tree.mkdir()
    archive = subprocess.run(["git", "-C", str(source), "archive", "HEAD"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
    for script in ("seed.py", "predict.py"):
        shutil.copy2(HERE / script, tree / script)
    pins = [line.split()[0] for line in (tree / "requirements-kronecker.txt").read_text().splitlines()
            if line and not line.startswith((" ", "#", "-"))]
    return op.Image.from_registry("python:3.12").with_uv_pip_install(*pins).add_local_dir(tree, REMOTE)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["seeds", "test", "status", "fetch"])
    parser.add_argument("--source", type=Path, help="seeds, test: the MulTaBench checkout at PR #338's commit")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--folds", default=",".join(map(str, FOLDS)))
    parser.add_argument("--hf_secret", help="an OuterProduct Secret holding a Hugging Face token, for the downloads")
    args = parser.parse_args()
    client = op.init()
    volume = client.volumes.create_if_missing(VOLUME)
    have = paths(volume)
    datasets, folds = args.datasets.split(","), [int(k) for k in args.folds.split(",")]
    if args.mode == "status":
        adapters = sum(f"{d}/fold{k}/seed{s}.safetensors" in have for d in datasets for k in folds for s in SEEDS)
        results = sum(f"results/{d}_{k}.json" in have for d in datasets for k in folds)
        return print(f"adapters {adapters}/{len(datasets) * len(folds) * len(SEEDS)}, "
                     f"results {results}/{len(datasets) * len(folds)}")
    if args.mode == "fetch":
        out = HERE / "out"
        fetched = sorted(p for p in have if p.startswith("results/") or p.endswith("/seeds.json"))
        for path in fetched:
            target = out / (path if path.startswith("results/") else f"adapters/{path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bytes(volume.get(path).bytes()))
        return print(f"{len(fetched)} files in {out}")
    if args.mode == "seeds":
        jobs = [(seed_job, (d, k, s), f"kron9b-{d}-{k}-seed{s}", 18) for s in SEEDS for d in datasets for k in folds
                if f"{d}/fold{k}/seed{s}.json" not in have]
    else:
        jobs = [(test_job, (d, k), f"kron9b-{d}-{k}-test", 4) for d in datasets for k in folds
                if f"results/{d}_{k}.json" not in have
                and all(f"{d}/fold{k}/seed{s}.json" in have for s in SEEDS)]
    if not jobs:
        return print("nothing to start")
    env = dict(ENV, **({"HF_TOKEN": client.secrets.from_name(args.hf_secret)} if args.hf_secret else {}))
    img = image(args.source)
    for fn, fn_args, name, hours in jobs:
        handle = client.run(fn=fn, args=fn_args, image=img, name=name.lower().replace("_", "-")[:60], gpu_type="H100",
                            gpu=1, cpu=8, memory_bytes=32 << 30, disk_bytes=100 << 30, env_vars=env,
                            timeout=hours * 3600)
        print(f"{handle.uid} {name}", flush=True)


if __name__ == "__main__":
    main()
