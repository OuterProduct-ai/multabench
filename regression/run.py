"""Prepare one MulTaBench fold, train one seed per GPU, then average predictions."""

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from kronecker import MODEL, REVISION
from multabench import (
    SPLITS,
    MulTaBenchDatasetID,
    hf_repo_id,
    load_split,
    revision,
)
from multabench.baselines.preprocessing.validation import split_to_val
from regression_neighbors import encode_neighbors
from transformers import AutoTokenizer

from regression import run

STRATEGY = json.loads(Path(__file__).with_name("strategy.json").read_text())
MEMBERS = {item["seed"]: item for item in STRATEGY["members"]}


def seed_task(metadata, seed):
    head = MEMBERS[seed]["head"]
    return {
        **metadata,
        "adapter_rate": STRATEGY["adapter_rate"],
        "max_epochs": STRATEGY["max_epochs"],
        "seed": seed,
        "train_tokens": 4096,
        **STRATEGY["heads"][head],
    }


def prepare(directory, dataset, fold):
    split = load_split(dataset, fold=fold, with_image_files=False)
    x, v, y, z = split_to_val(split.x_train, split.y_train, is_cls=False)
    metadata = {
        "dataset": dataset.name,
        "fold": fold,
        "target": y.name,
        "revision": revision(hf_repo_id(dataset)),
    }
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    directory.mkdir(parents=True)
    encode_neighbors(metadata, directory, tokenizer, x, v, split.x_test, y, z)
    (directory / "task.json").write_text(json.dumps(metadata, indent=2))


@dataclass
class LocalVolume:
    root: Path

    def get(self, key):
        path = self.root / key
        if not path.is_file():
            raise FileNotFoundError(path)
        return LocalFile(path)

    def put(self, key, data):
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, Path):
            shutil.copyfile(data, path)
        else:
            path.write_bytes(data)


@dataclass
class LocalFile:
    path: Path

    def bytes(self):
        return self.path.read_bytes()


def ensemble(directory, metadata):
    predictions = {"val": [], "test": []}
    weights = []
    for seed, member in MEMBERS.items():
        folder = directory / str(seed)
        result = json.loads((folder / "result.json").read_text())
        if result["sha256"] != metadata["sha256"] or result["seed"] != seed:
            raise ValueError(f"Wrong fold input or seed in {folder}")
        with np.load(folder / "predictions.npz") as arrays:
            for part, rows in predictions.items():
                values = arrays[part].astype(float)
                if values.shape != (metadata[part]["rows"],) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {part} predictions in {folder}")
                rows.append(values)
        weights.append(member["weight"])
    return {part: np.average(rows, axis=0, weights=weights) for part, rows in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("directory", type=Path)
    prep.add_argument(
        "dataset", choices=[d.name for d in MulTaBenchDatasetID if d.value.startswith("core-text-reg-")]
    )
    prep.add_argument("fold", type=int, choices=range(SPLITS))
    train = commands.add_parser("train")
    train.add_argument("directory", type=Path)
    train.add_argument("seed", type=int, choices=MEMBERS)
    combine = commands.add_parser("combine")
    combine.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    if args.command == "prepare":
        prepare(directory, MulTaBenchDatasetID[args.dataset], args.fold)
        return
    metadata = json.loads((directory / "task.json").read_text())
    if args.command == "train":
        task = seed_task(metadata, args.seed)
        run(LocalVolume(directory), str(args.seed), args.seed, task, "input.npz")
    else:
        np.savez(directory / "ensemble.npz", **ensemble(directory, metadata))


if __name__ == "__main__":
    main()
