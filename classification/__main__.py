"""Score the eight-member classifier on one MulTaBench fold."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from multabench import DEFAULT_SIZE, SPLITS, SupervisedTask, list_datasets, load_split
from multabench.baselines.kronecker import Kronecker9B, Kronecker9BAdapters
from multabench.result_keys import ResultKey
from multabench.utils.devices import get_device


def main():
    datasets = {
        d.id.name: d.id
        for d in list_datasets(modality="text")
        if d.task in (SupervisedTask.BINARY, SupervisedTask.MULTICLASS)
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=sorted(datasets))
    parser.add_argument("fold", type=int, choices=range(SPLITS))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--adapters", type=Path, help="Local adapter root in the Hub layout")
    source.add_argument("--train", action="store_true", help="Fit all eight members before scoring")
    args = parser.parse_args()

    dataset = datasets[args.dataset]
    split = load_split(dataset, fold=args.fold, with_image_files=False)
    classifier = Kronecker9B if args.train else Kronecker9BAdapters
    model = classifier(
        problem_type=split.task_type, device=get_device(), dataset=dataset, fold=args.fold, size=DEFAULT_SIZE
    )
    if args.adapters is not None:
        model.RECIPE = replace(model.RECIPE, adapters=str(args.adapters), adapters_revision=None)
    model.fit(split.x_train, split.y_train)
    metrics = model.score_all_metrics(split.x_test, split.y_test)
    key = ResultKey.TEST_SCORE if split.task_type == SupervisedTask.BINARY else ResultKey.TEST_ERROR
    print(json.dumps({"dataset": args.dataset, "fold": args.fold, metrics[ResultKey.METRIC]: metrics[key]}))


if __name__ == "__main__":
    main()
