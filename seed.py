"""One seed of Kronecker-9B on one (dataset, fold), trained as `benchmark.py --model kron9b` trains each of its 8 seeds;
it runs in a MulTaBench checkout that has the wrapper (PR #338). Writes the seed's kept adapter and its summary:

  python seed.py --dataset_name MUL_TEXT_WINE_REVIEW --fold 0 --seed 42 --output_dir out
  -> out/seed42.safetensors, out/seed42.json (seed, kept step, validation NLL, step it stopped at)
"""
import argparse
import json
import os
import time
from dataclasses import replace

from safetensors.torch import save_file

from multabench.baselines.kronecker import Kronecker9B
from multabench.benchmark.load import load_multabench_dataset, split_dataset
from multabench.benchmark.splits import Size
from multabench.datasets.all_datasets import MulTaBenchDatasetID
from multabench.utils.devices import get_device

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    # The data path of evaluate_on_loaded_dataset, at the leaderboard's --size 10k.
    dataset_id = MulTaBenchDatasetID[args.dataset_name]
    dataset = load_multabench_dataset(dataset_id, with_image_files=False)
    split = split_dataset(dataset, fold=args.fold, size=Size.TEN_K)
    Kronecker9B.RECIPE = replace(Kronecker9B.RECIPE, seeds=(args.seed,))
    model = Kronecker9B(problem_type=dataset.task_type, device=get_device(), verbose=True, dataset=dataset_id,
                        image_folder=dataset.image_folder, image_column=dataset.image_column, fold=args.fold,
                        size=Size.TEN_K)
    start = time.time()
    model.fit(split.x_train, split.y_train)
    state = model.model_.states[0]
    save_file({name: tensor.float().contiguous() for name, tensor in state["state"].items()},
              os.path.join(args.output_dir, f"seed{args.seed}.safetensors"))
    summary = dict(seed=args.seed, step=state["step"], val_nll=state["val_nll"], val_error=state["val_error"],
                   stop_step=state["stop_step"], fit_seconds=time.time() - start)
    with open(os.path.join(args.output_dir, f"seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=1)
