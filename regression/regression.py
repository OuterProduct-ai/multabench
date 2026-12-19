import hashlib
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from kronecker import DecisionModel, Prompt, Recipe
from ordinal import (
    cumbce_interval_weights,
    cumulative_ordinal_bce_loss_sum,
    fit_knots,
    two_hot_encode,
)
from safetensors.torch import save_file

PINBALL = {"pinball", "log_pinball"}


def resume_status(step, log, future):
    if (exc := future.exception()) is not None:
        log(f"Resume upload failed at step {step} ({type(exc).__name__}), continuing training")
    else:
        log(f"Saved resume step {step}")


def pinball_loss_sum(predictions, targets, levels):
    error = targets - predictions
    return torch.maximum(levels * error, (levels - 1) * error).mean(dim=1).sum()


@dataclass(frozen=True)
class RegressionRecipe(Recipe):
    head_rate: float = 3e-4
    loss: str = "cumbce"
    quantiles: int = 128
    residual: bool = False
    dense_grid: bool = False
    grid: str = "hybrid"
    interval_power: float = 1.0
    extrapolate: bool = False
    relative_residual: bool = False


def dense_knots(values, grid):
    hybrid = fit_knots(values, 256)
    lo, hi = hybrid[0], hybrid[-1]
    dense = np.unique(np.concatenate((hybrid, np.linspace(lo, hi, 129, dtype=np.float32))))
    if grid == "hybrid":
        return dense
    if grid == "uniform":
        knots = np.linspace(lo, hi, len(dense))
    else:
        raise ValueError(grid)
    return np.unique(np.concatenate((knots, [lo, hi])).astype(np.float32)).astype(np.float64)


def residual_scale(data, part, recipe):
    if not recipe.relative_residual:
        return 1.0
    floor = max(float(np.median(np.abs(data["train_y"]))), 1e-8)
    return np.abs(data[part + "_offset"]) + floor


def prompts(data, part):
    return [Prompt(ids=ids) for ids in np.split(data[part], data[part + "_lengths"].cumsum()[:-1])]


class Regression(DecisionModel):
    def features(self, prompts):
        ids = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(p.ids) for p in prompts], batch_first=True, padding_value=self.pad_token
        ).to(self.device, dtype=torch.long)
        lengths = torch.tensor([len(p.ids) for p in prompts], device=self.device)
        mask = torch.arange(ids.size(1), device=self.device)[None, :] < lengths[:, None]
        out = self.inner(input_ids=ids, attention_mask=mask.long(), use_cache=False)
        last = out.last_hidden_state[torch.arange(len(prompts), device=self.device), lengths - 1]
        return last.float()

    def scores(self, prompts):
        return self.head(self.features(prompts))

    @torch.no_grad()
    def predict(self, rows, data, part, quantiles=None):
        self.model.eval()
        result = np.empty(len(rows))
        for batch in self.batches(range(len(rows)), rows, self.recipe.eval_tokens):
            scores = self.scores([rows[i] for i in batch])
            if self.recipe.loss in PINBALL:
                prices = scores.double() * self.scale + self.center
                if self.recipe.loss == "log_pinball":
                    prices = prices.exp() - self.shift
                prices = prices.cpu().numpy()
                result[batch] = prices.mean(axis=1)
                if quantiles is not None:
                    quantiles[batch] = prices
            else:
                result[batch] = scores.softmax(-1).cpu().numpy().astype(np.float64) @ self.knots
        if self.recipe.residual:
            result *= residual_scale(data, part, self.recipe)
            result += data[part + "_offset"]
        if self.recipe.extrapolate and data["train_y"].min() >= 0:
            result = result.clip(min=0)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite regression prediction")
        return result

    def standardized_targets(self, values):
        if self.recipe.loss == "log_pinball":
            if values.min() < 0 or values.max() == 0:
                raise ValueError("Log-link heads need nonnegative targets with a positive value")
            if values.min() == 0:
                self.shift = float(values[values > 0].min())
            values = np.log(values + self.shift)
        self.center = float(values.mean())
        self.scale = max(float(values.std()), 1e-8)
        return (values - self.center) / self.scale

    def setup(self, seed, values):
        self.reset(seed)
        loss = self.recipe.loss
        self.shift = 0.0
        if loss in PINBALL:
            self.knots = np.empty(0)
            dist = self.standardized_targets(values).astype(np.float32)[:, None]
        else:
            self.knots = dense_knots(values, self.recipe.grid)
            dist = two_hot_encode(values, self.knots)
            intervals = self.knots
            if self.recipe.interval_power != 1:
                intervals = np.r_[0, np.cumsum(np.diff(self.knots) ** self.recipe.interval_power)]
            self.weights = torch.tensor(cumbce_interval_weights(dist, intervals), device=self.device)
        self.targets = torch.tensor(dist, device=self.device)
        width = self.model.get_output_embeddings().weight.shape[1]
        torch.manual_seed(seed)
        outputs = dist.shape[1]
        if loss in PINBALL:
            outputs = self.recipe.quantiles
            levels = (np.arange(outputs) + 0.5) / outputs
            self.levels = torch.tensor(levels, dtype=torch.float32, device=self.device)
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, outputs)).to(
            self.device
        )
        with torch.no_grad():
            if loss in PINBALL:
                self.head[-1].weight.zero_()
                self.head[-1].bias.zero_()
                self.head[-1].bias.copy_(torch.from_numpy(np.quantile(dist[:, 0], levels)))
            else:
                prior = np.log(dist.mean(0).astype(np.float64) + 1e-6)
                self.head[-1].bias.copy_(torch.tensor(prior - prior.mean()))
        adapters = dict(self.trainable())
        heads = dict(self.head.named_parameters(prefix="regression_head"))
        self.params = {**adapters, **heads}
        self.opt = torch.optim.AdamW(
            [
                {"params": list(adapters.values()), "lr": self.recipe.learning_rate},
                {"params": list(heads.values()), "lr": self.recipe.head_rate},
            ],
            weight_decay=self.recipe.weight_decay,
        )
        warmup = self.warmup(len(values))
        self.schedule = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda step: min(1.0, (step + 1) / warmup)
        )
        self.opt.zero_grad(set_to_none=True)
        self.log(f"Seed {seed} · {len(values)} fit rows · {len(self.knots)} knots · width {width}")

    def backward_rows(self, rows, train):
        total = torch.zeros((), device=self.device)
        for batch in self.batches(rows, train, self.recipe.train_tokens):
            features = self.features([train[i] for i in batch])
            logits = self.head(features)
            if self.recipe.loss in PINBALL:
                loss = pinball_loss_sum(logits, self.targets[batch], self.levels) / len(rows)
            else:
                loss = cumulative_ordinal_bce_loss_sum(logits, self.targets[batch], self.weights) / len(rows)
            loss.backward()
            total += loss.detach()
        return total

    def update_rows(self, rows, train):
        self.model.train()
        try:
            total = self.backward_rows(rows, train)
        except torch.cuda.OutOfMemoryError:
            if self.recipe.model != "Qwen/Qwen3.5-9B" or self.recipe.train_tokens <= 2048:
                raise
            total = None
        if total is None:
            self.opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            self.recipe = replace(self.recipe, train_tokens=2048)
            self.log("OOM in microbatch, retrying update at 2048 tokens")
            total = self.backward_rows(rows, train)
        torch.nn.utils.clip_grad_norm_(list(self.params.values()), 1.0, error_if_nonfinite=True)
        self.opt.step()
        self.schedule.step()
        self.opt.zero_grad(set_to_none=True)
        return total.item()

    @torch.no_grad()
    def restore(self, state):
        for name, param in self.params.items():
            param.copy_(state[name])

    def snapshot(self):
        return {name: param.detach().to("cpu", copy=True) for name, param in self.params.items()}

    def train_seed(self, volume, key, seed, data, digest, resume_from=None):
        with TemporaryDirectory() as temp, ThreadPoolExecutor(max_workers=1) as uploads:
            return self._train_seed(volume, key, seed, data, digest, resume_from, uploads, Path(temp))

    def _train_seed(self, volume, key, seed, data, digest, resume_from, uploads, temp):
        def save_validation(best):
            buf = io.BytesIO()
            np.savez(buf, val=best["val"].numpy(), step=best["step"], sha256=digest)
            volume.put(key + "/best_val.npz", buf.getvalue())

        pending = None
        recipe = self.recipe
        train = prompts(data, "train")
        val = prompts(data, "val")
        values = data["train_y"]
        if recipe.residual:
            values = (values - data["train_offset"]) / residual_scale(data, "train", recipe)
        self.setup(seed, values)
        val_quantiles = np.empty((len(val), recipe.quantiles)) if recipe.loss in PINBALL else None
        n = len(train)
        per = math.ceil(n / recipe.batch_size)
        every = max(recipe.eval_updates, math.ceil(per / recipe.evals_per_epoch))
        least = max(recipe.min_updates, math.ceil(recipe.min_epochs * per))
        history = []
        best = None
        start_step = 0
        elapsed = 0.0
        sources = [key]
        if resume_from:
            sources.append(f"{resume_from}/{Path(key).parent.name}/{seed}")
        for source in sources:
            try:
                blob = volume.get(source + "/resume.pt")
            except FileNotFoundError:
                continue
            state = torch.load(io.BytesIO(bytes(blob.bytes())), map_location="cpu", weights_only=True)
            assert state["sha256"] == digest and state["seed"] == seed
            self.restore(state["current"])
            self.opt.load_state_dict(state["optimizer"])
            self.schedule.load_state_dict(state["scheduler"])
            history, best, elapsed = state["history"], state["best"], state["elapsed"]
            save_validation(best)
            start_step = history[-1]["step"]
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["gpu"])
            del state, blob
            self.log(f"Resuming step {start_step} from {source}")
            break
        start = saved = time.monotonic()
        training_seconds = 0.0
        tokens = 0
        losses = []
        for step in range(start_step + 1, recipe.max_updates + 1):
            epoch, index = divmod(step - 1, per)
            if step == start_step + 1 or index == 0:
                order = np.random.default_rng((seed, epoch)).permutation(n)
            rows = order[index * recipe.batch_size : (index + 1) * recipe.batch_size]
            tick = time.monotonic()
            losses.append(self.update_rows(rows, train))
            training_seconds += time.monotonic() - tick
            tokens += int(data["train_lengths"][rows].sum())
            if step == start_step + 1 or step % 20 == 0:
                self.log(
                    f"step {step} train {np.mean(losses):.5f} {tokens / training_seconds:.0f} tok/s peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
                )
            if step % every and step < recipe.max_updates:
                continue
            tick = time.monotonic()
            preds = self.predict(val, data, "val", val_quantiles)
            rmse = float(np.mean((preds - data["val_y"]) ** 2) ** 0.5)
            ema = (
                rmse if not history else recipe.ema_alpha * rmse + (1 - recipe.ema_alpha) * history[-1]["ema"]
            )
            record = {
                "step": step,
                "epoch": step / per,
                f"train_{recipe.loss}": float(np.mean(losses)),
                "rmse": rmse,
                "ema": ema,
                "val_s": time.monotonic() - tick,
            }
            losses.clear()
            history.append(record)
            if best is None or rmse < best["rmse"]:
                best = {
                    "step": step,
                    "rmse": rmse,
                    "state": self.snapshot(),
                    "val": torch.from_numpy(preds.copy()),
                }
                if val_quantiles is not None:
                    best["quantiles"] = torch.from_numpy(val_quantiles.copy())
                save_validation(best)
            duration = elapsed + time.monotonic() - start
            self.log(f"validation {json.dumps(record)} best {best['step']} elapsed {duration:.1f}s")
            if (
                (
                    step >= least
                    and len(history) >= recipe.min_evals
                    and ema > (1 + recipe.stop_rise) * min(r["ema"] for r in history)
                )
                or duration > recipe.max_minutes * 60
                or step == recipe.max_updates
            ):
                break
            if time.monotonic() - saved > 1200 and (pending is None or pending.done()):
                path = temp / "resume.pt"
                torch.save(
                    {
                        "current": self.snapshot(),
                        "best": best,
                        "history": history,
                        "seed": seed,
                        "sha256": digest,
                        "optimizer": self.opt.state_dict(),
                        "scheduler": self.schedule.state_dict(),
                        "elapsed": duration,
                        "cpu": torch.get_rng_state(),
                        "gpu": torch.cuda.get_rng_state(),
                    },
                    path,
                )
                pending = uploads.submit(volume.put, key + "/resume.pt", path)
                pending.add_done_callback(partial(resume_status, step, self.log))
                saved = time.monotonic()
        self.restore(best["state"])
        return best, history, duration


def recipe_for(task):
    return RegressionRecipe(
        seeds=(task["seed"],),
        learning_rate=task["adapter_rate"],
        train_tokens=task["train_tokens"],
        max_updates=task["max_epochs"] * math.ceil(task["train"]["rows"] / Recipe.batch_size),
        **task["text_limits"],
        **{
            name: task[name]
            for name in (
                "loss",
                "residual",
                "relative_residual",
                "quantiles",
                "dense_grid",
                "grid",
                "interval_power",
                "extrapolate",
            )
            if name in task
        },
    )


def run(volume, key, seed, task, input_key):
    assert seed == task["seed"]
    try:
        previous = json.loads(bytes(volume.get(key + "/result.json").bytes()))
    except FileNotFoundError:
        pass
    else:
        assert previous["sha256"] == task["sha256"] and previous["seed"] == seed
        return
    start = time.monotonic()
    raw = bytes(volume.get(input_key).bytes())
    assert hashlib.sha256(raw).hexdigest() == task["sha256"]
    with np.load(io.BytesIO(raw)) as f:
        data = dict(f)
    assert "test_y" not in data
    print(
        task["dataset"],
        seed,
        torch.cuda.get_device_name(),
        f"input {time.monotonic() - start:.1f}s",
        flush=True,
    )
    recipe = recipe_for(task)
    print(
        f"{recipe.model} {recipe.revision} "
        f"loss {recipe.loss} residual {recipe.residual} dense grid {recipe.dense_grid} "
        f"quantiles {recipe.quantiles if recipe.loss in PINBALL else 0} "
        f"microbatch tokens {recipe.train_tokens} batch size {recipe.batch_size} "
        f"LoRA lr {recipe.learning_rate:g} head lr {recipe.head_rate:g} "
        f"cell chars {recipe.cell_chars} example cell chars {recipe.example_cell_chars} "
        f"example tokens {recipe.example_tokens} "
        f"gradient checkpointing {recipe.gradient_checkpointing}",
        flush=True,
    )
    model = Regression(recipe, "cuda")
    setup = time.monotonic() - start
    fit_data = {k: v for k, v in data.items() if k.startswith(("train", "val"))}
    best, history, duration = model.train_seed(
        volume, key, seed, fit_data, task["sha256"], task.get("resume_from")
    )
    tick = time.monotonic()
    predictions = {}
    test_rows = prompts(data, "test")
    if recipe.loss in PINBALL:
        predictions["levels"] = model.levels.cpu().numpy()
        predictions["val_quantiles"] = best["quantiles"].numpy().astype(np.float32)
        predictions["test_quantiles"] = np.empty((len(test_rows), recipe.quantiles), dtype=np.float32)
    predictions["test"] = model.predict(test_rows, data, "test", predictions.get("test_quantiles"))
    infer = time.monotonic() - tick
    buf = io.BytesIO()
    np.savez(buf, val=best["val"].numpy(), knots=model.knots, **predictions)
    volume.put(key + "/predictions.npz", buf.getvalue())
    state = {**best["state"], "knots": torch.from_numpy(model.knots)}
    if not model.knots.size:
        state["normalization"] = torch.tensor([model.center, model.scale], dtype=torch.float64)
        if model.shift:
            state["shift"] = torch.tensor([model.shift], dtype=torch.float64)
    with TemporaryDirectory() as temp:
        weights = Path(temp) / "adapter.safetensors"
        save_file(state, str(weights))
        volume.put(key + "/adapter.safetensors", weights)
    result = {
        "dataset": task["dataset"],
        "seed": seed,
        "sha256": task["sha256"],
        "step": best["step"],
        "val_rmse": best["rmse"],
        "history": history,
        "recipe": asdict(model.recipe),
        "head_rate": recipe.head_rate,
        "setup_s": setup,
        "train_s": duration,
        "infer_s": infer,
        "gpu": torch.cuda.get_device_name(),
    }
    volume.put(key + "/result.json", json.dumps(result, allow_nan=False).encode())
    print("Saved", key, best["step"], best["rmse"], flush=True)
