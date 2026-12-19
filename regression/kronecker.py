import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
FALLBACK = "falling back to its reference PyTorch implementation"


@dataclass(frozen=True)
class Recipe:
    seeds: Sequence[int] = (42, 43, 44, 45, 46, 47, 48, 49)
    learning_rate: float = 8e-5
    batch_size: int = 32
    lora_rank: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.1
    weight_decay: float = 0.01
    warmup_epochs: float = 0.15
    eval_updates: int = 10
    evals_per_epoch: int = 8
    train_sample: int = 512
    train_every: int = 2
    ema_alpha: float = 0.3
    stop_rise: float = 0.1
    min_evals: int = 4
    min_updates: int = 300
    min_epochs: float = 2.0
    max_updates: int = 4000
    max_minutes: float = 900.0
    binary_metric: str = "nll"
    model: str = MODEL
    revision: str = REVISION
    gradient_checkpointing: bool = False
    neighbors: int = 8
    example_cell_chars: int = 256
    example_tokens: int = 2048
    cell_chars: int = 1000
    row_chars: int = 6000
    train_tokens: int = 2048
    eval_tokens: int = 32768
    adapters: str | None = None
    adapters_revision: str | None = None


def cell_text(value) -> str | None:
    if value is None or (not isinstance(value, (str, list, tuple, np.ndarray)) and pd.isna(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else number_text(float(value))
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d") if value == value.normalize() else value.strftime("%Y-%m-%d %H:%M")
    text = " ".join(str(value).split())
    return text or None


def number_text(value: float) -> str:
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if abs(value) >= 1000:
        return str(round(value))
    return np.format_float_positional(value, precision=4, unique=False, fractional=False, trim="-")


def cut(text: str, chars: int) -> str:
    return text if len(text) <= chars else text[: max(chars - 1, 0)].rstrip() + "…"


def row_evidence(row: dict, recipe: Recipe) -> str:
    cells = [
        (str(name), text, isinstance(value, str))
        for name, value in row.items()
        if (text := cell_text(value)) is not None
    ]
    cells = [(name, cut(text, recipe.cell_chars) if is_str else text, is_str) for name, text, is_str in cells]
    fixed = sum(len(name) + 3 + (0 if is_str else len(text)) for name, text, is_str in cells)
    lengths = sorted(len(text) for _, text, is_str in cells if is_str)
    room = max(recipe.row_chars - fixed, 0)
    if sum(lengths) > room:
        for i, length in enumerate(lengths):
            cap = room // (len(lengths) - i)
            if length > cap:
                break
            room -= length
        cells = [(name, cut(text, max(cap, 1)) if is_str else text, is_str) for name, text, is_str in cells]
    return "\n".join(f"{name}: {text}" for name, text, _ in cells)


class NoFallback(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if FALLBACK in record.getMessage():
            raise RuntimeError(f"Kronecker-9B runs only on its fast kernels: {record.getMessage()}")
        return True


def fla_causal_conv1d(hidden_states, weight, bias=None, activation=None, **kwargs):
    from fla.modules.causal_conv1d import causal_conv1d

    out, _ = causal_conv1d(
        hidden_states.transpose(1, 2),
        weight=weight,
        bias=bias,
        activation=activation,
        cu_seqlens=kwargs.get("cu_seqlens"),
    )
    return out.transpose(1, 2)


def use_fast_kernels():
    from transformers.models.qwen3_5 import modeling_qwen3_5

    modeling_qwen3_5.causal_conv1d_fn = fla_causal_conv1d
    hub_kernels = logging.getLogger("transformers.integrations.hub_kernels")
    hub_kernels.setLevel(logging.WARNING)
    if not any(isinstance(f, NoFallback) for f in hub_kernels.filters):
        hub_kernels.addFilter(NoFallback())


@dataclass
class Prompt:
    ids: list[int]


class DecisionModel:
    def __init__(self, recipe: Recipe, device, verbose: bool = True):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.recipe = recipe
        self.device = device
        self.verbose = verbose
        if torch.device(device).type == "cuda":
            use_fast_kernels()
        self.processor = AutoProcessor.from_pretrained(recipe.model, revision=recipe.revision)
        self.tokenizer = self.processor.tokenizer
        base = AutoModelForImageTextToText.from_pretrained(
            recipe.model,
            revision=recipe.revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        if recipe.gradient_checkpointing:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        linear = sorted(
            {
                name.rsplit(".", 1)[-1]
                for name, module in base.model.language_model.named_modules()
                if isinstance(module, torch.nn.Linear)
            }
        )
        target = rf".*language_model\.layers\.\d+\..*\.({'|'.join(linear)})"
        config = LoraConfig(
            r=recipe.lora_rank,
            lora_alpha=recipe.lora_alpha,
            lora_dropout=recipe.lora_dropout,
            target_modules=target,
        )
        self.model = get_peft_model(base, config).to(device)
        self.inner = self.model.base_model.model.model
        self.pad_token = self.tokenizer.pad_token_id
        if torch.device(device).type == "cuda":
            self.log(f"Kernels compiled in {self.warm_up():.0f}s (one short prompt, forward and backward)")

    def warm_up(self) -> float:
        import torch

        start = time.time()
        ids = torch.tensor([self.tokenizer("warm up")["input_ids"]], device=self.device)
        self.model.train()
        self.inner(input_ids=ids).last_hidden_state.float().sum().backward()
        self.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.time() - start

    def log(self, message: str):
        if self.verbose:
            print(message, flush=True)

    def batches(self, order: Sequence[int], prompts: list[Prompt], tokens: int):
        order = sorted(order, key=lambda i: -len(prompts[i].ids))
        while order:
            fit = min(len(order), max(1, tokens // len(prompts[order[0]].ids)))
            size = 1 << (fit.bit_length() - 1)
            yield order[:size]
            order = order[size:]

    def reset(self, seed: int):
        import torch
        from peft.tuners.lora import LoraLayer

        torch.manual_seed(seed)
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.reset_lora_parameters("default", init_lora_weights=True)

    def trainable(self):
        return [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]

    def warmup(self, n: int) -> int:
        return max(1, math.ceil(self.recipe.warmup_epochs * math.ceil(n / self.recipe.batch_size)))
