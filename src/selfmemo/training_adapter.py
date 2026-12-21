"""Explicit, local-only LoRA/QLoRA training from reviewed selfmemo data.

The optional training stack is imported only when training is requested. This
module never downloads model files, executes remote model code, or trains the
base model weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import math
from numbers import Real
from typing import Any

from .training_data import ReviewedTrainingDataset


@dataclass(frozen=True, slots=True)
class LoRATrainingConfig:
    """Explicit resource and adapter settings for one local training run."""

    model_path: str
    output_dir: str
    target_modules: tuple[str, ...]
    max_seq_length: int = 2048
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    batch_size: int = 1
    gradient_accumulation_steps: int = 4
    epochs: float = 1.0
    learning_rate: float = 1e-4
    seed: int = 42
    use_4bit: bool = False

    def __post_init__(self) -> None:
        for name in ("model_path", "output_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty local path")
        if not isinstance(self.target_modules, tuple) or not self.target_modules:
            raise ValueError("target_modules must be a non-empty tuple")
        if any(not isinstance(item, str) or not item.strip() for item in self.target_modules):
            raise ValueError("target_modules must contain non-empty strings")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must not contain duplicates")
        for name in ("max_seq_length", "rank", "alpha", "batch_size", "gradient_accumulation_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.max_seq_length < 2:
            raise ValueError("max_seq_length must be at least 2")
        if self.rank < 1 or self.alpha < 1:
            raise ValueError("rank and alpha must be positive")
        for name in ("dropout", "epochs", "learning_rate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch and gradient accumulation sizes must be positive")
        if self.epochs <= 0 or self.learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if not isinstance(self.use_4bit, bool):
            raise ValueError("use_4bit must be a boolean")


@dataclass(frozen=True, slots=True)
class AdapterTrainingResult:
    output_dir: str
    dataset_sha256: str
    example_count: int
    trainable_parameter_count: int
    total_parameter_count: int
    metrics: tuple[tuple[str, float | int | str], ...]


class _CausalSFTDataset:
    """Small in-memory dataset; no datasets package or remote loader required."""

    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self._examples = examples

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self._examples[index]


def _prepare_examples(
    dataset: ReviewedTrainingDataset,
    tokenizer: Any,
    *,
    max_seq_length: int,
) -> _CausalSFTDataset:
    if tokenizer.eos_token_id is None:
        raise ValueError("the local tokenizer must define eos_token_id")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is None:
            raise ValueError("the local tokenizer must define pad_token_id or eos_token")
        tokenizer.pad_token = tokenizer.eos_token

    rows: list[dict[str, list[int]]] = []
    for example in dataset.examples:
        prompt_ids = list(tokenizer(
            example.prompt, add_special_tokens=True, truncation=False
        )["input_ids"])
        target_ids = list(tokenizer(
            example.target, add_special_tokens=False, truncation=False
        )["input_ids"])
        if not target_ids:
            raise ValueError(f"training target for {example.example_id!r} tokenized to empty")
        if target_ids[-1] != tokenizer.eos_token_id:
            target_ids.append(tokenizer.eos_token_id)
        if len(target_ids) >= max_seq_length:
            raise ValueError(
                f"training target {example.example_id!r} exceeds max_seq_length"
            )
        prompt_budget = max_seq_length - len(target_ids)
        if prompt_budget < 1:
            raise ValueError("max_seq_length leaves no room for the prompt")
        prompt_ids = prompt_ids[-prompt_budget:]
        if not prompt_ids:
            raise ValueError(f"prompt for {example.example_id!r} tokenized to empty")
        input_ids = prompt_ids + target_ids
        rows.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": ([-100] * len(prompt_ids)) + target_ids,
        })
    return _CausalSFTDataset(rows)


def train_lora_adapter(
    dataset: ReviewedTrainingDataset,
    config: LoRATrainingConfig,
) -> AdapterTrainingResult:
    """Train and save a local LoRA/QLoRA adapter from reviewed SFT examples.

    This function is deliberately opt-in and performs no network access:
    model/tokenizer loading is local-only and remote model code is disabled.
    Preference pairs are not silently converted into SFT examples.
    """
    if not isinstance(dataset, ReviewedTrainingDataset):
        raise TypeError("dataset must be a ReviewedTrainingDataset")
    if not isinstance(config, LoRATrainingConfig):
        raise TypeError("config must be a LoRATrainingConfig")
    if not dataset.verify():
        raise ValueError("reviewed training dataset integrity verification failed")
    if not dataset.examples:
        raise ValueError("reviewed training dataset contains no SFT examples")
    if sys.version_info < (3, 11):
        raise RuntimeError("the optional PEFT training extra requires Python 3.11 or newer")

    model_path = Path(config.model_path).expanduser().resolve()
    output_dir = Path(config.output_dir).expanduser().resolve()
    if not model_path.is_dir():
        raise ValueError("model_path must be an existing local model directory")
    if output_dir.exists():
        raise FileExistsError("output_dir already exists; refusing to overwrite training artifacts")
    if model_path == output_dir or model_path in output_dir.parents or output_dir in model_path.parents:
        raise ValueError("model_path and output_dir must not overlap")

    try:
        import torch
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "install the optional training-peft extra to use LoRA training"
        ) from exc

    quantization_config = None
    model_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
    }
    if config.use_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError("QLoRA 4-bit training requires a CUDA-enabled runtime")
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "QLoRA requires the optional bitsandbytes dependency"
            ) from exc
        compute_dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs.update({
            "quantization_config": quantization_config,
            "device_map": "auto",
        })

    set_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        **model_kwargs,
    )
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)

    peft_config = PeftLoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(config.target_modules),
    )
    model = get_peft_model(model, peft_config)

    trainable_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise RuntimeError("PEFT produced no trainable adapter parameters")
    unexpected = [
        name for name, _ in trainable_parameters
        if "lora_" not in name.casefold()
    ]
    if unexpected:
        raise RuntimeError(
            "refusing to train non-adapter parameters: " + ", ".join(unexpected[:5])
        )
    trainable_count = sum(parameter.numel() for _, parameter in trainable_parameters)
    total_count = sum(parameter.numel() for _, parameter in model.named_parameters())

    train_dataset = _prepare_examples(
        dataset, tokenizer, max_seq_length=config.max_seq_length
    )

    def collate(features: list[dict[str, list[int]]]) -> dict[str, Any]:
        max_length = max(len(item["input_ids"]) for item in features)
        pad_id = tokenizer.pad_token_id
        input_ids = []
        attention_masks = []
        labels = []
        for item in features:
            padding = max_length - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * padding)
            attention_masks.append(item["attention_mask"] + [0] * padding)
            labels.append(item["labels"] + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        seed=config.seed,
        data_seed=config.seed,
        save_strategy="no",
        logging_strategy="steps",
        logging_steps=1,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate,
        processing_class=tokenizer,
    )
    train_output = trainer.train()
    model.save_pretrained(str(output_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(output_dir))

    metrics: list[tuple[str, float | int | str]] = []
    for key, value in sorted(train_output.metrics.items()):
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            metrics.append((str(key), value))
    return AdapterTrainingResult(
        output_dir=str(output_dir),
        dataset_sha256=dataset.dataset_sha256,
        example_count=len(dataset.examples),
        trainable_parameter_count=trainable_count,
        total_parameter_count=total_count,
        metrics=tuple(metrics),
    )
