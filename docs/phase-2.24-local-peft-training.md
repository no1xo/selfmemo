# Phase 2.24 — Local PEFT LoRA/QLoRA adapter training

## Scope

This phase adds an explicit optional training path from the reviewed SFT examples
produced by `ReviewedTrainingDatasetBuilder`. The core package remains free of
PyTorch, Transformers, PEFT, and bitsandbytes imports and dependencies.

The trainer:
- accepts only a `ReviewedTrainingDataset` whose canonical dataset digest verifies;
- trains only the dataset's reviewed SFT examples (preference pairs are not
  silently reinterpreted as SFT targets);
- loads model and tokenizer from an existing local directory with
  `local_files_only=True`, `trust_remote_code=False`, and safetensors-only
  model weights;
- masks prompt tokens from the causal language-model loss and computes loss on
  the reviewed target tokens, including EOS;
- freezes base model weights and fails closed unless every trainable parameter
  is a LoRA parameter;
- supports optional 4-bit NF4 QLoRA only on a CUDA runtime with bitsandbytes;
- refuses to overwrite an existing output directory and saves the adapter
  separately from the base model.

## Installation

The optional stack is intentionally limited to Python 3.11+ because current
PEFT releases require Python 3.11+. The base selfmemo package continues to
support Python 3.10+.

```bash
python -m pip install -e ".[training-peft]"
```

For 4-bit QLoRA:

```bash
python -m pip install -e ".[training-qlora]"
```

Training is explicit; importing selfmemo does not import or initialize the ML
stack. No model, tokenizer, dataset, or runtime binary is downloaded. Provide
a fully materialized local Transformers model directory.

## API

```python
from selfmemo import LoRATrainingConfig, train_lora_adapter

result = train_lora_adapter(
    reviewed_dataset,
    LoRATrainingConfig(
        model_path="/local/models/base",
        output_dir="/local/adapters/reviewed-v1",
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        use_4bit=False,
    ),
)
```

The exact target module names are model-architecture-specific and must be
selected by the caller after inspecting the local model. The trainer does not
guess module names or enable remote model code.

## Limitations and non-claims

- This is an SFT LoRA/QLoRA execution adapter, not DPO/preference optimization.
- It does not authenticate reviewer identities; the existing reviewer allowlist
  remains metadata validation, not identity authentication.
- It does not prove that reviewed targets are true or that factuality improved.
- It does not merge adapters into base weights or automatically promote them.
- It does not produce the full reproducibility/security artifact manifest; that
  is a separate follow-up phase.
- Real model training and GPU/QLoRA validation are deferred to controlled final
  validation. CI uses dependency-free tests only.
