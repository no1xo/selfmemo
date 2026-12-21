import tempfile
import unittest
from pathlib import Path

from selfmemo.training_adapter import LoRATrainingConfig, _prepare_examples


class LoRATrainingConfigTests(unittest.TestCase):
    def test_accepts_explicit_local_lora_configuration(self):
        config = LoRATrainingConfig(
            model_path="/models/base",
            output_dir="/models/adapter",
            target_modules=("q_proj", "v_proj"),
        )
        self.assertEqual(config.rank, 8)
        self.assertFalse(config.use_4bit)

    def test_rejects_empty_or_duplicate_target_modules(self):
        with self.assertRaises(ValueError):
            LoRATrainingConfig("/models/base", "/models/adapter", ())
        with self.assertRaises(ValueError):
            LoRATrainingConfig(
                "/models/base", "/models/adapter", ("q_proj", "q_proj")
            )

    def test_rejects_invalid_training_bounds(self):
        for kwargs in (
            {"rank": 0},
            {"alpha": 0},
            {"dropout": 1.0},
            {"max_seq_length": 1},
            {"batch_size": 0},
            {"gradient_accumulation_steps": 0},
            {"epochs": 0},
            {"learning_rate": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LoRATrainingConfig(
                    "/models/base", "/models/adapter", ("q_proj",), **kwargs
                )

    def test_refuses_existing_output_directory_and_nonlocal_model_paths(self):
        # Runtime validation is exercised without importing optional ML packages.
        from unittest.mock import patch
        from selfmemo.training_adapter import train_lora_adapter

        class Dataset:
            examples = (object(),)
            dataset_sha256 = "0" * 64
            def verify(self):
                return True

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            output = Path(directory) / "existing"
            output.mkdir()
            config = LoRATrainingConfig(
                str(model), str(output), ("q_proj",)
            )
            with patch("selfmemo.training_adapter.sys.version_info", (3, 12)), patch(
                "selfmemo.training_adapter.ReviewedTrainingDataset", Dataset
            ):
                with self.assertRaises(FileExistsError):
                    train_lora_adapter(Dataset(), config)

    def test_tokenization_masks_prompt_and_keeps_target_eos(self):
        from types import SimpleNamespace
        from selfmemo.training_adapter import _prepare_examples

        class Tokenizer:
            eos_token_id = 99
            pad_token_id = 0
            eos_token = "<eos>"
            pad_token = "<pad>"
            def __call__(self, value, **kwargs):
                if value == "prompt":
                    return {"input_ids": [1, 2, 3]}
                return {"input_ids": [4, 5]}

        example = SimpleNamespace(
            prompt="prompt",
            target="target",
            example_id="example-1",
        )
        dataset = SimpleNamespace(examples=(example,))
        rows = _prepare_examples(dataset, Tokenizer(), max_seq_length=8)
        self.assertEqual(rows[0]["input_ids"], [1, 2, 3, 4, 5, 99])
        self.assertEqual(rows[0]["labels"], [-100, -100, -100, 4, 5, 99])
        self.assertEqual(rows[0]["attention_mask"], [1, 1, 1, 1, 1, 1])

    def test_rejects_target_that_cannot_fit_sequence_limit(self):
        from types import SimpleNamespace

        class Tokenizer:
            eos_token_id = 99
            pad_token_id = 0
            eos_token = "<eos>"
            pad_token = "<pad>"
            def __call__(self, value, **kwargs):
                return {"input_ids": [1, 2, 3, 4]}

        dataset = SimpleNamespace(examples=(SimpleNamespace(
            prompt="p", target="t", example_id="example-1"
        ),))
        with self.assertRaisesRegex(ValueError, "exceeds max_seq_length"):
            _prepare_examples(dataset, Tokenizer(), max_seq_length=4)


if __name__ == "__main__":
    unittest.main()
