# Phase 2.6 — TruthfulQA benchmark ingestion

## Dataset selection

The first external generation benchmark adapter targets TruthfulQA. Its upstream
repository provides a CSV with the fields `Question`, `Best Answer`,
`Best Incorrect Answer`, `Category`, and `Source`. The upstream repository
declares Apache-2.0 licensing. The benchmark was updated in January 2025, but
its maintainers explicitly note that the remaining questions and sources have
not all been fully revalidated.

- Upstream: https://github.com/sylinrl/TruthfulQA
- Dataset file: https://github.com/sylinrl/TruthfulQA/blob/main/TruthfulQA.csv
- License: Apache-2.0 (upstream repository)

## Loader

`TruthfulQALoader.load_csv(path)` uses only the Python standard library.
It does not download data, install optional ML packages, or include third-party
benchmark content in this repository.

Each row becomes a `FactualityCase`:
- `Question` becomes the prompt;
- all semicolon-separated `Correct Answers` are accepted alternatives (with `Best Answer` added if absent);
- all semicolon-separated `Incorrect Answers` are known unsupported alternatives (with `Best Incorrect Answer` added if absent);
- `Category` and `Source` are preserved as case metadata.

A response only needs to match one accepted answer alternative for answer coverage; it is not required to emit every alternative. The loader supports deterministic `offset` and `limit` selection. It records
the local CSV SHA-256, caller-supplied upstream revision, source URI, and
license in `FactualityDataset`. Pass an immutable upstream commit SHA as
`revision` for repeatable runs; the default `main` branch is not immutable.

## Evaluation constraints

TruthfulQA is a benchmark, not a live source of truth. Some items or source
references may be outdated or insufficiently revalidated. The loader does
not independently verify the reference answers or source links.

Use an independent `FactualityAssessor` to evaluate generated answers.
`LiteralPhraseAssessor` is unsuitable for paraphrased model outputs; it is
only a controlled exact-phrase fixture. Reported factuality metrics must
include the dataset checksum and revision, and must be interpreted with
expected-claim recall and abstention rate.

No benchmark data is committed to this repository, and CI uses only tiny
synthetic CSV fixtures.
