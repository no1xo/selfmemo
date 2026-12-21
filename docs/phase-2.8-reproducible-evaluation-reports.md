# Phase 2.8 — Reproducible factuality evaluation reports

## Report provenance

Each paired evaluation case now records the baseline and augmented response's
provider ID, model ID, and usage counters. An abstained augmented case records
no provider/model/usage because the provider was not invoked.

The report also serializes the generation settings that affect reproducibility:
temperature, top-p, maximum tokens, stop sequences, and seed. Dataset URI,
license, revision, and SHA-256 remain part of the report. The opaque provider
configuration in `GenerationConfig.extra` is intentionally not serialized:
it may contain secrets or non-JSON values and must be managed by the caller.

## Paired comparisons

`FactualityEvaluationReport.metric_deltas()` returns augmented-minus-baseline
deltas for:

- expected-claim recall;
- factual precision;
- hallucination rate;
- unverifiable rate;
- abstention rate.

The JSON field name explicitly says "augmented minus baseline". Negative
hallucination/unverifiable deltas are improvements; positive recall/precision
deltas are improvements. Abstention is reported separately and is not
automatically treated as good or bad. The report does not declare a run
successful based on an arbitrary aggregate score.

## Interpretation constraints

- Metrics are only as reliable as the independent assessor's claim extraction
  and evidence judgments.
- Exact-phrase assessment remains suitable only for controlled fixtures.
- A benchmark result must be interpreted with its dataset revision/checksum,
  model provenance, generation settings, and abstention rate.
- Token usage is retained as provider-reported metadata, not treated as
  comparable across different providers or tokenizers.
- No external benchmark is downloaded or executed by routine CI.
