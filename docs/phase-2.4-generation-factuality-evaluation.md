# Phase 2.4 — Learning-augmented generation and factuality evaluation

## Generation bridge

`LearningAugmentedGenerator` accepts any implementation of the existing
`GenerationProvider` protocol. It does not bind the project to a specific
model, API, or inference runtime.

- If the context packet requires abstention, the provider is not called.
- Otherwise, the provider receives a JSON context envelope containing records,
  evidence provenance, excluded-claim reasons, and abstention metadata.
- A provider-neutral system policy distinguishes unverified learned guidance
  from verified factual claims and requires abstention when evidence is
  insufficient.
- The adapter returns the original `GenerationResponse` together with the
  context packet and abstention state.

## Factuality evaluation

`FactualityEvaluator` runs paired baseline and learning-augmented generation
for each labeled case, then passes both responses to an independent
`FactualityAssessor`. The assessor must classify every factual assertion as
supported, unsupported, or unverifiable. The evaluator reports:

- expected-claim recall;
- factual precision;
- assessed hallucination rate (unsupported assertions / all assessed assertions);
- unverifiable assertion rate;
- augmented abstention rate.

The evaluator does not use an LLM as judge. Assessments must be independent of
the generator being measured. For repeatable paired experiments, use a fixed
generation configuration/seed and a stable evaluation corpus.

## Assessor limitations

`LiteralPhraseAssessor` exists only for controlled, exact-phrase fixtures. It
cannot discover paraphrases or arbitrary unlisted hallucinations and must not
be used to claim real-world hallucination reduction. For meaningful corpus
results, implement `FactualityAssessor` with exhaustive claim extraction and
independent evidence adjudication (for example, human-reviewed labels).

Metrics are only as complete and reliable as the assessor. A lower measured
hallucination rate is not sufficient if the model simply omits expected facts;
expected-claim recall and abstention rate must be considered alongside it.

## Acceptance boundary

This phase establishes a provider-independent execution path and a paired
measurement harness. Passing synthetic fixtures proves the bridge and metric
plumbing, not a real model quality improvement. A reduction in hallucination
rate may be claimed only after evaluation on a representative, independently
labeled corpus with baseline and augmented outputs.
