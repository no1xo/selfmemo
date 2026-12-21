# Selfmemo quickstart

This is the shortest supported path through the current core: record an explicit correction, persist it locally, reopen the store, and retrieve the guidance. It runs offline and uses only the Python standard library plus Selfmemo.

## Install and run

From the repository root:

```bash
python -m pip install .
python examples/quickstart.py --database ./selfmemo-learning.db
```

The example writes an experience and explicit correction to SQLite, closes the connection, reopens the database, and retrieves the resulting rule. Run it again to record another experience. The example's correction is workflow guidance, not verified world knowledge.

## Use the learning API

```python
from selfmemo import LearningEngine, SQLiteLearningStore

with SQLiteLearningStore("./learning.db") as store:
    learning = LearningEngine(store)
    experience = learning.observe(
        task="write reliable Python tests",
        input_text="Add tests for the parser.",
        output_text="The initial test covers only valid input.",
        provider="local",
        model="any-model",
    )
    learning.feedback(
        experience.id,
        score=-1.0,
        correction="Cover malformed input and boundary cases.",
    )

with SQLiteLearningStore("./learning.db") as store:
    guidance = LearningEngine(store).recall("write reliable Python tests")
```

Provider/model names are retained as provenance; they do not participate in rule retrieval. A correction is surfaced as unverified guidance. A score without an explicit correction does not create a rule.

## Connect a generation provider

The generation bridge is provider-neutral. For a local llama.cpp OpenAI-compatible server:

```python
from selfmemo import LlamaCppGenerationProvider, LearningAugmentedGenerator

provider = LlamaCppGenerationProvider(
    "http://127.0.0.1:8080",
    model="your-local-model",
)
result = LearningAugmentedGenerator().generate(
    provider,
    prompt="Your task prompt",
    packet=learning_context_packet,
)
if result.abstained:
    print("Abstained:", result.abstention_reasons)
else:
    print(result.response.text)
```

`learning_context_packet` is created by `LearningContextAssembler`. The assembler includes corrections only as unverified guidance. Factual claims enter the generation context only when they are explicitly verified, contradiction-free, and admitted by an `AbstentionPolicy` backed by independently assessed confidence observations. If no claim qualifies, the default behavior is abstention and the provider is not called.

For caller-declared non-factual tasks (for example, applying a writing preference or test-generation workflow rule), the assembler supports an explicit `allow_guidance_only=True` opt-in. This allows unverified guidance to reach the provider while retaining its `unverified` provenance and the system policy that it is not factual evidence. Do not use this opt-in for factual question answering; it is not an intent classifier or a substitute for evidence and calibration.

Do not seed confidence calibration with guessed, synthetic, or model-generated labels. Start with actual independent assessments, use defensible scopes, and preserve their provenance. See the API contracts and tests for `LearningContextAssembler`, `AbstentionPolicy`, and `LearningAugmentedGenerator`.

## What this quickstart does not claim

- It does not train or update base-model weights.
- It does not turn user corrections into verified facts.
- It does not establish a measured reduction in hallucinations.
- It does not authenticate reviewers; reviewer identity must be established by the caller's trusted process.

The project remains local-first and provider-independent. Optional embedding, vector database, SQL, and PEFT/QLoRA dependencies are not required for this path.
