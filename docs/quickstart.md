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

The following is a complete provider-backed example for a caller-declared non-factual task. First run the offline quickstart above so the learning database contains a correction. Then start a local llama.cpp OpenAI-compatible server (default URL `http://127.0.0.1:8080`) with a model loaded.

```python
from selfmemo import (
    LlamaCppGenerationProvider,
    LearningAugmentedGenerator,
    LearningContextAssembler,
    LearningEngine,
    SQLiteKnowledgeStore,
    SQLiteLearningStore,
    TokenBudget,
)

task = "write reliable Python tests"
prompt = "Suggest a concise checklist for testing a Python parser."

with (
    SQLiteLearningStore("./selfmemo-learning.db") as learning_store,
    SQLiteKnowledgeStore("./selfmemo-knowledge.db") as knowledge_store,
):
    learning = LearningEngine(learning_store)
    assembler = LearningContextAssembler(learning, knowledge_store)
    packet = assembler.assemble(
        task,
        TokenBudget(8192),
        allow_guidance_only=True,
    )

    provider = LlamaCppGenerationProvider(
        "http://127.0.0.1:8080",
        model="your-loaded-model",
    )
    result = LearningAugmentedGenerator().generate(
        provider,
        prompt,
        packet,
    )

    if result.abstained:
        print("Abstained:", result.abstention_reasons)
    else:
        print(result.response.text)
```

The example uses the same SQLite learning database created by `examples/quickstart.py`. It passes corrections only as unverified guidance. The `allow_guidance_only=True` opt-in is appropriate here because the prompt asks for a workflow checklist, not factual answers about an external system. Do not use it for factual question answering.

For factual tasks, omit that opt-in. Factual claims enter the generation context only when explicitly verified, contradiction-free, and admitted by an `AbstentionPolicy` backed by independently assessed confidence observations. If no claim qualifies, the default behavior is abstention and the provider is not called.

Do not seed confidence calibration with guessed, synthetic, or model-generated labels. Start with actual independent assessments, use defensible scopes, and preserve their provenance. See the API contracts and tests for `LearningContextAssembler`, `AbstentionPolicy`, and `LearningAugmentedGenerator`.

## What this quickstart does not claim

- It does not train or update base-model weights.
- It does not turn user corrections into verified facts.
- It does not establish a measured reduction in hallucinations.
- It does not authenticate reviewers; reviewer identity must be established by the caller's trusted process.

The project remains local-first and provider-independent. Optional embedding, vector database, SQL, and PEFT/QLoRA dependencies are not required for this path.


## Install local semantic embeddings

The dependency-free core does not download model weights. To enable real local semantic retrieval, install the optional open-source FastEmbed extra:

```bash
python -m pip install ".[fastembed]"
```

Start the local console:

```bash
selfmemo-web --host 127.0.0.1 --port 8766 --data-dir ~/.local/share/selfmemo --test-root ./tests
```

Open `http://127.0.0.1:8766`, then use **Local Embedding Model → Install & activate model**. This explicit action downloads the selected multilingual model into `~/.cache/fastembed` and activates it for semantic RAG. The recommended MiniLM L12 model produces 384-dimensional vectors; the larger MPNet Base option produces 768-dimensional vectors. No model is downloaded merely by installing or importing Selfmemo. The initial download requires network access; subsequent model loading is local. After restarting the console, use **Load cached model** to reactivate it without another download.

After activation, ingest documents through `rag.add_document` and use `rag.search_semantic` or `rag.search_hybrid`. Documents previously ingested without an embedding provider have lexical indexes only; re-ingest them or use the documented embedding-space migration workflow before expecting semantic results.

The E2E Playground includes deterministic learning, memory, lexical RAG, and evidence-abstention scenarios, plus a separate real-model semantic retrieval scenario. Each card includes its test prompt/content and runs only when its button is pressed. The real-model scenario requires the FastEmbed model to be installed first. It is a retrieval integration test, not a factuality benchmark.

The local LLM remains a separately managed llama.cpp/OpenAI-compatible server. Selfmemo does not bundle multi-gigabyte LLM weights or start an inference server automatically.


## Local RAG document workspace

Install Python dependencies and system OCR tools:

```bash
python -m pip install -e ".[local-rag]"  # pypdf, pypdfium2, FastEmbed, office/image parsers, Tesseract Python binding
sudo bash scripts/install-local-rag-deps.sh
```

Start `selfmemo-web` and open **RAG Knowledge Workspace**. Paste text or upload PDF/DOCX/PPTX/XLSX/CSV/TXT/Markdown/HTML and common images. Scanned PDFs and images use local Tesseract OCR (Turkish + English by default). Click **Install sample vector database** to activate the multilingual text embedding model if needed and seed a persistent five-document SQLite vector corpus. See [Local RAG document workspace](local-rag-workspace.md) for limits, model modality analysis, and evidence boundaries.
