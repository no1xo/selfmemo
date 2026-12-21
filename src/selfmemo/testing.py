"""Deterministic fake providers for dependency-free contract tests and examples."""
from __future__ import annotations

from typing import Sequence

from .media import ExtractedArtifact, ProcessingResult, Provenance
from .processing import DocumentProcessRequest, OCRRequest
from .runtime import (
    GenerationRequest, GenerationResponse, MultimodalRequest, MultimodalResponse,
)


class FakeGenerationProvider:
    def __init__(self, text: str = "fake response", *, model: str = "fake-model") -> None:
        self.text = text
        self.model = model

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        return GenerationResponse(
            text=self.text, provider="fake", model=self.model,
            finish_reason="stop", usage={"prompt_tokens": 0, "completion_tokens": 0},
        )


class FakeMultimodalProvider:
    def __init__(self, artifacts: tuple[ExtractedArtifact, ...] = (), *,
                 model: str = "fake-multimodal") -> None:
        self.artifacts = tuple(artifacts)
        self.model = model

    def analyze(self, request: MultimodalRequest) -> MultimodalResponse:
        if not isinstance(request, MultimodalRequest):
            raise TypeError("request must be a MultimodalRequest")
        allowed = {item.id for item in request.media}
        if any(item.media_id not in allowed for item in self.artifacts):
            raise ValueError("fake artifacts must reference media included in the request")
        return MultimodalResponse(self.artifacts, "fake", self.model)


class FakeOCRProvider:
    def __init__(self, text: str = "", *, provider_version: str = "1") -> None:
        self.text = text
        self.provider_version = provider_version

    def extract(self, request: OCRRequest) -> ProcessingResult:
        if not isinstance(request, OCRRequest):
            raise TypeError("request must be an OCRRequest")
        media = request.media
        artifact = ExtractedArtifact(
            id=f"{media.id}:ocr",
            media_id=media.id,
            modality="text",
            artifact_type="ocr_text",
            content=self.text,
            provenance=Provenance(
                provider="fake-ocr", operation="extract", provider_version=self.provider_version,
                source_media_id=media.id,
                parameters={"languages": list(request.languages), "pages": list(request.page_numbers)},
            ),
        )
        return ProcessingResult("succeeded", (artifact,))


class FakeDocumentProcessor:
    def __init__(self, text: str = "", *, provider_version: str = "1") -> None:
        self.text = text
        self.provider_version = provider_version

    def process(self, request: DocumentProcessRequest) -> ProcessingResult:
        if not isinstance(request, DocumentProcessRequest):
            raise TypeError("request must be a DocumentProcessRequest")
        media = request.media
        artifact = ExtractedArtifact(
            id=f"{media.id}:document-text",
            media_id=media.id,
            modality="document",
            artifact_type="document_text",
            content=self.text,
            provenance=Provenance(
                provider="fake-document", operation="process",
                provider_version=self.provider_version, source_media_id=media.id,
                parameters=dict(request.options),
            ),
        )
        return ProcessingResult("succeeded", (artifact,))


class ReplayGenerationProvider:
    """Replay captured factuality responses in strict prompt/call order.

    Build from a capture report, persist with to_json(), then reload with
    from_json() after independent reviews have been collected. The caller must
    call assert_consumed() after evaluation to detect missing replay calls.
    """

    SCHEMA_VERSION = 1

    def __init__(self, entries: Sequence[tuple[str, GenerationResponse]]) -> None:
        normalized = []
        for index, entry in enumerate(entries):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise TypeError(f"replay entry {index} must be (prompt, response)")
            prompt, response = entry
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"replay prompt {index} must be non-empty")
            if not isinstance(response, GenerationResponse):
                raise TypeError(f"replay response {index} must be a GenerationResponse")
            normalized.append((prompt, response))
        self._entries = tuple(normalized)
        self._index = 0

    @classmethod
    def from_report(
        cls, dataset: FactualityDataset, report: FactualityEvaluationReport
    ) -> ReplayGenerationProvider:
        """Create the exact interleaved baseline/augmented call sequence."""
        from .generation_learning import FactualityDataset, FactualityEvaluationReport

        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(report, FactualityEvaluationReport):
            raise TypeError("report must be a FactualityEvaluationReport")
        if report.dataset_name != dataset.name:
            raise ValueError("report dataset name does not match the supplied dataset")
        if [item.id for item in dataset.cases] != [item.case_id for item in report.cases]:
            raise ValueError("report case IDs/order do not match the supplied dataset")

        entries = []
        for case, result in zip(dataset.cases, report.cases):
            if not isinstance(result.baseline_response, str):
                raise ValueError(f"baseline response for {case.id!r} is missing")
            if (
                not isinstance(result.baseline_provider, str)
                or not result.baseline_provider.strip()
                or not isinstance(result.baseline_model, str)
                or not result.baseline_model.strip()
            ):
                raise ValueError(f"baseline provider/model for {case.id!r} is missing")
            if not isinstance(result.baseline_usage, dict):
                raise ValueError(f"baseline usage for {case.id!r} is invalid")
            entries.append((case.prompt, GenerationResponse(
                text=result.baseline_response,
                provider=result.baseline_provider,
                model=result.baseline_model,
                usage=result.baseline_usage,
            )))
            if result.abstained:
                if any(value is not None for value in (
                    result.augmented_response,
                    result.augmented_provider,
                    result.augmented_model,
                    result.augmented_usage,
                )):
                    raise ValueError(
                        f"abstained case {case.id!r} must not contain augmented response metadata"
                    )
                continue
            if not isinstance(result.augmented_response, str):
                raise ValueError(f"augmented response for {case.id!r} is missing")
            if (
                not isinstance(result.augmented_provider, str)
                or not result.augmented_provider.strip()
                or not isinstance(result.augmented_model, str)
                or not result.augmented_model.strip()
            ):
                raise ValueError(f"augmented provider/model for {case.id!r} is missing")
            if result.augmented_usage is not None and not isinstance(result.augmented_usage, dict):
                raise ValueError(f"augmented usage for {case.id!r} is invalid")
            entries.append((case.prompt, GenerationResponse(
                text=result.augmented_response,
                provider=result.augmented_provider,
                model=result.augmented_model,
                usage=result.augmented_usage or {},
            )))
        return cls(entries)

    @classmethod
    def from_json(cls, content: str) -> ReplayGenerationProvider:
        """Load a replay sequence from its versioned, self-contained JSON form."""
        import json

        if not isinstance(content, str):
            raise TypeError("replay content must be a string")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("replay content is not valid JSON") from exc
        if (
            not isinstance(payload, dict)
            or set(payload) != {"schema_version", "responses"}
            or type(payload.get("schema_version")) is not int
            or payload["schema_version"] != cls.SCHEMA_VERSION
            or not isinstance(payload.get("responses"), list)
        ):
            raise ValueError("unsupported replay response schema")
        entries = []
        for index, item in enumerate(payload["responses"]):
            if not isinstance(item, dict) or set(item) != {"prompt", "response"}:
                raise ValueError(f"replay response {index} has an invalid envelope")
            response = item["response"]
            if not isinstance(response, dict) or set(response) != {
                "text", "provider", "model", "usage"
            }:
                raise ValueError(f"replay response {index} has an invalid response")
            if (
                not isinstance(item["prompt"], str)
                or not item["prompt"].strip()
                or not isinstance(response["text"], str)
                or not isinstance(response["provider"], str)
                or not response["provider"].strip()
                or not isinstance(response["model"], str)
                or not response["model"].strip()
                or not isinstance(response["usage"], dict)
            ):
                raise ValueError(f"replay response {index} contains invalid field types")
            entries.append((item["prompt"], GenerationResponse(
                text=response["text"],
                provider=response["provider"],
                model=response["model"],
                usage=response["usage"],
            )))
        return cls(entries)

    def to_json(self, *, indent: int = 2) -> str:
        import json

        if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
            raise ValueError("indent must be a non-negative integer")
        return json.dumps({
            "schema_version": self.SCHEMA_VERSION,
            "responses": [
                {
                    "prompt": prompt,
                    "response": {
                        "text": response.text,
                        "provider": response.provider,
                        "model": response.model,
                        "usage": dict(response.usage),
                    },
                }
                for prompt, response in self._entries
            ],
        }, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)

    @property
    def remaining(self) -> int:
        return len(self._entries) - self._index

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        if self._index >= len(self._entries):
            raise RuntimeError("replay response sequence is exhausted")
        expected_prompt, response = self._entries[self._index]
        if request.prompt != expected_prompt:
            raise ValueError(
                f"replay prompt mismatch at call {self._index}: "
                "request does not match the captured sequence"
            )
        self._index += 1
        return response

    def assert_consumed(self) -> None:
        if self.remaining:
            raise RuntimeError(
                f"replay left {self.remaining} captured response(s) unused"
            )
