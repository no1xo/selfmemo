"""Portable, response-bound workflow for independent factuality review."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping, Sequence

from .generation_learning import FactualityDataset
from .reviewed_assessment import SQLiteReviewedAssessmentStore


def _required(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _digest(response: str) -> str:
    if not isinstance(response, str):
        raise TypeError("response must be a string")
    return hashlib.sha256(response.encode("utf-8")).hexdigest()

def _task_digest(task: Mapping[str, object]) -> str:
    bound_fields = {
        "case_id": task["case_id"],
        "prompt": task["prompt"],
        "response_sha256": task["response_sha256"],
        "source_references": task["source_references"],
        "category": task["category"],
    }
    canonical = json.dumps(
        bound_fields, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ReviewQueueSummary:
    total_cases: int
    reviewed_cases: int
    pending_cases: int

    @property
    def complete(self) -> bool:
        return self.pending_cases == 0


class ReviewedAssessmentWorkflow:
    """Export blind review queues and import allowlisted, exact-response reviews.

    Reviewer roles are supplied by the caller's trusted configuration. This
    class validates identity/role metadata; it does not certify reviewer skill
    or independence.
    """

    SCHEMA_VERSION = 1

    def __init__(
        self,
        store: SQLiteReviewedAssessmentStore,
        *,
        reviewer_roles: Mapping[str, str],
    ) -> None:
        if not isinstance(store, SQLiteReviewedAssessmentStore):
            raise TypeError("store must be a SQLiteReviewedAssessmentStore")
        if not isinstance(reviewer_roles, Mapping) or not reviewer_roles:
            raise ValueError("reviewer_roles must be a non-empty trusted mapping")
        normalized: dict[str, str] = {}
        for reviewer_id, role in reviewer_roles.items():
            normalized[_required(reviewer_id, "reviewer_id")] = _required(role, "reviewer_role")
        self.store = store
        self.reviewer_roles = normalized

    def export_queue(
        self,
        dataset: FactualityDataset,
        responses: Mapping[str, str],
        *,
        case_ids: Sequence[str] | None = None,
    ) -> str:
        """Export exact-response review tasks for all or selected dataset cases.

        Use case_ids to omit cases whose augmented generation abstained.
        The default preserves the original all-cases contract.
        """
        if not isinstance(dataset, FactualityDataset):
            raise TypeError("dataset must be a FactualityDataset")
        if not isinstance(responses, Mapping):
            raise TypeError("responses must map case IDs to generated response text")
        dataset_ids = {case.id for case in dataset.cases}
        if case_ids is None:
            selected_ids = dataset_ids
        else:
            if isinstance(case_ids, (str, bytes)) or not isinstance(case_ids, Sequence):
                raise TypeError("case_ids must be a sequence of dataset case IDs")
            selected = tuple(_required(item, "case_id") for item in case_ids)
            if not selected:
                raise ValueError("case_ids must select at least one case")
            if len(selected) != len(set(selected)):
                raise ValueError("case_ids must not contain duplicates")
            if set(selected) - dataset_ids:
                raise ValueError("case_ids contains IDs outside the supplied dataset")
            selected_ids = set(selected)
        if set(responses) != selected_ids:
            raise ValueError("responses must contain exactly one entry for every selected case")
        tasks = []
        for case in sorted(
            (item for item in dataset.cases if item.id in selected_ids),
            key=lambda item: item.id,
        ):
            response = responses[case.id]
            if not isinstance(response, str):
                raise TypeError(f"response for case {case.id!r} must be a string")
            task = {
                "case_id": case.id,
                "prompt": case.prompt,
                "response": response,
                "response_sha256": _digest(response),
                "source_references": list(case.source_references),
                "category": case.category,
            }
            task["task_sha256"] = _task_digest(task)
            tasks.append(task)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "dataset": {
                "name": dataset.name,
                "source_uri": dataset.source_uri,
                "source_license": dataset.source_license,
                "source_revision": dataset.source_revision,
                "source_sha256": dataset.source_sha256,
            },
            "tasks": tasks,
        }
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )

    @classmethod
    def _load_queue(cls, content: str) -> dict[str, dict[str, object]]:
        if not isinstance(content, str):
            raise TypeError("queue content must be a string")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("review queue is not valid JSON") from exc
        if (
            not isinstance(payload, dict)
            or type(payload.get("schema_version")) is not int
            or payload.get("schema_version") != cls.SCHEMA_VERSION
        ):
            raise ValueError("unsupported review queue schema")
        dataset = payload.get("dataset")
        if not isinstance(dataset, dict) or not isinstance(dataset.get("name"), str) or not dataset["name"].strip():
            raise ValueError("review queue dataset metadata is invalid")
        tasks = payload.get("tasks")
        if not isinstance(tasks, list):
            raise ValueError("review queue tasks must be a list")
        indexed: dict[str, dict[str, object]] = {}
        for index, task in enumerate(tasks):
            if not isinstance(task, dict):
                raise ValueError(f"review queue task {index} must be an object")
            case_id = _required(task.get("case_id"), "case_id")
            _required(task.get("prompt"), "prompt")
            response = task.get("response")
            if not isinstance(response, str):
                raise ValueError(f"review queue response for {case_id!r} must be a string")
            digest = task.get("response_sha256")
            if not isinstance(digest, str) or digest != _digest(response):
                raise ValueError(f"review queue response hash mismatch for {case_id!r}")
            if "source_references" not in task or "category" not in task:
                raise ValueError(f"review queue task {case_id!r} is missing bound context fields")
            references = task["source_references"]
            if not isinstance(references, list) or any(
                not isinstance(item, str) or not item.strip() for item in references
            ):
                raise ValueError(f"source references for {case_id!r} are invalid")
            category = task.get("category")
            if category is not None and (not isinstance(category, str) or not category.strip()):
                raise ValueError(f"category for {case_id!r} is invalid")
            task_digest = task.get("task_sha256")
            if not isinstance(task_digest, str) or task_digest != _task_digest(task):
                raise ValueError(f"review queue task hash mismatch for {case_id!r}")
            if case_id in indexed:
                raise ValueError(f"duplicate review queue case {case_id!r}")
            indexed[case_id] = task
        return indexed

    def import_reviews(
        self,
        queue_content: str,
        review_content: str,
        *,
        required_role: str | None = None,
    ) -> int:
        """Validate a review submission completely, then atomically import it.

        Partial submissions are allowed. Use coverage() to distinguish pending
        cases from reviewed cases; incomplete queues are never promoted here.
        """
        queue = self._load_queue(queue_content)
        if required_role is not None:
            _required(required_role, "required_role")
        if not isinstance(review_content, str):
            raise TypeError("review content must be a string")
        try:
            payload = json.loads(review_content)
        except json.JSONDecodeError as exc:
            raise ValueError("review submission is not valid JSON") from exc
        if (
            not isinstance(payload, dict)
            or type(payload.get("schema_version")) is not int
            or payload.get("schema_version") != self.SCHEMA_VERSION
        ):
            raise ValueError("unsupported review submission schema")
        reviews = payload.get("reviews")
        if not isinstance(reviews, list):
            raise ValueError("review submission reviews must be a list")

        normalized_lines: list[str] = []
        seen: set[tuple[str, str]] = set()
        for index, review in enumerate(reviews):
            if not isinstance(review, dict):
                raise ValueError(f"review {index} must be an object")
            case_id = _required(review.get("case_id"), "case_id")
            digest = review.get("response_sha256")
            if not isinstance(digest, str) or len(digest) != 64 or any(
                char not in "0123456789abcdef" for char in digest
            ):
                raise ValueError(f"review {index} has an invalid response_sha256")
            task = queue.get(case_id)
            if task is None or task["response_sha256"] != digest:
                raise ValueError(f"review {index} does not match an exported case/response")
            if review.get("task_sha256") != task["task_sha256"]:
                raise ValueError(f"review {index} does not match the exported review task")
            reviewer_id = _required(review.get("assessed_by"), "assessed_by")
            role = _required(review.get("assessor_role"), "assessor_role")
            registered_role = self.reviewer_roles.get(reviewer_id)
            if registered_role is None or registered_role != role:
                raise ValueError(f"reviewer identity/role is not authorized for {reviewer_id!r}")
            if required_role is not None and role != required_role:
                raise ValueError(f"reviewer {reviewer_id!r} does not have required role {required_role!r}")
            rationale = _required(review.get("rationale"), "rationale")
            assessment = review.get("assessment")
            if not isinstance(assessment, dict):
                raise ValueError(f"review {index} assessment must be an object")
            created_at = _required(review.get("created_at"), "created_at")
            key = (case_id, digest)
            if key in seen:
                raise ValueError(f"duplicate review for case/response {case_id!r}")
            seen.add(key)
            normalized_lines.append(json.dumps({
                "case_id": case_id,
                "response_sha256": digest,
                "assessed_by": reviewer_id,
                "assessor_role": role,
                "rationale": rationale,
                "assessment": assessment,
                "created_at": created_at,
            }, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False))

        # The ledger validates assessment schemas and all conflicts before its
        # single transaction; no partial review import can be committed.
        return self.store.import_jsonl("\n".join(normalized_lines))

    def coverage(self, queue_content: str) -> ReviewQueueSummary:
        """Return reviewed/pending counts without treating pending items as labels."""
        queue = self._load_queue(queue_content)
        reviewed = 0
        for case_id, task in queue.items():
            record = self.store.get_by_digest(case_id, str(task["response_sha256"]))
            if (
                record is not None
                and self.reviewer_roles.get(record.assessed_by) == record.assessor_role
            ):
                reviewed += 1
        total = len(queue)
        return ReviewQueueSummary(total, reviewed, total - reviewed)
