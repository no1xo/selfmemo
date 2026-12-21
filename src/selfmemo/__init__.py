from .backends import BackendDescriptor, BackendRegistration, BackendRegistry
from .federation import (BackendHealth, BackendQueryFailure, FederatedSearchError, FederatedSearchReport, FederatedVectorStore, ReplicaSyncError, ReplicatedVectorStore, VectorBackendRouter)
"""Local-first, provider-independent memory, RAG, context, and multimodal contracts."""
from .adapter import ProviderAdapterBase, ProviderExecutionError, ProviderExecutionPolicy
from .adapter_protocols import DocumentProcessorAdapter, MultimodalProviderAdapter, OCRProviderAdapter
from .context import ContextAssembler, ContextCandidate, ContextFormatter, ContextPolicy, ContextReport, TokenBudget, TokenCounter, Utf8ByteCounter
from .embedding import EmbeddingBackend, EmbeddingProviderAdapter
from .fastembed import FastEmbedBackend
from .evaluation import BenchmarkRunner, EvaluationDataset, EvaluationMetrics, EvaluationQuery, EvaluationReport, QueryEvaluation, RetrievalEvaluator
from .learning import LearningEngine, LearningExperience, LearningFeedback, LearnedRule, LearningRuleEvent, SQLiteLearningStore
from .learning_context import ExcludedKnowledge, LearningContextAssembler, LearningContextPacket
from .generation_learning import (ClaimCorrection, EvidenceBoundFactualityAssessor, FactualityAssessment, FactualityAssessor, FactualityCase, FactualityDataset, FactualityEvaluationReport, FactualityEvaluator, FactualityMetrics, LearningAugmentedGenerator, LearningGenerationResult, LiteralPhraseAssessor)
from .learning_feedback import AssessmentFeedbackRecorder, AssessmentFeedbackResult
from .reviewed_assessment import ReviewedAssessmentRecord, ReviewedFactualityAssessor, SQLiteReviewedAssessmentStore
from .review_workflow import ReviewQueueSummary, ReviewedAssessmentWorkflow
from .training_data import ReviewedPreferencePair, ReviewedSFTExample, ReviewedTrainingDataset, ReviewedTrainingDatasetBuilder
from .training_adapter import AdapterTrainingResult, LoRATrainingConfig, train_lora_adapter
from .training_artifact_manifest import TrainingArtifactManifest
from .holdout_evaluation import HoldoutEvaluationManifest
from .paired_evaluation import PairedEvaluationArtifact, PairedReviewManifest
from .evaluation_orchestration import FactualityEvaluationBundle
from .reproducible_evaluation import ReproducibleFactualityRun, dataset_fingerprint
from .runtime_manifest import ModelRuntimeManifest, capture_host_metadata
from .factuality_gate import FactualityEvaluationPlan, FactualityGateArtifact, FactualityGateCheck, FactualityGateCriteria, FactualityQualityGate
from .truthfulqa import TruthfulQALoader
from .knowledge import (ClaimAssessment, ClaimVerificationResult, EvidenceIntegrityResult, EvidenceSource, KnowledgeClaim, SQLiteKnowledgeStore)
from .confidence import (
    AbstentionDecision, AbstentionPolicy, CalibrationEstimate, CalibrationMetrics,
    ConfidenceCalibrator, ConfidenceObservation, SQLiteConfidenceStore,
)
from .media import ArtifactSegment, ExtractedArtifact, MediaMetadata, MediaReference, ProcessingResult, Provenance
from .llama_cpp import LlamaCppGenerationProvider
from .memory import MemoryEngine
from .memory_store import SQLiteMemoryStore
from .models import Chunk, ConsistencyReport, Document, EmbeddingMigrationReport, EmbeddingSpace, MemoryRecall, MemoryRecord, SearchResult, VectorRecord
from .ports import BatchVectorStore, EmbeddingProvider, VectorStore, VectorStoreInspection
from .processing import DocumentProcessRequest, DocumentProcessor, OCRProvider, OCRRequest
from .pipeline import MediaPipeline, MediaPipelineRequest
from .providers import ProviderCapability, ProviderDescriptor, ProviderRegistration, ProviderRegistry
from .rag import RAGEngine
from .runtime import GenerationConfig, GenerationError, GenerationProvider, GenerationRequest, GenerationResponse, MultimodalProvider, MultimodalRequest, MultimodalResponse
from .sqlite_store import SQLiteStore
from .sql_adapters import DBAPIStorageProvider, MariaDBStore, MySQLStore, PostgreSQLStore, StaleReplicationTokenError
from .sql_pool import DBAPIConnectionPool
from .sql_federation import (FederatedSQLSearch, FederatedSQLSearchError, FederatedSQLSearchReport, SQLBackendRouter, SQLLease, SQLLeaseCoordinator, SQLQueryFailure)
from .sql_replication import (SQLReplicaConsistencyReport, SQLReplicaConsistencyStatus, SQLReplicationBootstrapReport, SQLReplicationEngine, SQLReplicationFailure, SQLReplicationReport, SQLReplicationTargetStatus)
from .qdrant_vector_store import QdrantVectorStore
from .lancedb_vector_store import LanceDBVectorStore
from .milvus_vector_store import MilvusVectorStore
from .weaviate_vector_store import WeaviateVectorStore
from .testing import FakeDocumentProcessor, FakeGenerationProvider, FakeMultimodalProvider, FakeOCRProvider, ReplayGenerationProvider
from .vector_store import SQLiteVectorStore

__all__ = [
    "AbstentionDecision", "AbstentionPolicy", "HoldoutEvaluationManifest", "PairedEvaluationArtifact", "PairedReviewManifest", "FactualityEvaluationBundle", "TrainingArtifactManifest", "AdapterTrainingResult", "LoRATrainingConfig", "train_lora_adapter", "ArtifactSegment", "BackendHealth", "BackendQueryFailure",
    "CalibrationEstimate", "CalibrationMetrics", "ConfidenceCalibrator", "ConfidenceObservation",
    "SQLiteConfidenceStore", "DBAPIConnectionPool", "QdrantVectorStore", "LanceDBVectorStore",
    "MilvusVectorStore", "WeaviateVectorStore", "DBAPIStorageProvider", "MariaDBStore", "MySQLStore",
    "PostgreSQLStore", "BackendDescriptor", "BackendRegistration", "BackendRegistry", "BenchmarkRunner",
    "ContextAssembler", "ContextCandidate", "ContextFormatter", "ContextPolicy", "ContextReport", "Chunk",
    "ConsistencyReport", "Document", "DocumentProcessRequest", "EmbeddingMigrationReport",
    "DocumentProcessor", "DocumentProcessorAdapter", "EmbeddingBackend", "EmbeddingProvider",
    "EmbeddingProviderAdapter", "FederatedSearchError", "FederatedSearchReport", "FederatedVectorStore",
    "EmbeddingSpace", "FastEmbedBackend", "FederatedSQLSearch", "FederatedSQLSearchError",
    "FederatedSQLSearchReport", "EvaluationDataset", "EvaluationMetrics", "EvaluationQuery", "EvaluationReport",
    "ExtractedArtifact", "FakeDocumentProcessor", "FakeGenerationProvider", "FakeMultimodalProvider",
    "FakeOCRProvider", "ReplayGenerationProvider", "GenerationConfig", "GenerationError", "GenerationProvider", "GenerationRequest",
    "GenerationResponse", "LearningEngine", "LearningExperience", "LearningFeedback", "LearnedRule", "LearningRuleEvent",
    "SQLiteLearningStore", "ExcludedKnowledge", "LearningContextAssembler", "LearningContextPacket",
    "ClaimCorrection", "ClaimVerificationResult", "EvidenceIntegrityResult", "EvidenceBoundFactualityAssessor", "FactualityAssessment", "FactualityAssessor", "FactualityCase", "FactualityDataset",
    "FactualityEvaluationReport", "FactualityEvaluator", "FactualityMetrics",
    "LearningAugmentedGenerator", "LearningGenerationResult", "LiteralPhraseAssessor",
    "AssessmentFeedbackRecorder", "AssessmentFeedbackResult", "ReviewedAssessmentRecord", "ReviewedFactualityAssessor", "SQLiteReviewedAssessmentStore", "ReviewQueueSummary", "ReviewedAssessmentWorkflow", "ReproducibleFactualityRun", "dataset_fingerprint", "FactualityEvaluationPlan", "FactualityGateArtifact", "FactualityGateCheck", "FactualityGateCriteria", "FactualityQualityGate", "ModelRuntimeManifest", "capture_host_metadata", "TruthfulQALoader", "ClaimAssessment", "EvidenceSource", "KnowledgeClaim", "SQLiteKnowledgeStore",
    "MediaMetadata", "MediaPipeline", "MediaPipelineRequest", "MediaReference", "LlamaCppGenerationProvider",
    "MemoryEngine", "MemoryRecall", "MemoryRecord", "MultimodalProvider", "MultimodalProviderAdapter",
    "MultimodalRequest", "MultimodalResponse", "OCRProvider", "OCRProviderAdapter", "OCRRequest",
    "ProcessingResult", "ProviderAdapterBase", "ProviderCapability", "ProviderDescriptor",
    "ProviderExecutionError", "ProviderExecutionPolicy", "ProviderRegistration", "ProviderRegistry",
    "Provenance", "ReplicaSyncError", "ReplicatedVectorStore", "QueryEvaluation", "RAGEngine",
    "RetrievalEvaluator", "ReviewedPreferencePair", "ReviewedSFTExample", "ReviewedTrainingDataset", "ReviewedTrainingDatasetBuilder", "SQLiteMemoryStore", "SQLiteStore", "SQLBackendRouter", "SQLLease",
    "SQLLeaseCoordinator", "SQLQueryFailure", "SQLReplicationBootstrapReport", "SQLReplicationEngine",
    "SQLReplicationFailure", "SQLReplicationReport", "SQLReplicationTargetStatus", "StaleReplicationTokenError",
    "SQLiteVectorStore", "SearchResult", "TokenBudget", "TokenCounter", "Utf8ByteCounter",
    "VectorBackendRouter", "VectorRecord", "BatchVectorStore", "VectorStore", "VectorStoreInspection",
]
__version__ = "0.11.0"
