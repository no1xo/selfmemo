"""Memory lifecycle orchestration, recall scoring, and explicit reinforcement."""
from __future__ import annotations
from datetime import datetime, timezone
from .models import MemoryRecall, MemoryRecord
from .ports import MemoryStore

def _now_iso(now: str | None = None) -> str:
    value = datetime.now(timezone.utc) if now is None else datetime.fromisoformat(now.replace("Z", "+00:00"))
    if value.tzinfo is None: raise ValueError("timestamps must include a timezone")
    return value.astimezone(timezone.utc).isoformat()

class MemoryEngine:
    """Provider-independent API for remembering, recalling, reinforcing, and forgetting."""
    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def remember(self, memory: MemoryRecord) -> MemoryRecord:
        self.store.upsert_memory(memory)
        return memory

    def get(self, memory_id: str) -> MemoryRecord | None:
        return self.store.get_memory(memory_id)

    def recall(self, query: str, *, memory_type: str | None = None,
               limit: int = 5, now: str | None = None) -> list[MemoryRecall]:
        if limit <= 0: raise ValueError("limit must be positive")
        if memory_type is not None and memory_type not in MemoryRecord.TYPES:
            raise ValueError(f"unsupported memory_type: {memory_type}")
        timestamp = _now_iso(now)
        candidates = self.store.search_memories(query, memory_type=memory_type, limit=limit, now=timestamp)
        recalled: list[MemoryRecall] = []
        for memory, lexical_score in candidates:
            # BM25 is converted to a bounded lexical component; importance/confidence
            # influence ranking but never create a match without lexical evidence.
            lexical = lexical_score / (1.0 + lexical_score)
            score = 0.70 * lexical + 0.20 * memory.importance + 0.10 * memory.confidence
            touched = self.store.touch_memory(memory.id, accessed_at=timestamp) or memory
            recalled.append(MemoryRecall(memory=touched, score=score, lexical_score=lexical_score))
        recalled.sort(key=lambda item: (-item.score, item.memory.id))
        return recalled

    def reinforce(self, memory_id: str, *, importance_delta: float = 0.05,
                  confidence_delta: float = 0.0, now: str | None = None) -> MemoryRecord | None:
        memory = self.store.get_memory(memory_id)
        if memory is None: return None
        updated = MemoryRecord(
            id=memory.id, content=memory.content, memory_type=memory.memory_type,
            metadata=dict(memory.metadata),
            importance=min(1.0, max(0.0, memory.importance + importance_delta)),
            confidence=min(1.0, max(0.0, memory.confidence + confidence_delta)),
            created_at=memory.created_at, updated_at=_now_iso(now),
            last_accessed_at=memory.last_accessed_at, access_count=memory.access_count,
            expires_at=memory.expires_at,
        )
        self.store.upsert_memory(updated)
        return updated

    def forget(self, memory_id: str) -> bool:
        return self.store.delete_memory(memory_id)

    def prune_expired(self, *, now: str | None = None) -> int:
        return self.store.purge_expired(now=_now_iso(now))
