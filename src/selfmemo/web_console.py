"""Local-only browser test console for exercising real Selfmemo APIs.

The console is deliberately dependency-free. It binds to loopback, persists to
separate SQLite files, and exposes only an explicit allowlist of operations.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import ipaddress
import json
from pathlib import Path
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from .confidence import (
    AbstentionPolicy, ConfidenceCalibrator, ConfidenceObservation,
    SQLiteConfidenceStore,
)
from .knowledge import EvidenceSource, KnowledgeClaim, SQLiteKnowledgeStore
from .learning import LearningEngine, SQLiteLearningStore
from .memory import MemoryEngine
from .memory_store import SQLiteMemoryStore
from .models import Document, MemoryRecord
from .rag import RAGEngine
from .runtime import GenerationConfig, GenerationRequest
from .context import TokenBudget
from .learning_context import LearningContextAssembler
from .generation_learning import LearningAugmentedGenerator
from .sqlite_store import SQLiteStore

_MAX_BODY = 1_048_576

_FEATURES = [
    {
        "id": "learning",
        "label": "Persistent learning",
        "status": "available",
        "operations": [
            "learning.observe", "learning.feedback", "learning.recall", "learning.context_assemble",
            "learning.rule_status", "learning.rule_events",
            "learning.retract_rule", "learning.supersede_rule",
            "learning.mark_rule_conflict", "learning.resolve_rule_conflict",
        ],
    },
    {
        "id": "memory",
        "label": "Memory lifecycle",
        "status": "available",
        "operations": [
            "memory.remember", "memory.get", "memory.recall",
            "memory.reinforce", "memory.forget", "memory.prune_expired",
        ],
    },
    {
        "id": "knowledge",
        "label": "Evidence and claims",
        "status": "available",
        "note": "Assessor names and correctness labels are caller-supplied records; this console does not authenticate reviewer identity or establish independent truth.",
        "operations": [
            "knowledge.add_evidence", "knowledge.add_claim",
            "knowledge.search_claims", "knowledge.assess_claim",
            "knowledge.verify_claim", "knowledge.find_contradictions",
            "knowledge.usable_claims",
        ],
    },
    {
        "id": "confidence",
        "label": "Calibration and abstention",
        "status": "available",
        "note": "Correctness labels and assessor names are explicitly supplied inputs; calibration metrics describe those observations and do not authenticate their independence.",
        "operations": [
            "confidence.record", "confidence.calibrate",
            "confidence.metrics", "confidence.decide",
            "confidence.decide_claim",
        ],
    },
    {
        "id": "rag",
        "label": "Lexical RAG",
        "status": "available",
        "operations": [
            "rag.add_document", "rag.search", "rag.delete_document",
            "rag.vector_sync_status",
        ],
    },
    {
        "id": "generation",
        "label": "Local generation",
        "status": "adapter_required",
        "operations": ["generation.llama_cpp", "generation.learning_augmented"],
        "note": "Requires a separately running loopback llama.cpp server. No model is downloaded or started by this console.",
    },
    {
        "id": "semantic_retrieval",
        "label": "Semantic and hybrid retrieval",
        "status": "adapter_required",
        "operations": [],
        "note": "Requires an explicitly configured embedding provider and vector store; the console never fabricates embeddings.",
    },
    {
        "id": "evaluation",
        "label": "Evaluation and replay",
        "status": "cli_workflow",
        "operations": [],
        "note": "Use the existing factuality runner CLI and its documented capture/review/replay workflow. The console does not synthesize truth labels.",
    },
    {
        "id": "review",
        "label": "Independent review",
        "status": "owner_controlled",
        "operations": [],
        "note": "Human reviewer authentication and independent factuality acceptance remain external, owner-controlled gates.",
    },
    {
        "id": "backends",
        "label": "SQL and vector adapters",
        "status": "adapter_required",
        "operations": [],
        "note": "Backend constructors require explicit caller configuration and optional dependencies; no credentials or remote endpoints are inferred.",
    },
]

def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _required(args: dict[str, Any], key: str, *, kind: type = str) -> Any:
    value = args.get(key)
    if not isinstance(value, kind):
        raise TypeError(f"{key} must be {kind.__name__}")
    if kind is str and not value.strip():
        raise ValueError(f"{key} must not be empty")
    return value


class ConsoleState:
    """Owns local stores and routes allowlisted requests to real package APIs."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.learning_store = SQLiteLearningStore(self.data_dir / "learning.sqlite3")
        self.learning = LearningEngine(self.learning_store)
        self.memory_store = SQLiteMemoryStore(self.data_dir / "memory.sqlite3")
        self.memory = MemoryEngine(self.memory_store)
        self.knowledge = SQLiteKnowledgeStore(self.data_dir / "knowledge.sqlite3")
        self.confidence_store = SQLiteConfidenceStore(self.data_dir / "confidence.sqlite3")
        self.calibrator = ConfidenceCalibrator(self.confidence_store)
        self.abstention = AbstentionPolicy(self.calibrator)
        self.document_store = SQLiteStore(self.data_dir / "documents.sqlite3")
        self.rag = RAGEngine(self.document_store)

    def status(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "data_dir": str(self.data_dir),
            "stores": {
                "learning": "SQLite",
                "memory": "SQLite",
                "knowledge": "SQLite",
                "confidence": "SQLite",
                "documents": "SQLite",
            },
            "generation": "not_configured",
            "semantic_retrieval": "not_configured",
        }

    def dispatch(self, operation: str, args: dict[str, Any]) -> Any:
        if not isinstance(operation, str) or not isinstance(args, dict):
            raise TypeError("request must contain an operation string and args object")
        op = operation.strip()
        a = args

        if op == "system.status":
            return self.status()

        if op == "learning.observe":
            return self.learning.observe(
                task=_required(a, "task"), input_text=_required(a, "input_text"),
                output_text=_required(a, "output_text"),
                provider=a.get("provider", "unknown"), model=a.get("model", "unknown"),
                metadata=a.get("metadata"), experience_id=a.get("experience_id"),
            )
        if op == "learning.feedback":
            return self.learning.feedback(
                _required(a, "experience_id"), score=a.get("score"),
                correction=a.get("correction"), notes=a.get("notes", ""),
            )
        if op == "learning.recall":
            return self.learning.recall(_required(a, "task"), limit=a.get("limit", 5))
        if op == "learning.context_assemble":
            assembler = LearningContextAssembler(
                self.learning, self.knowledge, abstention_policy=self.abstention
            )
            return assembler.assemble(
                _required(a, "task"),
                TokenBudget(a.get("context_budget", 4096)),
                claim_confidences=a.get("claim_confidences"),
                scope=a.get("scope", "global"),
                max_rules=a.get("max_rules", 5),
                max_claims=a.get("max_claims", 10),
                allow_guidance_only=a.get("allow_guidance_only", False),
            )
        if op == "learning.rule_status":
            return {"rule_id": _required(a, "rule_id"), "status": self.learning.rule_status(a["rule_id"])}
        if op == "learning.rule_events":
            return self.learning.rule_events(a.get("rule_id"))
        if op == "learning.retract_rule":
            self.learning.retract_rule(
                _required(a, "rule_id"), actor=_required(a, "actor"),
                rationale=_required(a, "rationale"),
            )
            return {"retracted": True}
        if op == "learning.supersede_rule":
            self.learning.supersede_rule(
                _required(a, "rule_id"), _required(a, "replacement_rule_id"),
                actor=_required(a, "actor"), rationale=_required(a, "rationale"),
            )
            return {"superseded": True}
        if op == "learning.mark_rule_conflict":
            conflict_id = self.learning.mark_rule_conflict(
                _required(a, "rule_a"), _required(a, "rule_b"),
                actor=_required(a, "actor"), rationale=_required(a, "rationale"),
            )
            return {"conflict_id": conflict_id}
        if op == "learning.resolve_rule_conflict":
            self.learning.resolve_rule_conflict(
                _required(a, "conflict_id"), keep_rule_id=_required(a, "keep_rule_id"),
                retire_rule_id=_required(a, "retire_rule_id"),
                disposition=a.get("disposition", "superseded"),
                actor=_required(a, "actor"), rationale=_required(a, "rationale"),
            )
            return {"resolved": True}

        if op == "memory.remember":
            item = MemoryRecord(
                id=a.get("id") or str(uuid4()), content=_required(a, "content"),
                memory_type=a.get("memory_type", "episodic"),
                metadata=a.get("metadata") or {}, importance=a.get("importance", 0.5),
                confidence=a.get("confidence", 1.0), expires_at=a.get("expires_at"),
            )
            return self.memory.remember(item)
        if op == "memory.get":
            return self.memory.get(_required(a, "memory_id"))
        if op == "memory.recall":
            return self.memory.recall(
                _required(a, "query"), memory_type=a.get("memory_type"),
                limit=a.get("limit", 5),
            )
        if op == "memory.reinforce":
            return self.memory.reinforce(
                _required(a, "memory_id"),
                importance_delta=a.get("importance_delta", 0.05),
                confidence_delta=a.get("confidence_delta", 0.0),
            )
        if op == "memory.forget":
            return {"deleted": self.memory.forget(_required(a, "memory_id"))}
        if op == "memory.prune_expired":
            return {"deleted_count": self.memory.prune_expired(now=a.get("now"))}

        if op == "knowledge.add_evidence":
            evidence = EvidenceSource.from_content(
                source_uri=_required(a, "source_uri"),
                source_type=_required(a, "source_type"),
                content=_required(a, "content"),
                evidence_id=a.get("evidence_id"), metadata=a.get("metadata"),
            )
            self.knowledge.add_evidence(evidence)
            return evidence
        if op == "knowledge.add_claim":
            claim = KnowledgeClaim(
                id=a.get("id") or str(uuid4()), statement=_required(a, "statement"),
                proposition_key=_required(a, "proposition_key"),
                polarity=a.get("polarity", True),
                evidence_ids=tuple(a.get("evidence_ids") or ()),
            )
            self.knowledge.add_claim(claim)
            return claim
        if op == "knowledge.search_claims":
            return self.knowledge.search_claims(_required(a, "query"), limit=a.get("limit", 10))
        if op == "knowledge.assess_claim":
            return self.knowledge.assess_claim(
                _required(a, "claim_id"), status=_required(a, "status"),
                assessed_by=_required(a, "assessed_by"),
                rationale=_required(a, "rationale"),
            )
        if op == "knowledge.verify_claim":
            return self.knowledge.verify_claim(_required(a, "claim_id"))
        if op == "knowledge.find_contradictions":
            return self.knowledge.find_contradictions(_required(a, "claim_id"))
        if op == "knowledge.usable_claims":
            return self.knowledge.usable_claims(a.get("proposition_key"))

        if op == "confidence.record":
            item = ConfidenceObservation(
                id=a.get("id") or str(uuid4()), confidence=a.get("confidence"),
                correct=a.get("correct"), assessed_by=_required(a, "assessed_by"),
                rationale=_required(a, "rationale"), scope=a.get("scope", "global"),
            )
            self.confidence_store.record(item)
            return item
        if op == "confidence.calibrate":
            return self.calibrator.calibrate(a.get("confidence"), scope=a.get("scope", "global"))
        if op == "confidence.metrics":
            return self.calibrator.metrics(scope=a.get("scope", "global"))
        if op == "confidence.decide":
            return self.abstention.decide(
                a.get("confidence"), evidence_verified=a.get("evidence_verified"),
                contradiction_free=a.get("contradiction_free"), scope=a.get("scope", "global"),
            )
        if op == "confidence.decide_claim":
            return self.abstention.decide_claim(
                self.knowledge, _required(a, "claim_id"), a.get("confidence"),
                scope=a.get("scope", "global"),
            )

        if op == "rag.add_document":
            document = Document(
                id=a.get("id") or str(uuid4()), text=_required(a, "text"),
                metadata=a.get("metadata") or {},
            )
            return self.rag.add_document(
                document, chunk_size=a.get("chunk_size", 800),
                overlap=a.get("overlap", 120),
            )
        if op == "rag.search":
            return self.rag.search(_required(a, "query"), limit=a.get("limit", 5))
        if op == "rag.delete_document":
            return {"deleted": self.rag.delete_document(_required(a, "document_id"))}
        if op == "rag.vector_sync_status":
            return self.rag.vector_sync_status()

        if op in {"generation.llama_cpp", "generation.learning_augmented"}:
            from .llama_cpp import LlamaCppGenerationProvider
            base_url = _required(a, "base_url")
            parsed = urlsplit(base_url)
            if parsed.scheme != "http" or parsed.username or parsed.password or not parsed.hostname:
                raise ValueError("generation endpoint must be an unauthenticated loopback http URL")
            host = parsed.hostname.casefold()
            try:
                loopback = ipaddress.ip_address(host).is_loopback
                port = parsed.port
            except ValueError:
                loopback = False
                port = None
            if not loopback or (port is not None and not 1 <= port <= 65535) or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                raise ValueError("generation endpoint must be a loopback IP URL without path, query, or fragment")
            provider = LlamaCppGenerationProvider(base_url, model=a.get("model", "local-model"))
            config = GenerationConfig(
                temperature=a.get("temperature", 0.2), top_p=a.get("top_p", 1.0),
                max_tokens=a.get("max_tokens", 512), seed=a.get("seed"),
            )
            prompt = _required(a, "prompt")
            if op == "generation.llama_cpp":
                return provider.generate(GenerationRequest(
                    prompt=prompt, config=config,
                    system_prompt=a.get("system_prompt"),
                ))
            assembler = LearningContextAssembler(self.learning, self.knowledge, abstention_policy=self.abstention)
            packet = assembler.assemble(
                _required(a, "task"),
                TokenBudget(a.get("context_budget", 4096)),
                claim_confidences=a.get("claim_confidences"),
                scope=a.get("scope", "global"),
                allow_guidance_only=a.get("allow_guidance_only", False),
            )
            return LearningAugmentedGenerator().generate(
                provider, prompt, packet, config=config,
                system_prompt=a.get("system_prompt"),
            )

        raise KeyError(f"unsupported console operation: {op}")

    def close(self) -> None:
        for store in (
            self.learning_store, self.memory_store, self.knowledge,
            self.confidence_store, self.document_store,
        ):
            store.close()


_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Selfmemo Test Console</title>
<style>
:root{font:14px/1.5 system-ui,sans-serif;color:#20242b;background:#f5f6f8}
*{box-sizing:border-box}body{margin:0}header{height:54px;background:#202832;color:#fff;display:flex;align-items:center;justify-content:space-between;padding:0 20px}
main{display:grid;grid-template-columns:240px minmax(0,1fr);min-height:calc(100vh - 54px)}
nav{background:#fff;border-right:1px solid #dfe3e8;padding:14px;overflow:auto}
nav button{display:block;width:100%;text-align:left;border:0;background:transparent;padding:9px;border-radius:5px;color:#303844;cursor:pointer}
nav button.active,nav button:hover{background:#edf1f5}
section{padding:22px;max-width:1100px;width:100%;margin:0 auto}
h1{font-size:20px;margin:0 0 4px}p.sub{color:#66717e;margin:0 0 18px}
.panel{background:#fff;border:1px solid #dfe3e8;border-radius:7px;padding:16px;margin:14px 0}
label{display:block;font-weight:600;margin:12px 0 5px}
select,input,textarea{width:100%;border:1px solid #cbd2da;border-radius:5px;padding:9px;font:13px ui-monospace,monospace;background:#fff;color:#20242b}
textarea{min-height:210px;resize:vertical}
button.run{margin-top:12px;background:#263747;color:#fff;border:0;border-radius:5px;padding:9px 16px;cursor:pointer}
button.run:disabled{opacity:.5;cursor:wait}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#171d24;color:#dce5ee;border-radius:5px;padding:13px;min-height:110px;max-height:480px;overflow:auto}
.meta{font-size:12px;color:#66717e}.status{padding:3px 7px;border-radius:4px;background:#e7edf2}
.actions{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.actions button{border:1px solid #cbd2da;background:#fff;border-radius:5px;padding:6px 10px;cursor:pointer}
@media(max-width:700px){main{grid-template-columns:1fr}nav{border-right:0;border-bottom:1px solid #dfe3e8;display:flex;gap:4px;overflow:auto}nav button{white-space:nowrap;width:auto}}
</style></head>
<body>
<header><strong>Selfmemo / Test Console</strong><span class="meta" style="color:#dce5ee">Local-only · SQLite · No telemetry</span></header>
<main><nav id="nav"></nav><section>
<h1 id="heading">System status</h1><p class="sub" id="description">Directly exercise the installed Selfmemo Python APIs. Results and exceptions are returned without synthetic success states.</p>
<div class="panel"><div class="actions"><span class="status" id="connection">Checking local API…</span><button id="refresh">Refresh status</button></div><pre id="status">Loading…</pre></div>
<div class="panel">
<label for="operation">Operation</label><select id="operation"></select>
<label for="args">Arguments (JSON)</label><textarea id="args" spellcheck="false">{}</textarea>
<div class="actions"><button class="run" id="execute">Execute operation</button><span class="meta" id="hint">Mutating operations write to the local SQLite test database.</span></div>
</div>
<div class="panel"><strong>Result / exception</strong><pre id="result">No operation executed.</pre></div>
<div class="panel"><strong>Capability boundaries</strong><div id="boundaries" class="meta"></div></div>
</section></main>
<script>
const $=id=>document.getElementById(id);let features=[];let selected=null;
const examples={
"system.status":{},
"learning.observe":{task:"summarize a technical document",input_text:"Summarize the API contract",output_text:"Initial summary",provider:"local",model:"test-model"},
"learning.feedback":{experience_id:"PASTE_EXPERIENCE_ID",score:-1,correction:"Preserve explicit preconditions and failure modes.",notes:"Regression feedback"},
"learning.recall":{task:"summarize a technical document",limit:5},
"learning.context_assemble":{task:"summarize a technical document",context_budget:4096,allow_guidance_only:false},
"memory.remember":{content:"SQLite state survives a process restart.",memory_type:"semantic",importance:0.8,confidence:1},
"memory.recall":{query:"SQLite process restart",limit:5},
"knowledge.add_evidence":{source_uri:"https://example.invalid/spec",source_type:"manual-test",content:"The example states that the operation is transactional."},
"knowledge.add_claim":{statement:"The operation is transactional.",proposition_key:"operation transactional",polarity:true,evidence_ids:["PASTE_EVIDENCE_ID"]},
"knowledge.assess_claim":{claim_id:"PASTE_CLAIM_ID",status:"verified",assessed_by:"human-reviewer",rationale:"Reviewed the cited source directly."},
"confidence.record":{confidence:0.9,correct:true,assessed_by:"independent-reviewer",rationale:"Outcome checked against authoritative evidence.",scope:"provider/model/task"},
"confidence.calibrate":{confidence:0.9,scope:"provider/model/task"},
"confidence.decide":{confidence:0.9,evidence_verified:false,contradiction_free:false,scope:"provider/model/task"},
"rag.add_document":{text:"Selfmemo provides provider-neutral learning and evidence-aware retrieval.",chunk_size:800,overlap:120},
"rag.search":{query:"provider-neutral learning",limit:5},
"generation.llama_cpp":{base_url:"http://127.0.0.1:8080",model:"local-model",prompt:"Explain the difference between evidence integrity and truth.",temperature:0.2,max_tokens:256},
"generation.learning_augmented":{base_url:"http://127.0.0.1:8080",model:"local-model",task:"explain evidence integrity",prompt:"Explain evidence integrity.",allow_guidance_only:false,context_budget:4096,temperature:0.2,max_tokens:256}
};
function renderNav(){const nav=$("nav");nav.replaceChildren();for(const f of features){const b=document.createElement("button");b.textContent=f.label;b.className=selected===f.id?"active":"";b.onclick=()=>selectFeature(f.id);nav.append(b)}}
function selectFeature(id){selected=id;const f=features.find(x=>x.id===id);renderNav();$("heading").textContent=f.label;$("description").textContent=f.note||"Operations call the actual Selfmemo API. Inputs are validated by the underlying contracts.";const s=$("operation");s.replaceChildren();for(const op of f.operations){const o=document.createElement("option");o.value=op;o.textContent=op;s.append(o)}if(f.operations.length){s.disabled=false;loadExample()}else{s.disabled=true;$("args").value="{}";$("hint").textContent=f.note||"No direct operation is exposed in this console."} $("boundaries").textContent=f.note||"Available in this console."}
function loadExample(){const op=$("operation").value;$("args").value=JSON.stringify(examples[op]||{},null,2);$("hint").textContent=op.includes("delete")||op.includes("forget")||op.includes("retract")||op.includes("prune")?"Destructive: this changes the local test database. Verify the target ID before execution.":"Calls the actual Python implementation and persists changes to local SQLite."}
async function request(path,body){const r=await fetch(path,{method:body?"POST":"GET",headers:body?{"Content-Type":"application/json"}:{},body:body?JSON.stringify(body):undefined});const d=await r.json();if(!r.ok)throw d;return d}
async function refresh(){try{const d=await request("/api/status");$("connection").textContent="API connected";$("status").textContent=JSON.stringify(d,null,2)}catch(e){$("connection").textContent="API unavailable";$("status").textContent=JSON.stringify(e,null,2)}}
$("operation").onchange=loadExample;$("refresh").onclick=refresh;
$("execute").onclick=async()=>{const b=$("execute");b.disabled=true;try{const args=JSON.parse($("args").value);const out=await request("/api/action",{operation:$("operation").value,args});$("result").textContent=JSON.stringify(out,null,2)}catch(e){$("result").textContent=JSON.stringify(e,null,2)}finally{b.disabled=false}};
(async()=>{try{features=await request("/api/features");selected=features[0].id;renderNav();selectFeature(selected);await refresh()}catch(e){$("status").textContent=JSON.stringify(e,null,2)}})();
</script></body></html>"""


class _Server(HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], state: ConsoleState) -> None:
        self.state = state
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    protocol_version = "HTTP/1.1"

    def log_message(self, _format: str, *args: Any) -> None:
        return

    def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8") -> None:
        raw = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(
            _jsonable(payload), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def _local_request(self) -> bool:
        try:
            if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                return False
        except ValueError:
            return False
        host = self.headers.get("Host", "")
        try:
            parsed = urlsplit("//" + host)
            hostname = parsed.hostname or ""
            if hostname.casefold() == "localhost":
                return True
            return ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            return False

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        try:
            parsed = urlsplit(origin)
            host = parsed.hostname or ""
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            local = host.casefold() == "localhost" or ipaddress.ip_address(host).is_loopback
            return local and port == self.server.server_port and parsed.scheme == "http"
        except ValueError:
            return False

    def do_GET(self) -> None:
        if not self._local_request():
            self._send(403, {"error": "loopback access only"})
            return
        if self.path == "/":
            self._send(200, _HTML, "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self._send(200, self.server.state.status())
        elif self.path == "/api/features":
            self._send(200, _FEATURES)
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._local_request() or not self._same_origin():
            self._send(403, {"error": "loopback same-origin access only"})
            return
        if self.path != "/api/action":
            self._send(404, {"error": "not found"})
            return
        if self.headers.get_content_type() != "application/json":
            self._send(415, {"error": "application/json required"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, {"error": "invalid content length"})
            return
        if length <= 0 or length > _MAX_BODY:
            self._send(413, {"error": f"request body must be between 1 and {_MAX_BODY} bytes"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise TypeError("JSON body must be an object")
            result = self.server.state.dispatch(payload.get("operation"), payload.get("args", {}))
            self._send(200, {"ok": True, "result": _jsonable(result)})
        except Exception as exc:
            self._send(400, {
                "ok": False,
                "error": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(limit=8),
            })


def _loopback_host(value: str) -> str:
    host = value.strip().strip("[]")
    try:
        if ipaddress.ip_address(host).is_loopback:
            return host
    except ValueError:
        if host.casefold() == "localhost":
            return "127.0.0.1"
    raise argparse.ArgumentTypeError("host must be localhost or a loopback IP address")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the local-only Selfmemo test console.")
    parser.add_argument("--data-dir", default="./.selfmemo-console", help="SQLite test data directory")
    parser.add_argument("--host", type=_loopback_host, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args(argv)
    if not 0 < options.port < 65536:
        parser.error("--port must be between 1 and 65535")
    state = ConsoleState(options.data_dir)
    server = _Server((options.host, options.port), state)
    try:
        display_host = f"[{options.host}]" if ":" in options.host else options.host
        print(f"Selfmemo test console: http://{display_host}:{options.port}")
        print(f"SQLite data directory: {state.data_dir}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
