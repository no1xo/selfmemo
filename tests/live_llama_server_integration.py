from __future__ import annotations
import argparse, json, os, subprocess, tempfile, time, urllib.request
from pathlib import Path

def get(url, payload=None, timeout=240):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Accept":"application/json", **({"Content-Type":"application/json"} if data else {})})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())

def wait_ready(url, process, label, timeout=180):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if process.poll() is not None: raise RuntimeError(f"{label} exited: {process.returncode}")
        try: get(url, timeout=3); return
        except Exception: time.sleep(1)
    raise TimeoutError(f"{label} did not become ready")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--llama-url",default="http://127.0.0.1:8080/v1")
    parser.add_argument("--console-port",type=int,default=8765)
    parser.add_argument("--report",default="live-llama-integration-report.json")
    args=parser.parse_args()
    report={"test":"selfmemo-client-to-llama-server-real-model","model_repository":"ggml-org/Qwen3.5-0.8B-GGUF","quantization":"Q4_0","transport":"HTTP OpenAI-compatible API","checks":[]}
    with tempfile.TemporaryDirectory(prefix="selfmemo-llama-live-") as data_dir:
        console=subprocess.Popen(["selfmemo-web","--host","127.0.0.1","--port",str(args.console_port),"--data-dir",data_dir,"--test-root","./tests"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env={**os.environ,"PYTHONUNBUFFERED":"1"})
        try:
            root=f"http://127.0.0.1:{args.console_port}"
            wait_ready(root+"/api/status",console,"Selfmemo console")
            models=get(args.llama_url+"/models").get("data",[])
            model=next((x.get("id") for x in models if isinstance(x,dict) and x.get("id")),None)
            if not model: raise AssertionError(f"llama-server returned no model ID: {models}")
            report["model_id"]=model
            report["checks"].append({"name":"llama_server_models_endpoint","status":"passed"})
            def action(op, values):
                result=get(root+"/api/action",{"operation":op,"args":values})
                if result.get("ok") is not True: raise AssertionError(f"{op} failed: {result}")
                return result["result"]
            common={"base_url":args.llama_url,"model":model,"temperature":0,"max_tokens":64}
            discovery=action("generation.models",common)
            if model not in discovery.get("models",[]): raise AssertionError(f"Selfmemo model discovery failed: {discovery}")
            report["checks"].append({"name":"selfmemo_model_discovery","status":"passed"})
            direct=action("generation.chat",{**common,"system_prompt":"You are a concise test assistant. Answer in plain text.","messages":[{"role":"user","content":"Reply with the exact token QWEN35_LIVE_OK."}]})
            if direct.get("provider")!="llama.cpp" or not isinstance(direct.get("text"),str) or not direct["text"].strip(): raise AssertionError(f"Real inference failed: {direct}")
            report["direct_inference"]={"provider":direct.get("provider"),"model":direct.get("model"),"finish_reason":direct.get("finish_reason"),"usage":direct.get("usage"),"response_text":direct["text"][:500]}
            report["checks"].append({"name":"selfmemo_direct_real_inference","status":"passed"})
            multi=action("generation.chat",{**common,"messages":[{"role":"user","content":"Remember this token: MULTITURN_QWEN_35."},{"role":"assistant","content":"I will remember MULTITURN_QWEN_35."},{"role":"user","content":"Repeat the token from the previous turn exactly."}]})
            if not isinstance(multi.get("text"),str) or not multi["text"].strip(): raise AssertionError(f"Multi-turn inference failed: {multi}")
            report["multi_turn"]={"provider":multi.get("provider"),"model":multi.get("model"),"response_text":multi["text"][:500]}
            report["checks"].append({"name":"selfmemo_multiturn_real_inference","status":"passed"})
            augmented=action("generation.chat_augmented",{**common,"context_budget":1024,"memory_limit":0,"rag_limit":0,"retrieval_mode":"lexical","messages":[{"role":"user","content":"What is the capital of France?"}]})
            if augmented.get("abstained") is not True or augmented.get("response") is not None: raise AssertionError(f"Expected evidence-gate abstention: {augmented}")
            report["augmented_abstention"]={"abstained":True,"response":None,"reasons":augmented.get("abstention_reasons",[])}
            report["checks"].append({"name":"augmented_evidence_gate_abstention","status":"passed"})
            report["status"]="passed"
        finally:
            console.terminate()
            try: console.wait(timeout=10)
            except subprocess.TimeoutExpired: console.kill(); console.wait(timeout=5)
            if console.stdout:
                output=console.stdout.read()
                if output and "status" not in report: report["console_log_tail"]=output[-4000:]
    Path(args.report).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if report.get("status")=="passed" else 1

if __name__=="__main__": raise SystemExit(main())
