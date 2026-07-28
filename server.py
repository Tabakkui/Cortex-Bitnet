"""Cortex BitNet API Server — OpenAI-kompatibel + Mini Web-UI.

  python server.py [--port 8000]

Endpoints:
  GET  /                     — Mini Web-UI (Chat)
  GET  /health               — Status
  GET  /v1/models            — Modell-Liste
  POST /v1/chat/completions  — Chat (messages[], max_tokens, temperature, top_p)
  POST /v1/completions       — Raw Completion (prompt)
"""
import json, os, sys, time, argparse, threading
from http.server import HTTPServer, BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from engine import BitNetEngine
import tokenizer as tok_mod

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--max-gen", type=int, default=256)
ap.add_argument("--prompt-length", type=int, default=96,
                help="max. Prompt-Tokens (laengere Prompts werden truncated! ACHTUNG: >96 liefert bei Falcon Echo/Garbage — Issue offen)")
ARGS = ap.parse_args()

MODEL_NAME = "cortex-bitnet-2b-int2"
BOS, HDR_S, HDR_E, EOT = 128000, 128006, 128007, 128009
DEFAULT_SYSTEM = "You are a helpful assistant. Answer briefly and directly."

tok = tok_mod.Tokenizer(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.model"))
print(f"[server] lade engine...", flush=True)
eng = BitNetEngine(r"./checkpoints", prompt_length=ARGS.prompt_length, gen_length=ARGS.max_gen, mode="int2")
print(f"[server] bereit ({eng.cuda_graph_mode}), port {ARGS.port}", flush=True)
_eng_lock = threading.Lock()

# Falcon-Checkpoints (Sidecar) tauschen den Tokenizer in der Engine — dann
# hier Falcon-Template + Falcon-Tokenizer nutzen.
FALCON = type(eng.tokenizer).__name__ == "TokenizerHF"
if FALCON:
    tok = eng.tokenizer
    MODEL_NAME = "falcon3-10b-1.58bit-int2"
    print("[server] Falcon-Modus (Template + Tokenizer vom Checkpoint)", flush=True)

HTML = """<!doctype html><meta charset=utf-8><title>Cortex BitNet</title>
<style>body{font-family:sans-serif;max-width:720px;margin:2em auto}#log{white-space:pre-wrap;border:1px solid #ccc;padding:1em;min-height:20em}
input{width:80%;padding:.5em}button{padding:.5em}</style>
<h2>Cortex BitNet (206 TPS)</h2><div id=log></div>
<p><input id=q placeholder="Nachricht..."><button onclick=send()>Send</button>
<script>
async function send(){
 const q=document.getElementById('q').value; if(!q)return;
 const log=document.getElementById('log'); log.textContent+="\\ndu: "+q+"\\nbot: ";
 document.getElementById('q').value='';
 const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({messages:[{role:'user',content:q}],max_tokens:128})});
 const j=await r.json();
 log.textContent+=j.choices[0].message.content+" ["+j.usage.tps.toFixed(0)+" tps]\\n";
 log.scrollTop=log.scrollHeight;
}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key=='Enter')send()});
</script>"""

def build_chat_tokens(messages):
    # Default-System-Prompt einfuegen, wenn der Client keinen schickt
    # (hilft dem kleinen Basismodell merklich auf die Spur).
    if not any(m.get("role") == "system" for m in messages):
        messages = [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)
    if FALCON:
        # Falcon-Chat-Template (Text-Tokens, siehe tokenizer_config.json):
        # <|system|>\n..\n<|user|>\n..\n<|assistant|>\n
        text = ""
        for m in messages:
            role, content = m.get("role", "user"), m.get("content", "")
            if role == "system":
                text += f"<|system|>\n{content}\n"
            elif role == "assistant":
                text += f"<|assistant|>\n{content}<|endoftext|>\n"
            else:
                text += f"<|user|>\n{content}\n"
        text += "<|assistant|>\n"
        return tok.encode(text, bos=False, eos=False)
    t = [BOS]
    for m in messages:
        t += [HDR_S] + tok.encode(m.get("role", "user"), bos=False, eos=False) + [HDR_E]
        t += tok.encode("\n\n" + m.get("content", ""), bos=False, eos=False) + [EOT]
    t += [HDR_S] + tok.encode("assistant", bos=False, eos=False) + [HDR_E]
    t += tok.encode("\n\n", bos=False, eos=False)
    return t

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode() if not isinstance(obj, (bytes, str)) else (obj.encode() if isinstance(obj, str) else obj)
        self.send_response(code)
        self.send_header("Content-Type", "application/json" if not isinstance(obj, (bytes, str)) else "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"status": "ok", "model": MODEL_NAME, "graph_mode": eng.cuda_graph_mode})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": MODEL_NAME, "object": "model"}]})
        if self.path in ("/", "/index.html"):
            return self._send(200, HTML)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            ln = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(ln) or b"{}")
            max_tok = min(int(req.get("max_tokens", 128)), ARGS.max_gen)
            temp = float(req.get("temperature", 0.0))
            top_p = float(req.get("top_p", 0.95))
            sampling = temp >= 0.05

            if self.path == "/v1/chat/completions":
                tokens = build_chat_tokens(req.get("messages", []))
            elif self.path == "/v1/completions":
                prompt = req.get("prompt", "")
                tokens = tok.encode(prompt, bos=not FALCON, eos=False)
            else:
                return self._send(404, {"error": "not found"})

            t0 = time.perf_counter()
            if len(tokens) > ARGS.prompt_length:
                print(f"[server] WARNUNG: prompt {len(tokens)} tokens > prompt_length={ARGS.prompt_length} — wird truncated!", flush=True)
            with _eng_lock:
                r = eng.generate(tokens, max_new_tokens=max_tok,
                                 use_sampling=sampling, temperature=temp, top_p=top_p)
            dt = time.perf_counter() - t0
            stop_marker = "<|endoftext|>" if FALCON else "<|eot_id|>"
            text = tok.decode(r["tokens"]).split(stop_marker)[0].strip()
            n_tok = len(r["tokens"])
            usage = {"prompt_tokens": len(tokens), "completion_tokens": n_tok,
                     "total_tokens": len(tokens) + n_tok, "tps": n_tok / max(dt, 1e-9)}
            if self.path == "/v1/chat/completions":
                return self._send(200, {
                    "id": "chatcmpl-cortex", "object": "chat.completion",
                    "model": MODEL_NAME,
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": text}}],
                    "usage": usage})
            return self._send(200, {
                "id": "cmpl-cortex", "object": "text_completion", "model": MODEL_NAME,
                "choices": [{"index": 0, "finish_reason": "stop", "text": text}],
                "usage": usage})
        except Exception as e:
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        pass

if __name__ == "__main__":
    print(f"[server] http://localhost:{ARGS.port}", flush=True)
    HTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()
