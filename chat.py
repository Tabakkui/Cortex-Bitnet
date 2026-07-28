"""Interaktiver Chat-CLI fuer die Cortex BitNet Engine.

  python chat.py [--sampling] [--temp 0.8] [--max 128]

Beenden mit /quit oder Ctrl+C. Spezial: /reset loescht den Verlauf.
"""
import sys, os, argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from engine import BitNetEngine
import tokenizer as tok_mod

ap = argparse.ArgumentParser()
ap.add_argument("--sampling", action="store_true", help="Sampling statt Greedy")
ap.add_argument("--temp", type=float, default=0.8)
ap.add_argument("--top_p", type=float, default=0.95)
ap.add_argument("--max", type=int, default=128, help="max neue Tokens")
ap.add_argument("--system", type=str,
    default="You are a helpful assistant. Answer briefly and directly.",
    help="System-Prompt (leer = aus)")
args = ap.parse_args()

tok = tok_mod.Tokenizer(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.model"))
print("[chat] lade engine (einmalig, ~40s Graph-Capture)...", flush=True)
eng = BitNetEngine(r"./checkpoints", prompt_length=96, gen_length=max(64, args.max), mode="int2")
print(f"[chat] bereit ({eng.cuda_graph_mode}). /quit = Ende, /reset = Cache-Reset\n", flush=True)

# Falcon-Checkpoints (Sidecar) tauschen den Tokenizer in der Engine — dann
# auch hier den Falcon-Tokenizer + Falcon-Template nutzen.
FALCON = type(eng.tokenizer).__name__ == "TokenizerHF"
if FALCON:
    tok = eng.tokenizer
    print("[chat] Falcon-Modus (Template + Tokenizer vom Checkpoint)", flush=True)

BOS, HDR_S, HDR_E, EOT = 128000, 128006, 128007, 128009

def build_chat_tokens(user_text):
    if FALCON:
        text = f"<|system|>\n{args.system}\n<|user|>\n{user_text}\n<|assistant|>\n"
        return tok.encode(text, bos=False, eos=False)
    t = [BOS, HDR_S]
    t += tok.encode("user", bos=False, eos=False) + [HDR_E]
    t += tok.encode("\n\n" + user_text, bos=False, eos=False) + [EOT, HDR_S]
    t += tok.encode("assistant", bos=False, eos=False) + [HDR_E]
    t += tok.encode("\n\n", bos=False, eos=False)
    return t

while True:
    try:
        user = input("du > ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        break
    if not user:
        continue
    if user in ("/quit", "/exit"):
        break
    if user == "/reset":
        eng.reset()
        print("[chat] cache zurueckgesetzt")
        continue
    # Chat-Template als Token-Sequenz direkt an die Engine (unterstuetzt
    # Token-Listen seit 2026-07-18)
    tokens = build_chat_tokens(user)
    r = eng.generate(tokens, max_new_tokens=args.max,
                     use_sampling=args.sampling, temperature=args.temp, top_p=args.top_p)
    stop_marker = "<|endoftext|>" if FALCON else "<|eot_id|>"
    out = tok.decode(r["tokens"]).split(stop_marker)[0]
    print(f"bot > {out.strip()}\n[{r['decode_tps']:.0f} tps]\n", flush=True)
