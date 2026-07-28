"""Qualitaets-Gate: Falcon3-10B-1.58bit in der Cortex-Engine.
Repo-relativ: aus dem tools/-Verzeichnis aufrufbar (python tools/eval_falcon.py)."""
import sys, os, re, torch
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
os.chdir(_REPO)
os.environ.setdefault("BITNET_CKPT", "model_state_int2_falcon10b.pt")
from engine import BitNetEngine

EOS = "<|endoftext|>"
def report(name, ok, out, extra=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {extra} -> {out[:140]!r}")

eng = BitNetEngine(r"./checkpoints", prompt_length=96, gen_length=128, mode="int2")
tok = eng.tokenizer
def gen(user, system="You are a helpful assistant.", n=128):
    text = f"<|system|>\n{system}\n<|user|>\n{user}\n<|assistant|>\n"
    r = eng.generate(tok.encode(text, bos=False, eos=False), max_new_tokens=n, use_sampling=False)
    toks = r["tokens"]
    stopped = tok.eos_id in toks
    out = tok.decode(toks).split(EOS)[0].strip()
    return out, stopped

out, st = gen("What is the capital of France? Answer in one word.")
report("chat EN (Paris)", "Paris" in out, out, f"eot={st}")
out, st = gen("Erkläre in zwei Sätzen, warum der Himmel blau ist.")
report("chat DE (Thema)", len(out) > 40, out, f"eot={st}")
out, st = gen("What is 84 * 3 / 2? Think step by step, then give the final number.")
report("CoT EN (126)", "126" in re.findall(r"-?\d+", out), out, f"eot={st}")
out, st = gen("Write a Python function fibonacci(n) that returns the n-th Fibonacci number.")
ok = "def fibonacci" in out and "return" in out
report("code (fib)", ok, out, f"eot={st}")
tools = '[{"name": "calculator", "description": "Evaluate a math expression", "parameters": {"type": "object", "properties": {"expr": {"type": "string"}}, "required": ["expr"]}}]'
sys_tool = ("You are a Falcon assistant skilled in function calling.\n\n# Tools\n\n"
            "You have access to the following functions. You MUST use them to answer questions when needed. "
            "For each function call, you MUST return a JSON object inside <tool_call></tool_call> tags.\n\n"
            f"<tools>{tools}</tools>")
out, st = gen("What is 23 times 17 minus 14? Use the calculator.", system=sys_tool)
has_tc = "<tool_call>" in out and "calculator" in out
report("toolcall (calculator JSON)", has_tc, out, f"eot={st}")
