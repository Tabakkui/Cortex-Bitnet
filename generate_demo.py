"""Demo: Textgenerierung mit dem finalen Cortex BitNet Engine Repo.

Usage:
  python generate_demo.py ["prompt"] [max_tokens]
"""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from engine import BitNetEngine
import tokenizer as tok_mod

PROMPT = sys.argv[1] if len(sys.argv) > 1 else "The capital of France is"
MAX_TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 48

tok = tok_mod.Tokenizer(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.model"))
eng = BitNetEngine(r"./checkpoints", prompt_length=16, gen_length=64, mode="int2")
print(f"[demo] graphs={eng.cuda_graph_mode}")
r = eng.generate(PROMPT, max_new_tokens=MAX_TOK, use_sampling=False)
print(f"[demo] PROMPT: {PROMPT!r}")
print(f"[demo] OUT:    {tok.decode(r['tokens'])!r}")
print(f"[demo] decode_tps={r['decode_tps']:.1f} prefill_tps={r['prefill_tps']:.1f}")
