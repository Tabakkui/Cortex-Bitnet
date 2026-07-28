"""Bench: Falcon3-10B-1.58bit (gleiches Protokoll wie bench_our_v4.py).

Erzwingt den Falcon-Checkpoint per BITNET_CKPT (Repo-Root = Skript-Dir).
"""
import sys, os, time, json, statistics
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("BITNET_CKPT", "model_state_int2_falcon10b.pt")
from engine import BitNetEngine

print("[bench] Loading engine (Falcon3-10B)...")
eng = BitNetEngine(r"./checkpoints", prompt_length=64, gen_length=128, mode="int2")
print(f"[bench] CUDA graphs: {eng.cuda_graphs_enabled}, mode: {eng.cuda_graph_mode}")
for _ in range(3):
    _ = eng.generate("Hello", max_new_tokens=4, use_sampling=False)
results = []
print("[bench] Real runs...")
for i in range(10):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = eng.generate("The capital of France is", max_new_tokens=128, use_sampling=False)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000
    results.append({"total_ms": total_ms, "prefill_ms": r["prefill_time"] * 1000,
                    "decode_ms": r["decode_time"] * 1000, "decode_tps": r["decode_tps"],
                    "decode_tokens": r["decode_tokens"]})
    print(f"  Run {i+1}: total={total_ms:.0f}ms prefill={r['prefill_time']*1000:.1f}ms decode={r['decode_time']*1000:.1f}ms TPS={r['decode_tps']:.1f}")
tps_list = [x["decode_tps"] for x in results]
print(f"\n[bench] Average TPS: {statistics.mean(tps_list):.1f} ± {statistics.stdev(tps_list):.1f}")
print(f"[bench] Best TPS: {max(tps_list):.1f}")
print(f"[bench] Worst TPS: {min(tps_list):.1f}")
print(f"[bench] Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
with open("bench_results_falcon10b.json", "w") as f:
    json.dump({"model": "Falcon3-10B-Instruct-1.58bit", "runs": results,
               "tps_mean": statistics.mean(tps_list), "tps_max": max(tps_list),
               "tps_min": min(tps_list)}, f, indent=2)
print("[bench] Saved to bench_results_falcon10b.json")
