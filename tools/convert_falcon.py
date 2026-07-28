"""Konverter: tiiuae/Falcon3-10B-Instruct-1.58bit -> unser int2-Checkpoint-Format.

Quelle: C:\\cortex\\falcon10b\\hf\\model.safetensors
  - Gewichte: U8 packed (out//4, in), HF-BitNet-Konvention (transformers 4.48
    integrations/bitnet.py): Slot i = Output-Zeilen [i*row_dim + j], LSB-first,
    Code = W+1 (0->-1, 1->0, 2->+1). Empirisch verifiziert: kein 0b11-Code.
  - weight_scale: per-Tensor-Skalar (Quantisierungsskala; HF forward dividiert)
    -> wir speichern 1/scale per Zeile (unsere Engine multipliziert).
  - Keine Sub-Norms (Vanilla Llama + SwiGLU) -> has_sub_norm=false, ffn_swiglu=true.

Ziel: checkpoints/model_state_int2_falcon10b.pt (+ .json Sidecar mit ModelArgs)
  - wqkv = cat(q, k, v), w13 = cat(gate, up) (unsere chunk(2)-Konvention: x1=gate)
  - int2-Repack via pack_weight.convert_weight_int8_to_int2 (MS-Layout)
  - _layout_ms = 1
"""
import os, sys, json, time
import torch
from safetensors import safe_open

# Portable Pfade: Skript liegt in <repo>/tools/, Output in <repo>/checkpoints/
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("FALCON_SRC", os.path.join(_REPO, "hf_model", "model.safetensors"))
CKPT_DIR = os.path.join(_REPO, "checkpoints")
P_OUT = os.path.join(CKPT_DIR, "model_state_int2_falcon10b.pt")
J_OUT = P_OUT.replace(".pt", ".json")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # tools/ (pack_weight)
from pack_weight import convert_weight_int8_to_int2

N_LAYERS = 40

def hf_unpack(packed: torch.Tensor) -> torch.Tensor:
    """HF-BitNet-Unpack: (out//4, in) uint8 -> (out, in) int8 {-1,0,+1}."""
    rd, inn = packed.shape
    out = torch.empty(rd * 4, inn, dtype=torch.int8)
    for i in range(4):
        out[i * rd:(i + 1) * rd] = ((packed >> (2 * i)) & 0x03).to(torch.int8) - 1
    return out

def repack_ms(w_tern: torch.Tensor, scale_scalar: torch.Tensor):
    """(out,in) int8 ternary + Skalar-Scale -> packed (out,in//4) int8 + per-row bf16."""
    s = 1.0 / scale_scalar.float().item()
    ws = torch.full((w_tern.shape[0],), s, dtype=torch.bfloat16)
    return convert_weight_int8_to_int2(w_tern), ws

t0 = time.time()
f = safe_open(SRC, framework="pt")
out = {}
sanity_done = False

for n in range(N_LAYERS):
    p = f"model.layers.{n}."
    q = hf_unpack(f.get_tensor(p + "self_attn.q_proj.weight"))
    k = hf_unpack(f.get_tensor(p + "self_attn.k_proj.weight"))
    v = hf_unpack(f.get_tensor(p + "self_attn.v_proj.weight"))
    o = hf_unpack(f.get_tensor(p + "self_attn.o_proj.weight"))
    g = hf_unpack(f.get_tensor(p + "mlp.gate_proj.weight"))
    u = hf_unpack(f.get_tensor(p + "mlp.up_proj.weight"))
    d = hf_unpack(f.get_tensor(p + "mlp.down_proj.weight"))

    if not sanity_done:
        vals, cnt = torch.unique(g, return_counts=True)
        print(f"[sanity] layer0 gate: Werte {vals.tolist()} (muss [-1,0,1] sein), "
              f"Anteile {[round(c / g.numel(), 3) for c in cnt.tolist()]}")
        sc = f.get_tensor(p + "mlp.gate_proj.weight_scale").float().item()
        print(f"[sanity] layer0 gate scale={sc} -> dequant 1/s={1/sc:.5f} "
              f"(eff. |w|~{1/sc:.4f}, plausibel ~0.02-0.06)")
        sanity_done = True

    wqkv = torch.cat([q, k, v], 0)
    w13 = torch.cat([g, u], 0)

    # Scales: q/k/v haben je eigene per-tensor scales -> wqkv per-row aus Teilen
    sq = f.get_tensor(p + "self_attn.q_proj.weight_scale").float().item()
    sk = f.get_tensor(p + "self_attn.k_proj.weight_scale").float().item()
    sv = f.get_tensor(p + "self_attn.v_proj.weight_scale").float().item()
    ws_q = torch.full((q.shape[0],), 1.0 / sq, dtype=torch.bfloat16)
    ws_k = torch.full((k.shape[0],), 1.0 / sk, dtype=torch.bfloat16)
    ws_v = torch.full((v.shape[0],), 1.0 / sv, dtype=torch.bfloat16)
    out[f"layers.{n}.attention.wqkv.weight"] = convert_weight_int8_to_int2(wqkv)
    out[f"layers.{n}.attention.wqkv.weight_scale"] = torch.cat([ws_q, ws_k, ws_v])

    pw, ps = repack_ms(o, f.get_tensor(p + "self_attn.o_proj.weight_scale"))
    out[f"layers.{n}.attention.wo.weight"] = pw
    out[f"layers.{n}.attention.wo.weight_scale"] = ps

    sg = f.get_tensor(p + "mlp.gate_proj.weight_scale").float().item()
    su = f.get_tensor(p + "mlp.up_proj.weight_scale").float().item()
    ws_g = torch.full((g.shape[0],), 1.0 / sg, dtype=torch.bfloat16)
    ws_u = torch.full((u.shape[0],), 1.0 / su, dtype=torch.bfloat16)
    out[f"layers.{n}.feed_forward.w13.weight"] = convert_weight_int8_to_int2(w13)
    out[f"layers.{n}.feed_forward.w13.weight_scale"] = torch.cat([ws_g, ws_u])

    pw, ps = repack_ms(d, f.get_tensor(p + "mlp.down_proj.weight_scale"))
    out[f"layers.{n}.feed_forward.w2.weight"] = pw
    out[f"layers.{n}.feed_forward.w2.weight_scale"] = ps

    out[f"layers.{n}.attention_norm.weight"] = f.get_tensor(p + "input_layernorm.weight")
    out[f"layers.{n}.ffn_norm.weight"] = f.get_tensor(p + "post_attention_layernorm.weight")

    del q, k, v, o, g, u, d, wqkv, w13
    if n % 10 == 9:
        print(f"  layer {n+1}/{N_LAYERS} ({time.time()-t0:.0f}s)", flush=True)

out["tok_embeddings.weight"] = f.get_tensor("model.embed_tokens.weight")
out["norm.weight"] = f.get_tensor("model.norm.weight")
out["output.weight"] = f.get_tensor("lm_head.weight")
out["_layout_ms"] = torch.tensor([1], dtype=torch.int8)

print(f"Speichere {P_OUT} ...")
torch.save(out, P_OUT)
sz = os.path.getsize(P_OUT) / 1e9
print(f"Fertig: {sz:.2f} GB in {time.time()-t0:.0f}s")

sidecar = {
    "model_args": {
        "dim": 3072, "n_layers": 40, "n_heads": 12, "n_kv_heads": 4,
        "ffn_dim": 23040, "norm_eps": 1e-06, "rope_theta": 1000042.0,
        "has_sub_norm": False, "ffn_swiglu": True,
    },
    "tokenizer_path": "tokenizer_falcon.json",
    "pad_id": 2023,
    "eos_id": 11,
    "chat_format": "falcon",
    "comment": "Falcon3-10B-Instruct-1.58bit (tiiuae), konvertiert 2026-07-19",
}
with open(J_OUT, "w") as fh:
    json.dump(sidecar, fh, indent=2)
print(f"Sidecar: {J_OUT}")
