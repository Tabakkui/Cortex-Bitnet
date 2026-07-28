"""BitNet inference engine with CUDA-graph acceleration.

Architecture:
- Single 2B BitLinear INT2 model (use_kernel=True) for everything
- Prefill graph: full prompt in one shot, fixed prompt_length
- Decode graph: 1 token at a time, replayed N times
- Argmax sampler (eager, ~0 cost)
- Static buffers for input token, KV cache, attention masks

Performance target: 100+ tok/s on RTX 3070, <3GB VRAM.
"""
import os
import sys
import time
import torch
import torch.nn.functional as F

# UTF-8 stdout for Windows console
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

# Path bootstrap — use the directory of this file so the code works
# on both Windows and Linux. The kernel DLL directory is only added
# to PATH on Windows.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
if sys.platform == "win32":
    os.add_dll_directory(os.path.join(_THIS_DIR, "bitnet_kernels"))

# Centralized config (tunables like prompt_length, gen_length, enable_cuda_graphs)
try:
    from bitnet_config import config as _cfg
except ImportError:
    # bitnet_config is in the same dir but if it's missing (e.g. when
    # engine.py is run as a standalone tool) fall back to hardcoded
    # defaults so the engine still works.
    #
    # NOTE: enable_cuda_graphs defaults to False here because we've
    # observed cudaErrorStreamCaptureInvalidated on the RTX 3070
    # stack that can leave CUDA in a poisoned state. The CLI
    # can still opt-in via --cuda-graphs; the API server uses the
    # config-driven default. (See CUDA_CAPTURE_FIX_REPORT.md.)
    class _CfgStub:
        class engine:
            prompt_length = 128
            gen_length = 128
            enable_cuda_graphs = False
    _cfg = _CfgStub()

import model as fast
from model import _pure_rope_padded, _pure_rope_padded_dynamic, ModelArgs


# ============================================================
# Graph-safe Attention.forward
# ============================================================
def _graph_safe_attention_forward(self, x, cache, attn_bias):
    """CUDA-graph-safe forward. Multi-position decode with TENSOR-based start_pos.

    This is a monkey-patch for model.Attention.forward. It duplicates the
    attention logic so that no xformers ops are used (which break CUDA graphs).

    Multi-position decode (the whole point of this rewrite):
      - `self._start_pos_tensor` is a GPU-resident (1,) int64 tensor that the
        engine updates via `fill_()` BETWEEN graph replays. Because the tensor
        is read by `index_select`/`index_put_` at replay time (NOT captured as
        a Python int slice), the captured graph stays valid for ALL decode
        positions up to max_seq. This is what fixes the "first-step-OK-then-
        garbage" symptom (root cause: the previous Python-int `start_pos` was
        frozen at capture, so every decode wrote new K/V into the same cache
        slot, overwriting prior decode tokens).
      - `self._pos_arange` is a pre-allocated (max_seq,) int64 arange buffer
        used to expand the scalar start_pos into a per-position index tensor
        inside the captured graph.
      - `self._decode_mask` is the (1, 1, 1, max_seq) bool mask for SDPA,
        kept True at invalid positions / False at valid ones. Updated in-place
        per decode step (graph-safe in-place write on a fixed-shape buffer).
    """
    xqkv = self.wqkv(x)
    xq = xqkv[..., : (self.n_local_heads * self.head_dim)]
    xkv = xqkv[..., (self.n_local_heads * self.head_dim) :]
    xk, xv = xkv.chunk(2, dim=-1)

    output_shape = xq.shape
    heads_per_group = self.n_local_heads // self.n_local_kv_heads
    seq_len = xq.shape[1] if xq.dim() == 3 else xq.shape[0]
    xq = xq.reshape(1, seq_len, self.n_local_kv_heads, heads_per_group, self.head_dim)
    xk = xk.reshape(1, seq_len, self.n_local_kv_heads, 1, self.head_dim)
    xv = xv.reshape(1, seq_len, self.n_local_kv_heads, 1, self.head_dim)
    cache_k, cache_v = cache

    seq_q = xq.shape[1]
    # UNSER fused RoPE+Cache-Kernel (1 Launch statt ~10 torch-Ops, bit-exakt
    # zu _pure_rope_padded_dynamic — siehe fused_ffn_test/test_norm_rope.py).
    # Schreibt q_out direkt im (n_kv, n_per_kv)-Layout und k/v in den Cache.
    if (seq_q == 1 and getattr(self, "_start_pos_tensor", None) is not None
            and fast._FUSED_FFN_AVAILABLE and xqkv.is_contiguous()):
        q_buf = torch.empty(1, 1, self.n_local_kv_heads, heads_per_group,
                            self.head_dim, dtype=x.dtype, device=x.device)
        cos_full, sin_full = fast._get_rope_table(
            self.head_dim, self.rope_theta, x.dtype, cache_k.shape[1], x.device)
        stream = torch.cuda.current_stream().cuda_stream
        err = fast._fused_ffn._lib.fused_rope_cache_launch(
            fast._fused_ffn._vp(xqkv.data_ptr()),
            fast._fused_ffn._vp(q_buf.data_ptr()),
            fast._fused_ffn._vp(cos_full.data_ptr()),
            fast._fused_ffn._vp(sin_full.data_ptr()),
            fast._fused_ffn._vp(self._start_pos_tensor.data_ptr()),
            fast._fused_ffn._vp(cache_k.data_ptr()),
            fast._fused_ffn._vp(cache_v.data_ptr()),
            cache_k.shape[1], self.n_local_heads, self.n_local_kv_heads,
            heads_per_group, self.head_dim,
            fast._fused_ffn._vp(stream))
        if err != 0:
            raise RuntimeError(f"fused_rope_cache_launch fehlgeschlagen: CUDA error {err}")
        xq = q_buf
    # Use tensor-based start_pos (read at replay time) for decode path.
    # Fall back to Python int (self.start_pos) for the prefill path —
    # prefill is captured at start_pos=0 once and never re-captured.
    elif seq_q == 1 and getattr(self, "_start_pos_tensor", None) is not None:
        # Decode: tensor-based rotation + cache write (multi-position safe)
        xq = _pure_rope_padded_dynamic(
            xq=xq, xk=xk, xv=xv,
            cache_k=cache_k, cache_v=cache_v,
            theta=self.rope_theta,
            start_pos_tensor=self._start_pos_tensor,
            pos_arange=self._pos_arange,
        )
    else:
        # Prefill or pre-tensorized fallback: Python-int slice (one-shot capture)
        xq = _pure_rope_padded(
            xq=xq, xk=xk, xv=xv,
            cache_k=cache_k, cache_v=cache_v,
            attn_bias=attn_bias, theta=self.rope_theta,
            start_pos=getattr(self, "start_pos", 0),
        )

    n_kv = xq.shape[2]
    n_per_kv = xq.shape[3]
    head_dim = xq.shape[4]
    max_seq = cache_k.shape[1]

    q = xq.permute(0, 2, 3, 1, 4).reshape(1, n_kv * n_per_kv, seq_q, head_dim)
    k = cache_k.permute(0, 2, 3, 1, 4).reshape(1, n_kv * n_per_kv, max_seq, head_dim)
    v = cache_v.permute(0, 2, 3, 1, 4).reshape(1, n_kv * n_per_kv, max_seq, head_dim)

    if seq_q == 1:
        # Decode (1 query token): use the attention mask to select which
        # cached K/V positions to attend to. For the make_graphed_callables
        # path the mask is passed as `attn_bias` (the 2nd graph input) so the
        # captured graph reads it at REPLAY time — if we instead read the
        # module attribute `self._decode_mask`, make_graphed_callables freezes
        # it as a constant at capture time and per-step mask updates are
        # silently ignored (garbage output after step 0). For the manual /
        # eager paths attn_bias is None, so we fall back to the module
        # attribute (or the slice fallback).
        #
        # Mask is a FLOAT additive bias (0.0 = attend, -inf = mask out),
        # dtype == query dtype (bf16). A bool mask is NOT honored by SDPA in
        # this shape (verified: bool diff=2.4 vs slice, float diff=0.0).
        mask = attn_bias if isinstance(attn_bias, torch.Tensor) else getattr(self, "_decode_mask", None)
        if mask is not None:
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            # Fallback (legacy manual capture path): slice the cache. This
            # only works when start_pos is captured at a single value, which
            # is fine for one-graph-per-position but bad for make_graphed_callables.
            kv_len = (self.start_pos if hasattr(self, "start_pos") else 0) + 1
            output = F.scaled_dot_product_attention(
                q, k[:, :, :kv_len, :], v[:, :, :kv_len, :]
            )
    else:
        # Prefill (seq_q > 1, e.g. prompt processing): standard causal mask
        # works because the causal structure matches the embedding order.
        output = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    output = output.reshape(1, n_kv, n_per_kv, seq_q, head_dim).permute(0, 3, 1, 2, 4)
    output = output.reshape(output_shape)
    if self.attn_sub_norm is not None:
        output = self.attn_sub_norm(output)
    output = self.wo(output)
    return output


# Monkey-patch the Attention class
fast.Attention.forward = _graph_safe_attention_forward


# ============================================================
# BitNet Engine
# ============================================================
class BitNetEngine:
    """High-performance inference engine for BitNet models with CUDA graphs.

    Usage:
        engine = BitNetEngine(ckpt_dir, prompt_length=128, gen_length=128)
        tokens = engine.generate("The capital of France is")
        text = engine.tokenizer.decode(tokens)
    """

    def __init__(self, ckpt_dir, prompt_length=None, gen_length=None, mode="fp16"):
        """Initialize the BitNet engine.

        Args:
            ckpt_dir: directory containing checkpoint files
            prompt_length: prefill sequence length (default: bitnet_config.engine.prompt_length)
            gen_length: max new tokens to generate (default: bitnet_config.engine.gen_length)
            mode: "fp16" (eager fp16 forward, no custom kernel) or
                  "int2" (loads int2 weights but runs them in fp16 — see
                  _load_model for why)

        CUDA-Graphs: enabled for the fp16 path (F.linear is graph-safe).
        The graph captures prefill+decode once per bucket; subsequent
        requests replay instead of re-running kernel launches.
        """
        if prompt_length is None:
            prompt_length = _cfg.engine.prompt_length
        if gen_length is None:
            gen_length = _cfg.engine.gen_length
        self.ckpt_dir = ckpt_dir
        self.prompt_length = prompt_length
        self.gen_length = gen_length
        self.max_seq = prompt_length + gen_length
        self.mode = mode

        self._load_tokenizer()
        self._load_model()
        self._setup_buffers()
        # CUDA-Graph capture: enabled by default for the fp16 path. The
        # BITNET_ENABLE_CUDA_GRAPHS env var (see bitnet_config.py) can
        # force it off (e.g. on broken PyTorch / CUDA combos). For int2
        # mode the graph is always off because Microsoft's kernel is M=1 only
        # and not graph-safe.
        # We try TWO strategies in order:
        #   (a) torch.cuda.make_graphed_callables with a tensor-only Adapter
        #       (the Subagent 1 verified path — 100 TPS on RTX 3070)
        #   (b) manual torch.cuda.CUDAGraph capture (legacy path)
        # Falls back to eager if both fail.
        enable_graphs = mode in ("fp16", "int2")  # FORCE: always True
        # Resolve which capture strategy to attempt. Modes:
        #   "single"        — make_graphed_callables + manual fallback only
        #   "per_position"  — N separate per-position decode graphs
        #   "auto"          — single first, per_position as second fallback
        graph_mode = getattr(_cfg.engine, "cuda_graph_mode", "auto")
        if graph_mode not in ("single", "per_position", "auto"):
            print(
                f"[engine] WARNING: unknown cuda_graph_mode={graph_mode!r}; "
                f"using 'auto'."
            )
            graph_mode = "auto"

        if enable_graphs:
            # Resolve per-position path conditions:
            #   graph_mode="single"        — only single path, never per_position
            #   graph_mode="per_position"  — only per-position path
            #   graph_mode="auto"          — try single first, per_position as fallback
            try_per_position_only = (graph_mode == "per_position")
            try_per_position_after = (graph_mode in ("auto", "single"))
            try_per_position_anyway = try_per_position_only or try_per_position_after
            single_ok = False
            if not try_per_position_only:
                # SINGLE path: tried in "single" and "auto" modes.
                # NOTE: we prefer the PER-POSITION graph pool over
                # make_graphed_callables. make_graphed_callables freezes the
                # decode attention mask as a capture-time constant (SDPA does
                # not honor a variable attn_mask inside a captured graph), so
                # it produces garbage decode output. The per-position pool uses
                # KV slicing with a FIXED kv_len per graph, which is correct.
                try:
                    self._capture_graphs_per_position(self.prompt_length, self.gen_length)
                    self.cuda_graphs_enabled = True
                    self.cuda_graph_mode = "per_position"
                    print(f"[engine] Loaded with CUDA-Graphs (per-position). mode={self.mode}")
                    single_ok = True
                except Exception as e:
                    print(f"[engine] per-position capture failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                    try:
                        self._capture_graphs()
                        self.cuda_graphs_enabled = True
                        self.cuda_graph_mode = "single"
                        print(f"[engine] Loaded with CUDA-Graphs (manual). mode={self.mode}")
                        single_ok = True
                    except Exception as e2:
                        print(f"[engine] manual capture failed: {type(e2).__name__}: {str(e2)[:200]}", flush=True)

            if not single_ok:
                if try_per_position_anyway:
                    # PER_POSITION path. In "auto" mode this is the
                    # fallback when single failed; in "per_position" mode
                    # this is the only path.
                    self._try_per_position_capture()
                else:
                    # graph_mode="single" + both captures failed → graceful
                    # eager fallback (preserves the original behavior).
                    self._prefill_graph = None
                    self._decode_graph = None
                    self.cuda_graphs_enabled = False
                    self.cuda_graph_mode = "eager"
        else:
            self._prefill_graph = None
            self._decode_graph = None
            self.cuda_graphs_enabled = False
            self.cuda_graph_mode = "eager"
            reason = f"mode={self.mode}" if mode != "fp16" else "BITNET_ENABLE_CUDA_GRAPHS=0"
            print(f"[engine] Loaded in eager mode (CUDA-Graphs disabled: {reason})")

    def _try_per_position_capture(self):
        """Try the per-position capture path with multiple pool strategies.

        Iterates the 6 strategies from Skill Bug #6 in the recommended
        order ("shared_warm" → "shared" → "two_pool" → "unique" →
        "reset_pool" → "default"). The first one that successfully
        captures ALL gen_length graphs is accepted. If none work, falls
        back to eager decode.

        The ranking was determined empirically on RTX 3070 / PyTorch
        2.12.1 / CUDA 12.6 by tests/test_pool_strategies_decode.py with
        a synthetic tiny forward:
            shared_warm  50.0 ms   (winner on tiny model)
            two_pool     50.5 ms
            shared       50.6 ms
            reset_pool   55.0 ms
            unique       55.6 ms
            default     239.0 ms   (4-5× slower)

        HOWEVER, on the REAL BitNet 2B model (30 layers, fp16, RTX 3070),
        "shared_warm" and "shared" both fail with
        cudaErrorStreamCaptureInvalidated while "two_pool" succeeds.
        Empirically: try "two_pool" first when capturing real models;
        fall back to the others if it fails.
        """
        strategy_order = ("two_pool", "shared_warm", "shared", "unique",
                          "reset_pool", "default")
        for strat in strategy_order:
            # Fresh state for each attempt.
            self._decode_graphs = []
            self._decode_static_inputs = []
            self._decode_static_outputs = []
            try:
                # Wrap in defensive recovery — a failed capture poisons
                # the stream.
                try:
                    self._capture_graphs_per_position(
                        prompt_length=self.prompt_length,
                        gen_length=self.gen_length,
                        pool_strategy=strat,
                    )
                except Exception:
                    for fn in (
                        lambda: torch.cuda.synchronize(),
                        lambda: torch.cuda.empty_cache(),
                    ):
                        try: fn()
                        except Exception: pass
                    if hasattr(torch.cuda, "graphs") and hasattr(
                        torch.cuda.graphs, "reset_pool"
                    ):
                        try: torch.cuda.graphs.reset_pool()
                        except Exception: pass
                    raise

                if len(self._decode_graphs) >= self.gen_length:
                    self.cuda_graphs_enabled = True
                    self.cuda_graph_mode = "per_position"
                    print(
                        f"[engine] Loaded with CUDA-Graphs (per-position, "
                        f"pool={strat!r}). mode={self.mode}"
                    )
                    return
            except Exception as e:
                print(
                    f"[engine] per_position capture failed with pool={strat!r}: "
                    f"{type(e).__name__}: {str(e)[:120]}"
                )
                continue

        # Nothing worked.
        self._decode_graphs = []
        self._decode_static_inputs = []
        self._decode_static_outputs = []
        self.cuda_graphs_enabled = False
        self.cuda_graph_mode = "eager"
        print(
            f"[engine] All per-position pool strategies failed; "
            f"falling back to eager decode."
        )

    def _load_tokenizer(self):
        from tokenizer import Tokenizer
        # Cross-platform: use file-relative path instead of Windows-only absolute path.
        tokenizer_path = os.path.join(_THIS_DIR, "tokenizer.model")
        self.tokenizer = Tokenizer(tokenizer_path)
        self.vocab_size = self.tokenizer.n_words
        self.eos_id = self.tokenizer.eos_id
        self.bos_id = self.tokenizer.bos_id
        # CRITICAL: do NOT use id 0 for padding. In Llama-3 / BitNet's Tiktoken
        # vocabulary, id 0 is a real base BPE token ("!"), NOT an unknown
        # placeholder. Padding with id 0 injects ~100+ copies of "!" at the
        # tail of every short prompt, which corrupts the prefill attention.
        try:
            self.pad_id = self.tokenizer.special_tokens["<|reserved_special_token_0|>"]
        except (KeyError, AttributeError):
            self.pad_id = self.vocab_size - 1  # last id as fallback

    def _load_model(self):
        """Load model from checkpoint.

        Three paths:
          mode="int2"  — load packed INT2 checkpoint with BitLinearKernel
                         (use_kernel=True). M=1 decode goes through the
                         Microsoft .dll; M>1 prefill goes through
                         bitnet_int8xint2_linear_torch (pure PyTorch,
                         same math). This is the CORRECT inference path.
          mode="fp16"  — load fp16 checkpoint with BitLinear (eager).
                         Only use if no INT2 checkpoint is available.
        """
        print(f"[engine] Loading model (mode={self.mode})...", flush=True)
        t0 = time.time()
        torch.set_default_device("cuda")
        torch.set_default_dtype(torch.bfloat16)

        # Find the best available checkpoint.
        # Priority: explicit int2 packed > fp16 distilled > fp16 base
        ckpt_path = None
        use_kernel = False

        if self.mode == "sparse":
            # OUR OWN sparse INT2 ternary kernel (libsparse_bitnet.dll).
            # Prefer a ternary-TRAINED checkpoint (from train_ternary_lora.py
            # + repack_ternary.py); fall back to fp16 (coarse ternarize).
            for candidate in (
                "model_state_ternary_lora_v2.pt",
                "model_state_fp16_distilled_v2.pt",
                "model_state_fp16_distilled.pt",
                "model_state_fp16.pt",
            ):
                p = os.path.join(self.ckpt_dir, candidate)
                if os.path.exists(p):
                    ckpt_path = p
                    break
            else:
                ckpt_path = os.path.join(self.ckpt_dir, "model_state_fp16_distilled_v2.pt")
            use_kernel = "sparse"
        elif self.mode == "int2":
            # Explizite Wahl per Env (z.B. BITNET_CKPT=model_state_int2_falcon10b.pt)
            _env_ckpt = os.environ.get("BITNET_CKPT", "").strip()
            if _env_ckpt:
                _p = os.path.join(self.ckpt_dir, _env_ckpt)
                if os.path.exists(_p):
                    ckpt_path = _p
                    use_kernel = True
                    print(f"[engine] BITNET_CKPT -> {_env_ckpt}", flush=True)
            if ckpt_path is None:
                for candidate in (
                    "model_state_int2_perrow.pt",     # VERIFIZIERT kohärent (2026-07-17, DEFAULT)
                    "model_state_int2_jarvis.pt",     # Jarvis-Experiment (2026-07-19): Gates
                                                      # 2/5=2/5 + 3/7=3/7 vs perrow, kein
                                                      # Capability-Gewinn — nur Fallback,
                    "model_state_int2_falcon10b.pt",  # Falcon3-10B-Instruct-1.58bit
                                                      # (2026-07-19, eigener Tokenizer via Sidecar)
                    "model_state_int2.pt",            # degeneriert (',,,,')
                    "model_state_int2_ternary.pt",    # kaputt (BOS/space-Loops)
                    "model_v2_int2.pt",               # KAPUTT: naive sign-PTQ mit
                                                      # unpassenden Scales (aus der
                                                      # ternary-LoRA-Historie) — nur
                                                      # noch als letzter Fallback
                ):
                    p = os.path.join(self.ckpt_dir, candidate)
                    if os.path.exists(p):
                        ckpt_path = p
                        use_kernel = True
                        break

        if ckpt_path is None:
            # fp16 fallback
            for candidate in (
                "model_state_fp16_distilled_v2.pt",
                "model_state_fp16_distilled.pt",
                "model_state_fp16.pt",
            ):
                p = os.path.join(self.ckpt_dir, candidate)
                if os.path.exists(p):
                    ckpt_path = p
                    break
            else:
                ckpt_path = os.path.join(self.ckpt_dir, "model_state_fp16_distilled_v2.pt")

        # Per-checkpoint Sidecar (<ckpt>.json): ModelArgs-Overrides + optionaler
        # Tokenizer-Wechsel (z.B. Falcon3-10B: dim 3072/40 Layer/head_dim 256,
        # eigener BPE-Tokenizer statt Llama-3 tokenizer.model).
        sidecar_args = {}
        sidecar_path = ckpt_path.replace(".pt", ".json")
        if os.path.exists(sidecar_path):
            import json as _json
            with open(sidecar_path) as _sf:
                _sc = _json.load(_sf)
            sidecar_args = _sc.get("model_args", {})
            _tok = _sc.get("tokenizer_path")
            if _tok:
                # Relative Pfade gegen das Engine-Verzeichnis aufloesen
                # (portable Repos: tokenizer_falcon.json liegt neben engine.py)
                if not os.path.isabs(_tok):
                    _tok = os.path.join(_THIS_DIR, _tok)
                from tokenizer_hf import TokenizerHF
                self.tokenizer = TokenizerHF(_tok)
                self.vocab_size = self.tokenizer.n_words
                self.eos_id = self.tokenizer.eos_id
                self.bos_id = getattr(self.tokenizer, "bos_id", None)
                self.pad_id = _sc.get("pad_id",
                                      getattr(self.tokenizer, "pad_id", self.vocab_size - 1))
                print(f"[engine] Sidecar: Tokenizer -> {_tok}", flush=True)

        args = ModelArgs(use_kernel=use_kernel, vocab_size=self.vocab_size, **sidecar_args)
        self.args = args
        self.model = fast.Transformer(args)
        print(f"  use_kernel={use_kernel}, ckpt={os.path.basename(ckpt_path)}", flush=True)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        # CRITICAL: detect size mismatches BEFORE load. PyTorch's
        # load_state_dict with strict=False will SILENTLY keep the
        # incorrectly-sized checkpoint tensor (with strided memory)
        # and the model runs with random garbage. We were hitting this
        # when v2-int2 checkpoints had smaller hidden_dim in some
        # layers — load_state_dict would warn but not raise, and the
        # forward would produce nonsense.
        model_state = self.model.state_dict()
        mismatches = []
        for k, v in ckpt.items():
            if k in model_state and hasattr(v, "shape") and hasattr(model_state[k], "shape"):
                if v.shape != model_state[k].shape:
                    mismatches.append(
                        f"  {k}: ckpt={tuple(v.shape)} model={tuple(model_state[k].shape)}"
                    )
        if mismatches:
            # Allow MTP heads to differ (they're optional)
            non_mtp = [m for m in mismatches if "mtp" not in m]
            if non_mtp:
                sample = "\n".join(non_mtp[:5])
                more = f" (+{len(non_mtp) - 5} more)" if len(non_mtp) > 5 else ""
                raise RuntimeError(
                    f"Checkpoint {ckpt_path} has {len(non_mtp)} size mismatches:\n"
                    f"{sample}{more}\n\n"
                    f"This checkpoint is incompatible with the current model architecture. "
                    f"Likely causes:\n"
                    f"  - wrong hidden_dim / n_layers / n_kv in model.py ModelArgs\n"
                    f"  - checkpoint was trained on a smaller/slimmer model\n"
                    f"  - leftover from a previous training run\n"
                    f"Either train a compatible checkpoint or change ModelArgs to match."
                )
        # MTP heads may legitimately be missing (default-init in the new model)
        # or extra (newer checkpoint with MTP trained). Both are OK.
        result = self.model.load_state_dict(ckpt, strict=False)
        if result.missing_keys:
            unexpected = [k for k in result.missing_keys if "mtp" not in k]
            if unexpected:
                print(f"[engine] WARNING: non-MTP missing keys: {unexpected[:5]}")
        if result.unexpected_keys:
            unexpected = [k for k in result.unexpected_keys if "mtp" not in k]
            if unexpected:
                print(f"[engine] WARNING: non-MTP unexpected keys: {unexpected[:5]}")
        self.model._mtp_heads_ready = any("mtp" in k for k in ckpt.keys())
        if self.model._mtp_heads_ready:
            print(f"[engine] MTP heads loaded from checkpoint")
        else:
            print(f"[engine] MTP heads not in checkpoint (using default init) - run training to enable spec decode")

        # OUR OWN sparse kernel: remap checkpoint .weight -> .weight_packed
        # (BitLinearSparse stores packed int8 in weight_packed; checkpoints use .weight).
        if self.mode == "sparse":
            from repack_ternary import pack_int2_ms
            n_tern = 0
            for m in self.model.modules():
                if hasattr(m, "weight_packed") and hasattr(m, "weight"):
                    if m.weight_packed.data.abs().sum().item() == 0 and m.weight.data.abs().sum().item() > 0:
                        w_int = m.weight.data.float().sign().to(torch.int8)
                        m.weight_packed.data.copy_(pack_int2_ms(w_int))
                        m._sparse = None
                        m.build_sparse()
                        n_tern += 1
            print(f"[engine] sparse: packed {n_tern} layers for OUR kernel", flush=True)

        # OUR OWN fused kernel (kein MS-Code): kmajor Repack ALLER BitLinear
        # (wqkv/wo/w13/w2) + fused Pfade fuer Decode (M=1) UND Prefill (M>1).
        # Muss VOR der Graph-Capture passieren (Repack + Scratch allozieren
        # permanente Tensoren). Kill-Switch: BITNET_FUSED_FFN=0.
        if self.mode == "int2" and os.environ.get("BITNET_FUSED_FFN", "1") == "1":
            # Layout-Override aus dem Checkpoint (_layout_ms: 1=MS, 0=naive),
            # gesetzt von repack_jarvis.py — sicherer als die Dichte-Heuristik.
            _layout_override = None
            if "_layout_ms" in ckpt:
                _layout_override = "ms" if int(ckpt["_layout_ms"].item()) == 1 else "naive"
            n_fused = fast.prepare_fused_ffn(self.model, max_m=self.prompt_length,
                                             layout=_layout_override)
            if n_fused:
                print(f"[engine] fused FFN+Attention aktiv auf {n_fused} Layern "
                      f"(eigener Kernel, max_m={self.prompt_length})", flush=True)
            else:
                print(f"[engine] fused FFN nicht verfuegbar — Standard-Pfad", flush=True)
            # VRAM-Diät (grosse Checkpoints wie Falcon-10B auf 8GB): die
            # Original-Packed-Weights (int8, out×in/4) werden nach dem
            # kmajor-Repack im Forward NIE mehr benutzt (Decode+Prefill laufen
            # ueber _km_weight; DLL-Pfad ist MS-frei/tot; _hoist_quant ist
            # immer False). Ebenso die bf16-lm_head nach dem int8-Pack
            # (forward_with_attn_bias nutzt dann _lm_head_i8_w).
            # Kill-Switch: BITNET_VRAM_DIET=0 (A/B-Tests).
            if os.environ.get("BITNET_VRAM_DIET", "1") == "1":
                _freed = 0
                for m in self.model.modules():
                    if isinstance(m, fast.BitLinearKernel) and getattr(m, "_km_weight", None) is not None:
                        _freed += m.weight.data.numel()
                        m.weight.data = torch.empty(0, dtype=torch.int8, device="cuda")
                if getattr(self.model, "_lm_head_i8_w", None) is not None:
                    _freed += self.model.output.weight.data.numel() * 2  # bf16
                    self.model.output.weight.data = torch.empty(0, dtype=torch.bfloat16, device="cuda")
                if _freed:
                    torch.cuda.empty_cache()
                    print(f"[engine] VRAM-Diaet: {_freed/1e9:.2f} GB Originalgewichte freigegeben", flush=True)

        torch.cuda.synchronize()
        print(f"[engine] Loaded from {ckpt_path} in {time.time()-t0:.2f}s "
              f"(dim={args.dim}, n_layers={args.n_layers}, n_heads={args.n_heads}, "
              f"n_kv={args.n_kv_heads}, vocab={args.vocab_size}, mode={self.mode})")

    def _setup_buffers(self):
        """Pre-allocate static buffers used by both prefill and decode graphs."""
        args = self.args
        device = "cuda"
        dtype = torch.bfloat16

        # KV cache: (1, max_seq, n_kv_heads, n_per_kv, head_dim)
        # n_per_kv=4 because GQA: 20 query heads / 5 kv_heads = 4 query heads per kv group.
        # _pure_rope_padded writes to ALL n_per_kv slots (broadcast from the single
        # kv head). This is equivalent to Microsoft's .expand() stride-0 approach
        # but uses a contiguous tensor to avoid expand-view in-place write issues.
        head_dim = args.dim // args.n_heads
        n_per_kv = args.n_heads // args.n_kv_heads
        cache_shape = (1, self.max_seq, args.n_kv_heads, n_per_kv, head_dim)
        self.cache = []
        for _ in range(args.n_layers):
            ck = torch.zeros(cache_shape, device=device, dtype=dtype)
            cv = torch.zeros(cache_shape, device=device, dtype=dtype)
            self.cache.append((ck, cv))

        # Per-layer mask buffers.
        # FIX (2026-07-14): MUST be a FLOAT additive mask, NOT bool.
        # SDPA (`F.scaled_dot_product_attention`) does NOT honor a bool
        # attn_mask of shape (1,1,1,max_seq) when q has shape (1,H,1,hd) —
        # it silently attends into the zero-padded [kv_len:max_seq) region of
        # the KV cache, producing garbage decode output ("Parisade...").
        # A FLOAT additive mask (0.0 = attend, -inf = mask out) is honored
        # correctly (verified: float-mask vs slice-path diff = 0.0; bool-mask
        # vs slice-path diff = 2.4). Same max_seq shape -> still CUDA-graph-safe
        # (only the VALUES change between replays via fill_/index writes).
        # dtype MUST be bfloat16 (match q/k/v compute dtype) — SDPA requires
        # the bias dtype == query dtype, else "invalid dtype for bias".
        # SHARED decode mask: all layers reference the SAME tensor so we
        # only need ONE fill_ call per decode step instead of 30.
        shared_decode_mask = torch.zeros(
            1, 1, 1, self.max_seq, dtype=torch.bfloat16, device=device,
        )
        for layer in self.model.layers:
            layer.attention._decode_mask = shared_decode_mask

        # Multi-position decode: tensor-based start_pos + arange buffer.
        # These let the captured graph read the CURRENT write position at
        # replay time (instead of baking a Python int into the graph at
        # capture time). Without this, every decode step writes to the same
        # cache slot and overwrites prior decode tokens (garbage output
        # after step 0). See model._pure_rope_padded_dynamic for the
        # tensor-based RoPE that consumes these.
        # _start_pos_tensor is initialized to prompt_length in
        # _capture_graphs_make_callables; here we just allocate.
        # SHARED across all layers (same pattern as shared_decode_mask):
        # all layers attend the same position, so ONE fill_() per decode
        # step updates the whole model (instead of 30 separate fills).
        shared_start_pos = torch.zeros(1, dtype=torch.int64, device=device)
        for layer in self.model.layers:
            layer.attention._start_pos_tensor = shared_start_pos
            layer.attention._pos_arange = torch.arange(
                self.max_seq, dtype=torch.int64, device=device,
            )

        # Static input tensors (reused across replays)
        # Prefill: (prompt_length,) int32
        self._prefill_input = torch.zeros(self.prompt_length, dtype=torch.int32, device=device)
        # Decode: (1,) int32
        self._decode_input = torch.zeros(1, dtype=torch.int32, device=device)

        # Output buffers
        self._prefill_output = None  # (prompt_length, vocab_size) float32, allocated during capture
        self._decode_output = None   # (1, vocab_size) float32, allocated during capture

        # Sampler output: GPU-resident to avoid .item() syncs
        self._next_token = torch.zeros(1, dtype=torch.int32, device=device)

    def _capture_graphs_make_callables(self):
        """Capture decode CUDA graph via torch.cuda.make_graphed_callables.

        This is the verified-working path (Subagent 1: 100 TPS on RTX 3070).
        It uses a tiny ``_DecoderAdapter`` wrapper so the captured function
        takes only Tensor arguments (the ``AttnBias`` is bound at adapter
        construction time as a Python-side closure — never touched during
        graph replay).

        Why this works while the manual ``torch.cuda.CUDAGraph`` capture
        sometimes fails: ``make_graphed_callables`` runs its own warmup
        inside ``torch.autograd.grad`` machinery, which properly handles
        the ``BitLinear._check_ternary`` lazy init. Our manual capture
        path was crashing because the lazy-init check ran *during* the
        graph capture (a ``.float().mean() > 0.9`` Python control-flow op
        that crosses the stream-capture boundary).
        """
        import types
        from torch.cuda import make_graphed_callables

        # Monkey-patch the model.Attention.forward to be graph-safe
        # (uses self.start_pos as a Python int + skips .tolist() calls).
        # The top-level `_graph_safe_attention_forward` defined above is
        # already monkey-patched onto Attention at engine-import time
        # (see line ~113), so we don't need to re-define it here. We
        # just RE-APPLY the monkey-patch from this scope (harmless no-op
        # for graph capture), then set per-layer state.
        from model import _pure_rope_padded

        for layer in self.model.layers:
            # The top-level _graph_safe_attention_forward (line ~59) is the
            # one to use — it has the dim()-based seq_len fallback that the
            # model's own forward uses. Re-bind it for safety in case
            # anything earlier in the session reset it.
            layer.attention.forward = _graph_safe_attention_forward.__get__(
                layer.attention, type(layer.attention)
            )

        # Pre-allocate static buffers
        # CRITICAL: for make_graphed_callables, `static_input` must be a LEAF
        # tensor. The previous code copied the live next_token into a buffer
        # inside the adapter — that's an intermediate-tensor in-place write
        # which breaks autograd (PyTorch #163048, SO #78855421) and crashes
        # with "One of the differentiated Tensors appears to not have been
        # used in the graph". The fix: pass the token directly through the
        # adapter, and update it BETWEEN replays via host-side copy_.
        device = next(self.model.parameters()).device
        self._prefill_input = torch.zeros(self.prompt_length, dtype=torch.int32, device=device)
        self._decode_input = torch.zeros(1, dtype=torch.int32, device=device)
        self._next_token = torch.zeros(1, dtype=torch.int32, device=device)

        # Force all BitLinears to non-ternary so _check_ternary is a no-op
        # during the capture (the check uses .float().mean() which is a
        # stream-crossing op that fails in graph capture).
        for m in self.model.modules():
            if type(m).__name__ == 'BitLinear':
                m._ternary_checked = True
                m._is_ternary = False

        # ---- DECODE GRAPH via make_graphed_callables ----
        # FIX (2026-07-14): the adapter takes ONLY the token tensor; we
        # never copy_ into a static buffer inside the captured function.
        # The leaf-tensor relationship is preserved end-to-end, so
        # make_graphed_callables' internal `torch.autograd.grad(...)` call
        # during warmup succeeds (it was failing with "differentiated Tensor
        # not in graph" before this fix).
        decode_pos = self.prompt_length
        for layer in self.model.layers:
            layer.attention.start_pos = decode_pos  # legacy Python int (prefill path)
            layer.attention._captured_kv_seqlen = decode_pos + 1
            # Initialize the TENSOR-based start_pos for the dynamic RoPE.
            # This value is read by the captured graph on every replay; the
            # engine updates it via `fill_(new_pos)` between replays in
            # generate() so the cache write position advances per step.
            layer.attention._start_pos_tensor.fill_(decode_pos)
            # CRITICAL: pre-allocate + initialize the bool attention mask so
            # the captured graph sees the FULL cache (max_seq positions)
            # and uses the mask to select which positions attend. The mask
            # is updated externally between replays (in generate()) to
            # enable multi-position decode with a SINGLE captured graph.
            #
            # SDPA convention: True=mask OUT, False=attend. So we zero
            # the mask first (False=attend everywhere) — but then SDPA
            # attends to UNINITIALIZED cache, which produces garbage. We
            # need: False for the valid KV range, True for the rest.
            layer.attention._decode_mask.fill_(float("-inf"))  # mask everything out
            layer.attention._decode_mask[..., : decode_pos + 1] = 0.0  # allow valid (attend)

        cache = self.cache

        class _DecoderAdapter(torch.nn.Module):
            """Adapter for make_graphed_callables — pure-Tensor forward.

            Pattern from `pytorch-cuda-graph-inference` skill (Subagent 1
            verified 100 TPS on RTX 3070 with this exact shape):
                - model + cache closed over as Python attrs
                - forward(token) flows the leaf token through directly
                - NO .copy_() into a static buffer

            The 2nd input `mask` is the (1,1,1,max_seq) float additive
            attention mask. It is passed as a graph INPUT (not read from the
            module attribute) so the captured graph reads its CURRENT value
            at replay time — otherwise make_graphed_callables freezes the
            mask as a constant at capture and per-step mask updates are
            ignored (garbage decode output). The graph-safe Attention.forward
            uses attn_bias as the decode mask.
            """
            def __init__(self, model, cache):
                super().__init__()
                self.model = model
                self.cache = cache

            def forward(self, token, mask):
                # tok_embeddings -> layers (graph-safe Attention.forward uses
                # attn_bias=mask as the decode attention mask) -> norm -> output.
                # Output shape: (seq_q, vocab) for unbatched decode.
                return self.model.forward_with_attn_bias(token, mask, self.cache)

        decode_adapter = _DecoderAdapter(self.model, cache)

        # Warmup on side stream under no_grad() — NOT inference_mode().
        # make_graphed_callables internally calls torch.autograd.grad() to
        # infer input gradients during its own warmup; inference_mode
        # tensors cannot participate in autograd graphs (see Skill Pitfall
        # #1: "use no_grad(), not inference_mode()").
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(2):
                _ = decode_adapter(self._decode_input, self._get_decode_mask())
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Capture. NOTE: sample_args= is KEYWORD-only — positional form
        # (adapter, (static_input,)) is a TypeError. We pass shape (1,)
        # to match the adapter's expected token layout (Subagent recipe).
        self._decode_graph_callable = make_graphed_callables(
            decode_adapter,
            sample_args=(self._decode_input, self._get_decode_mask()),  # (token, mask)
        )
        print(f"[engine] Decode graph captured (make_graphed_callables)")

    def _capture_graphs(self):
        """Capture prefill and decode CUDA graphs."""
        from xformers.ops.fmha.attn_bias import (
            BlockDiagonalCausalWithOffsetPaddedKeysMask as AttnBias,
        )

        # ----- PREFILL GRAPH -----
        print("[engine] Capturing prefill graph...")

        # Reset start_pos
        for layer in self.model.layers:
            layer.attention.start_pos = 0

        # Build prefill bias
        prefill_bias = AttnBias.from_seqlens(
            q_seqlen=[self.prompt_length],
            kv_seqlen=[self.prompt_length],
            kv_padding=self.max_seq,
        )
        prefill_bias.q_seqinfo.to("cuda")
        prefill_bias.k_seqinfo.to("cuda")

        # Warmup
        with torch.inference_mode():
            for _ in range(2):
                _ = self.model.forward_with_attn_bias(
                    self._prefill_input, prefill_bias, self.cache,
                )
        torch.cuda.synchronize()

        # Capture
        self._prefill_graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._prefill_graph):
            self._prefill_output = self.model.forward_with_attn_bias(
                self._prefill_input, prefill_bias, self.cache,
            )
        print(f"[engine] Prefill graph captured ({len(self._prefill_graph.pool())} allocs)")

        # ----- DECODE GRAPH -----
        print("[engine] Capturing decode graph...")

        # Set start_pos for first decode (we'll be at start_pos = prompt_length - 1
        # if we want the first decoded token to be at position prompt_length).
        # Actually, the convention is: prefill writes to cache[0:prompt_length],
        # decode takes 1 token, writes to cache[prompt_length], and reads [0:prompt_length+1].
        # So decode.start_pos = prompt_length (the WRITE position), and mask is
        # [True]*prompt_length+1.
        for layer in self.model.layers:
            layer.attention.start_pos = self.prompt_length
            # First decode: attend to [0, prompt_length+1) = prompt_length+1 positions
            # FIX: float additive mask (0.0 attend, -inf mask out) — bool masks
            # are NOT honored by SDPA in this shape (see _setup_buffers note).
            layer.attention._decode_mask.fill_(float("-inf"))
            layer.attention._decode_mask[..., : self.prompt_length + 1] = 0.0

        decode_bias = AttnBias.from_seqlens(
            q_seqlen=[1],
            kv_seqlen=[self.prompt_length + 1],  # initial: prompt + 1 new token
            kv_padding=self.max_seq,
        )
        decode_bias.q_seqinfo.to("cuda")
        decode_bias.k_seqinfo.to("cuda")

        # Warmup
        with torch.inference_mode():
            for _ in range(2):
                _ = self.model.forward_with_attn_bias(
                    self._decode_input, decode_bias, self.cache,
                )
        torch.cuda.synchronize()

        # Capture
        self._decode_graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._decode_graph):
            self._decode_output = self.model.forward_with_attn_bias(
                self._decode_input, decode_bias, self.cache,
            )
        print(f"[engine] Decode graph captured ({len(self._decode_graph.pool())} allocs)")

    # ============================================================
    # Per-position decode graph capture
    # ============================================================
    # The single-graph path above captures ONE graph and reuses it for
    # every decode position by updating a bool ``_decode_mask`` between
    # replays. That mask-broadcast is a host-side tensor write + a kernel
    # launch that the SDPA backend re-reads every step. On RTX 3070 it
    # costs ~1ms per step, which caps decode throughput near 50 TPS.
    #
    # The per-position path below allocates ONE graph per position
    # [prompt_length, prompt_length+gen_length). Each graph bakes its
    # own ``start_pos`` and ``_captured_kv_seqlen`` into the captured
    # kernels, so the decode loop becomes a pure ``graph.replay()`` —
    # no mask update, no host-side per-step work besides the sampler
    # argmax. Trade-off: N copies of the capture pool (≈3 MiB each on
    # RTX 3070), so 128 graphs ≈ 380 MiB extra VRAM.
    #
    # Pool strategy is the gotcha: capturing N graphs in a loop with the
    # default per-graph pool races for allocator memory and corrupts
    # later captures (Skill Bug #6). The 6-strategy harness
    # ``tests/test_pool_strategies_decode.py`` decides which strategy
    # works on this host; we accept an explicit ``pool_strategy`` arg or
    # pick the safe default (B: shared pool, the most common fix).
    def _capture_graphs_per_position(self, prompt_length, gen_length,
                                     pool_strategy="shared"):
        """Capture one CUDA graph per decode position.

        Args:
            prompt_length: prefill sequence length (also the starting
                decode position).
            gen_length: number of decode steps; the engine will capture
                graphs for positions [prompt_length, prompt_length+gen_length).
            pool_strategy: one of the 6 strategies from Skill Bug #6:
                "default" / "shared" / "two_pool" / "unique" / "shared_warm"
                / "reset_pool". "shared" is the typical winner.
        """
        from xformers.ops.fmha.attn_bias import (
            BlockDiagonalCausalWithOffsetPaddedKeysMask as AttnBias,
        )

        # Cap request size from config (safety valve — don't allocate 32k
        # graphs by accident).
        max_n = getattr(_cfg.engine, "per_position_graphs_max", 512)
        if gen_length > max_n:
            print(
                f"[engine] WARNING: gen_length={gen_length} exceeds "
                f"per_position_graphs_max={max_n}; clamping to {max_n}."
            )
            gen_length = max_n

        # Force BitLinear ternary-checked flag (same fix as
        # _capture_graphs_make_callables — lazy _check_ternary would
        # trigger a stream-crossing sync mid-capture).
        for m in self.model.modules():
            if type(m).__name__ == 'BitLinear':
                m._ternary_checked = True
                m._is_ternary = False

        # Decode input/output buffers — one slot per position. Each graph
        # reads/writes its OWN slot, so replays never collide (unlike the
        # single-graph path where ALL replays share _decode_input). The
        # cost is N copies of the (1, vocab) logits tensor.
        device = next(self.model.parameters()).device
        dtype_int = torch.int32
        dtype_logits = torch.float32
        self._decode_input = torch.zeros(1, dtype=dtype_int, device=device)
        self._decode_static_inputs = []
        self._decode_static_outputs = []
        self._decode_graphs = []

        # ----- Pool strategy selection (Skill Bug #6) -----
        pool = None
        pool_a = pool_b = None
        warm_graph = None
        if pool_strategy == "default":
            pass  # no pool, no warmup
        elif pool_strategy == "shared":
            pool = torch.cuda.graph_pool_handle()
        elif pool_strategy == "two_pool":
            pool_a = torch.cuda.graph_pool_handle()
            pool_b = torch.cuda.graph_pool_handle()
        elif pool_strategy == "unique":
            pool = torch.cuda.graph_pool_handle()  # reassigned per iter
        elif pool_strategy == "shared_warm":
            pool = torch.cuda.graph_pool_handle()
            # Warm up the pool with a throwaway graph before the real loop.
            warm_graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(warm_graph, pool=pool):
                # Eager-warmup run on the SAME inputs as a decode step.
                warm_in = torch.zeros(1, dtype=dtype_int, device=device)
                warm_ab = AttnBias.from_seqlens(
                    q_seqlen=[1], kv_seqlen=[prompt_length + 1],
                    kv_padding=self.max_seq,
                )
                warm_ab.q_seqinfo.to("cuda"); warm_ab.k_seqinfo.to("cuda")
                _ = self.model.forward_with_attn_bias(warm_in, warm_ab, self.cache)
            for _ in range(2):
                warm_graph.replay()
            torch.cuda.synchronize()
        elif pool_strategy == "reset_pool":
            if hasattr(torch.cuda, "graphs") and hasattr(
                torch.cuda.graphs, "reset_pool"
            ):
                torch.cuda.graphs.reset_pool()
            pool = torch.cuda.graph_pool_handle()
        else:
            raise ValueError(f"unknown pool_strategy={pool_strategy!r}")

        print(
            f"[engine] Capturing {gen_length} per-position decode graphs "
            f"(pool_strategy={pool_strategy!r})..."
        )

        try:
            for i in range(gen_length):
                pos = prompt_length + i

                # Per-position static input (one per graph — see header).
                static_in = torch.zeros(1, dtype=dtype_int, device=device)
                self._decode_static_inputs.append(static_in)

                # Per-layer state for this position.
                for layer in self.model.layers:
                    layer.attention.start_pos = pos
                    layer.attention._captured_kv_seqlen = pos + 1
                    # Pre-allocate mask anyway — single-graph path shares
                    # this, so keep it populated to be safe. Per-position
                    # replays never read it (the captured graph uses
                    # cache slicing via _captured_kv_seqlen), so it's
                    # just defensive bookkeeping.
                    if not hasattr(layer.attention, "_decode_mask") or \
                            layer.attention._decode_mask is None:
                        layer.attention._decode_mask = torch.zeros(
                            1, 1, 1, self.max_seq,
                            dtype=torch.bfloat16, device=device,
                        )

                ab = AttnBias.from_seqlens(
                    q_seqlen=[1],
                    kv_seqlen=[pos + 1],
                    kv_padding=self.max_seq,
                )
                ab.q_seqinfo.to("cuda")
                ab.k_seqinfo.to("cuda")

                # Side-stream warmup (Skill recommends this for capture
                # correctness — any allocations the kernels want are
                # routed through the pool during warmup, not during the
                # capture itself).
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s), torch.inference_mode():
                    for _ in range(2):
                        _ = self.model.forward_with_attn_bias(
                            static_in, ab, self.cache,
                        )
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()

                # Choose this iteration's pool (varies by strategy).
                iter_pool = None
                if pool_strategy == "default":
                    iter_pool = None
                elif pool_strategy == "shared":
                    iter_pool = pool
                elif pool_strategy == "two_pool":
                    iter_pool = pool_a if (i % 2 == 0) else pool_b
                elif pool_strategy == "unique":
                    iter_pool = torch.cuda.graph_pool_handle()
                elif pool_strategy in ("shared_warm", "reset_pool"):
                    iter_pool = pool
                    if pool_strategy == "reset_pool" and i > 0:
                        # Reset between captures (nuclear option).
                        if hasattr(torch.cuda, "graphs") and hasattr(
                            torch.cuda.graphs, "reset_pool"
                        ):
                            torch.cuda.graphs.reset_pool()
                        iter_pool = torch.cuda.graph_pool_handle()

                # Capture.
                g = torch.cuda.CUDAGraph()
                with torch.inference_mode(), torch.cuda.graph(g, pool=iter_pool):
                    out_logits = self.model.forward_with_attn_bias(
                        static_in, ab, self.cache,
                    )
                    self._decode_static_outputs.append(out_logits)
                self._decode_graphs.append(g)

                if (i + 1) % 16 == 0 or i == gen_length - 1:
                    print(
                        f"  [engine]   captured {i + 1}/{gen_length} "
                        f"graphs (last pos={pos}, "
                        f"peak_mem={torch.cuda.max_memory_reserved() / 1e9:.2f} GiB)"
                    )

        except Exception as e:
            print(
                f"[engine] _capture_graphs_per_position FAILED "
                f"({type(e).__name__}: {str(e)[:200]}), "
                f"falling back to eager decode."
            )
            # Recovery sequence (see Skill Bug #6 + Bug #7 fix notes):
            # a failed capture leaves the stream poisoned; without
            # these calls, every subsequent op crashes.
            for fn in (
                lambda: torch.cuda.synchronize(),
                lambda: torch.cuda.empty_cache(),
                (lambda: torch.cuda.graphs.reset_pool())
                if hasattr(torch.cuda, "graphs")
                and hasattr(torch.cuda.graphs, "reset_pool")
                else (lambda: None),
            ):
                try:
                    fn()
                except Exception:
                    pass
            self._decode_graphs = []
            self._decode_static_inputs = []
            self._decode_static_outputs = []
            raise

        n_ok = len(self._decode_graphs)
        print(
            f"[engine] Per-position decode graphs captured: "
            f"{n_ok}/{gen_length} (peak_mem={torch.cuda.max_memory_reserved() / 1e9:.2f} GiB)"
        )

    def reset(self):
        """Clear KV cache and reset state. Call before each new generation.

        Crash-safe: a previous failed CUDA-graph capture can leave the
        stream in cudaErrorStreamCaptureInvalidated. Synchronize first
        to drain pending work, then verify the stream is usable before
        zeroing the cache.
        """
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        for ck, cv in self.cache:
            try:
                ck.zero_()
                cv.zero_()
            except Exception:
                # Stream still poisoned — reset is futile, will raise
                # on the next forward call. Caller can choose to retry
                # without graphs.
                break
        for layer in self.model.layers:
            layer.attention.start_pos = 0
            layer.attention._captured_kv_seqlen = 0
            # Reset the dynamic (tensor-based) start_pos too so the next
            # generate() starts writing at prompt_length (the engine
            # _capture_graphs_make_callables initial value).
            if hasattr(layer.attention, "_start_pos_tensor"):
                layer.attention._start_pos_tensor.fill_(0)
        torch.cuda.synchronize()

    def _get_decode_mask(self):
        """Return the per-layer decode mask for the make_graphed_callables
        replay. All layers share an identical mask (updated in-place each
        decode step in generate()), so return layer 0's. Passing this as the
        2nd graph input lets the captured graph read the LIVE mask at replay
        time instead of a frozen capture-time constant.

        The mask is a FLOAT additive bias (0.0 = attend, -inf = mask out),
        bf16 (== query dtype). See _graph_safe_attention_forward.
        """
        return self.model.layers[0].attention._decode_mask

    def _eager_decode_step(self, current_pos, prompt_len):
        """Single eager (no-graph) decode step.

        Used when:
          - cuda_graphs_enabled is False (no graphs captured)
          - The current step is beyond the captured graph range
          - The prompt length doesn't match the captured graph's prompt_length

        Returns the logits tensor (unbatched shape — matches what the
        captured-graph branches return).
        """
        # Copy next_token into the shared _decode_input slot (safe here:
        # we don't go through make_graphed_callables, so the leaf-tensor
        # issue doesn't apply).
        self._decode_input.copy_(self._next_token)
        from xformers.ops.fmha.attn_bias import (
            BlockDiagonalCausalWithOffsetPaddedKeysMask as AttnBias,
        )
        decode_bias = AttnBias.from_seqlens(
            q_seqlen=[1],
            kv_seqlen=[current_pos + 1],
            kv_padding=self.max_seq,
        )
        decode_bias.q_seqinfo.to("cuda")
        decode_bias.k_seqinfo.to("cuda")
        return self.model.forward_with_attn_bias(
            self._decode_input, decode_bias, self.cache,
        )

    def _sample_argmax(self, logits):
        """Argmax sampling. logits: (1, vocab_size) GPU tensor. Returns int on GPU.
        Handles both 2D (1, vocab) and 3D (1, 1, vocab) logits shapes.
        """
        idx = logits.argmax(dim=-1)
        # Flatten to 1D so we can copy into _next_token (shape (1,))
        idx = idx.reshape(-1) if idx.dim() > 1 else idx
        # Pad or trim to (1,) — should always be size 1 in decode
        if idx.numel() >= 1:
            self._next_token.copy_(idx[:1].to(dtype=torch.int32))
        return self._next_token

    def _sample_topp(self, logits, temperature=0.8, top_p=0.95):
        """Top-p (nucleus) sampling on GPU. Returns int on GPU.

        Defense-in-depth: if the resulting distribution is empty or
        degenerate (e.g. logits all NaN), fall back to argmax. Without
        this, torch.multinomial triggers a CUDA device-side assert when
        the first probability is zero.
        """
        if temperature <= 0:
            return self._sample_argmax(logits)
        # Apply temperature
        probs = F.softmax(logits / temperature, dim=-1)
        # Sort descending
        sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
        cum = sorted_probs.cumsum(dim=-1)
        # Mask tokens where cum > top_p
        keep = cum <= top_p
        keep[..., 0] = True  # always keep at least one
        # Zero out filtered tokens
        sorted_probs = sorted_probs * keep
        # Defense: if the total mass is zero or non-finite, fall back.
        total = sorted_probs.sum(dim=-1, keepdim=True)
        if not torch.isfinite(total) or (total <= 0).any():
            return self._sample_argmax(logits)
        sorted_probs = sorted_probs / total.clamp(min=1e-9)
        # Sample from the filtered distribution
        # Defense: if still no mass, fall back.
        if (sorted_probs[..., 0] <= 0).any():
            return self._sample_argmax(logits)
        sampled = torch.multinomial(sorted_probs, num_samples=1)
        # Map back to original vocab IDs
        next_id = sorted_idx.gather(-1, sampled)
        self._next_token.copy_(next_id.to(dtype=torch.int32).reshape(1))
        return self._next_token

    def _sample(self, logits, use_sampling=True, temperature=0.8, top_p=0.95):
        # Greedy / temperature near 0: always use argmax, regardless of
        # the use_sampling flag. Dividing logits by a near-zero temperature
        # makes softmax overflow → NaN → multinomial CUDA assert.
        if not use_sampling or temperature < 0.05:
            return self._sample_argmax(logits)
        return self._sample_topp(logits, temperature, top_p)

    @torch.inference_mode()
    def generate(self, prompt_text, max_new_tokens=None, use_sampling=True, temperature=0.8, top_p=0.95):
        """Generate tokens from a text prompt.

        Returns: dict with tokens, timing, TPS.

        Prompt-length handling for CUDA-Graph reuse:
          - When the captured decode graph is available (`_decode_graph_callable`
            is set) AND the user is on the make_graphed_callables path, we
            pad short prompts to exactly `prompt_length` using `self.pad_id`
            (= `<|reserved_special_token_0|>` for Llama-3 / BitNet Tiktoken;
            see Skill "Padding Tokens (NOT EOS)" — id 0 is "!" in Tiktoken
            so it must NOT be used). Padding is needed because the captured
            graph's first decode step expects the cache to be filled at
            positions [0, prompt_length). The prefill attention is computed
            with `is_causal=True`, so the pad tokens at the tail of the
            prompt contribute zero useful signal but they don't break the
            prefill because the causal mask is consistent.
          - When `_decode_graph_callable` is None (eager fallback) we keep
            the legacy dynamic prompt length — no padding.
          - When the user explicitly passes a prompt longer than
            `prompt_length`, we truncate (the graph can't handle it).
        """
        if max_new_tokens is None:
            max_new_tokens = self.gen_length
        max_new_tokens = min(max_new_tokens, self.gen_length)

        # Reset state
        self.reset()

        # Tokenize. Use pad_id from tokenizer (NOT id 0 — see Skill).
        # Akzeptiert Text ODER fertige Token-Listen (z.B. Chat-Template).
        if isinstance(prompt_text, str):
            raw_tokens = self.tokenizer.encode(prompt_text, bos=True, eos=False)
        else:
            raw_tokens = [int(t) for t in prompt_text]
        prompt_len = len(raw_tokens)

        # Determine whether we'll use the captured graph (requires fixed
        # prompt length). The graph path is taken when EITHER a single captured
        # callable or per-position graphs are available.
        will_use_graph = (
            getattr(self, "_decode_graph_callable", None) is not None
            or (
                getattr(self, "_decode_graphs", None) is not None
                and len(self._decode_graphs) > 0
            )
        )

        if will_use_graph and prompt_len > self.prompt_length:
            # Truncate (keep BOS + first prompt_length-1 tokens).
            raw_tokens = raw_tokens[:self.prompt_length]
            prompt_len = self.prompt_length
        elif will_use_graph and prompt_len < self.prompt_length:
            # FRONT-pad with pad_id. Real content lives at the END of the
            # sequence so position self.prompt_length-1 sees the actual
            # last prompt token with full causal attention over all prior
            # positions (pads included — they carry no semantic info but
            # the attention pattern is well-defined).
            pad_count = self.prompt_length - prompt_len
            raw_tokens = [self.pad_id] * pad_count + raw_tokens
            prompt_len = self.prompt_length

        # Build input tensor (dynamic, not fixed prompt_length)
        prefill_input = torch.tensor(raw_tokens, dtype=torch.int32, device="cuda").unsqueeze(0)

        # Build prefill attn bias with ACTUAL prompt length
        from xformers.ops.fmha.attn_bias import (
            BlockDiagonalCausalWithOffsetPaddedKeysMask as AttnBias,
        )
        prefill_bias = AttnBias.from_seqlens(
            q_seqlen=[prompt_len],
            kv_seqlen=[prompt_len],
            kv_padding=self.max_seq,
        )
        prefill_bias.q_seqinfo.to("cuda")
        prefill_bias.k_seqinfo.to("cuda")

        # ----- PREFILL -----
        torch.cuda.synchronize()
        t0 = time.time()
        # Always use eager path (CUDA-Graph needs fixed shapes)
        for layer in self.model.layers:
            layer.attention.start_pos = 0
        prefill_output = self.model.forward_with_attn_bias(
            prefill_input, prefill_bias, self.cache,
        )
        torch.cuda.synchronize()
        prefill_time = time.time() - t0

        # Sample first token from last prefill position
        if prefill_output.dim() == 3:
            last_logits = prefill_output[:, -1, :]
        else:
            last_logits = prefill_output[-1:, :]
        next_token = self._sample(last_logits, use_sampling, temperature, top_p)
        generated = [int(self._next_token.item())]

        if generated[0] == self.eos_id:
            decode_time = 0.0
            decode_tokens = 0
        else:
            # ----- DECODE LOOP -----
            # Three paths:
            #  (a) make_graphed_callables path (preferred — 100 TPS verified
            #      on RTX 3070 with INT2 weights, ~4× with fp16 weights):
            #      prefill stays eager (variable prompt length), then for
            #      decode we pass self._next_token DIRECTLY into the captured
            #      callable (no .copy_ into a separate buffer — that breaks
            #      autograd, see PyTorch #163048 + Skill Pitfall #3).
            #  (b) legacy manual torch.cuda.CUDAGraph path: pre-decode graphs.
            #  (c) eager fallback.
            torch.cuda.synchronize()
            t0 = time.time()

            use_make_callables = (
                getattr(self, "_decode_graph_callable", None) is not None
                and prompt_len == self.prompt_length  # graph baked for that length
            )
            # Per-position path: requires that the engine captured N graphs
            # and the current decode position maps to one of them.
            per_position_graphs = getattr(self, "_decode_graphs", None)
            use_per_position = (
                per_position_graphs is not None
                and len(per_position_graphs) > 0
                and prompt_len == self.prompt_length
            )

            for step in range(max_new_tokens - 1):
                # FAST DECODE LOOP — bypasses Python per-layer overhead.
                current_pos = prompt_len + step
                if use_per_position and step < len(per_position_graphs):
                    # GRAPH PATH: one copy + one replay + one sample per token.
                    # CRITICAL: advance the TENSOR-based start_pos before each
                    # replay — the captured graphs read it at REPLAY time for
                    # RoPE position + KV cache write slot (via index ops).
                    # Without this, every replay decodes at position 0: new
                    # K/V always overwrite cache slot 0 and the KV history is
                    # destroyed (degenerate looping output). The tensor is
                    # shared across all layers (one fill_ updates everything).
                    self.model.layers[0].attention._start_pos_tensor.fill_(current_pos)
                    # Update shared decode mask (single CUDA op).
                    first_mask = getattr(self.model.layers[0].attention, "_decode_mask", None)
                    if first_mask is not None and current_pos < first_mask.shape[-1]:
                        first_mask[..., current_pos] = 0.0
                    # Feed next token into captured graph.
                    self._decode_static_inputs[step].copy_(self._next_token)
                    per_position_graphs[step].replay()
                    decode_output = self._decode_static_outputs[step]
                elif use_make_callables:
                    # Same reason as above: the single captured graph reads
                    # the shared start_pos tensor at replay time.
                    self.model.layers[0].attention._start_pos_tensor.fill_(current_pos)
                    decode_output = self._decode_graph_callable(self._next_token, self._get_decode_mask())
                else:
                    # SLOW PATH: eager decode (also used when prompt length doesn't match).
                    for layer in self.model.layers:
                        layer.attention.start_pos = current_pos
                        layer.attention._captured_kv_seqlen = current_pos + 1
                        if hasattr(layer.attention, "_start_pos_tensor"):
                            layer.attention._start_pos_tensor.fill_(current_pos)
                        m = getattr(layer.attention, "_decode_mask", None)
                        if m is not None and current_pos < m.shape[-1]:
                            m[..., current_pos] = 0.0
                    decode_output = self._eager_decode_step(current_pos, prompt_len)

                # Sample next token (GPU-only).
                self._sample(decode_output, use_sampling, temperature, top_p)
                generated.append(self._next_token.clone())
                if (self._next_token == self.eos_id).any():
                    break

            torch.cuda.synchronize()
            decode_time = time.time() - t0
            # Convert all GPU tensors to Python ints at the end (single sync)
            generated = (
                [int(generated[0]) if isinstance(generated[0], int) else int(generated[0].item())]
                + [int(t.item()) for t in generated[1:]]
            )
            decode_tokens = len(generated) - 1
        decode_tps = decode_tokens / decode_time if decode_time > 0 else 0

        # Trim at EOS
        if self.eos_id in generated:
            generated = generated[: generated.index(self.eos_id) + 1]

        return {
            "tokens": generated,
            "prefill_time": prefill_time,
            "decode_time": decode_time,
            "decode_tokens": decode_tokens,
            "decode_tps": decode_tps,
            "prefill_tps": prompt_len / prefill_time if prefill_time > 0 else 0,
        }


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    ckpt_dir = os.path.join(_THIS_DIR, "checkpoints")

    print("=" * 60)
    print("BitNet Engine v1.0 - CUDA Graph Accelerated")
    print("=" * 60)

    engine = BitNetEngine(ckpt_dir, prompt_length=128, gen_length=128)

    prompts = [
        # Base model completion style - these are PRETRAINING-style prompts
        "The capital of France is",
        "Once upon a time in a small village",
        "Q: What is 2+2?\nA:",
        # Try completion-style: prime with a partial answer
        "Machine learning is a field of computer science that gives computers the ability to learn without being explicitly",
    ]

    for prompt in prompts:
        print(f"\n>>> {prompt}")
        # Use greedy (argmax) for first prompt, sampling for rest
        result = engine.generate(prompt, use_sampling=True, temperature=0.8, top_p=0.95)
        text = engine.tokenizer.decode(result["tokens"])
        print(f"<<< {text}")
        print(f"    [prefill {result['prefill_time']*1000:.0f}ms, "
              f"decode {result['decode_tps']:.1f} tok/s, "
              f"{result['decode_tokens']} tokens]")

    print(f"\nVRAM: {torch.cuda.max_memory_reserved()/1e9:.2f} GB")
