"""Fused BitNet FFN — ctypes Loader + Smoke-Test.

Bindet die Host-Launcher aus fused_ffn_kernel.dll ein (KEIN direkter Aufruf
von __global__ Kernels mehr — das war der alte "CUDA error 52"/Null-Output-Bug).

CUDA-Graph-Sicherheit: Skalare (s, s2, sumq, rstd) werden als DEVICE-POINTER
uebergeben (Kernel liest zur Replay-Zeit), niemals per .item() auf den Host.
Alle Scratch-Buffer sind persistent und vorallokiert.

Pipeline (M=1 Decode), 5 Kernel + 5 kleine torch-Ops:
  1. ffn_quant     : x bf16 -> q int8, s, sumq         (1 Kernel statt ~11 torch-Ops)
  2. ffn_gemv4     : w13 GEMV (kmajor, dp4a) -> x13
  3. ffn_mid_a     : h = relu(x1)^2 * x3
  4. torch         : var = mean(float(h)^2); rstd = rsqrt(var+eps)
                     (bit-exakte Reduktionsreihenfolge von _PureRMSNorm!)
  5. ffn_mid_b     : y = bf16(h*rstd*w); amax -> s2, q2, sumq2
  6. ffn_gemv4     : w2 GEMV (kmajor, dp4a) -> out

GEWICHTE muessen im KMAJOR-Layout vorliegen (ms_repack.pack_kmajor /
repack_ms_to_kmajor): byte j slot s = Element j + s*(K//4), code = W + 2.

API:
    run_fused_ffn(x, w13n, ws13, w2n, ws2, norm_w, eps, scratch=None)
      x:      [K]/[1,K]/[1,1,K] bf16 CUDA
      w13n:   [N13, K//4] int8 kmajor
      ws13:   [N13] bf16
      w2n:    [N2, H//4] int8 kmajor (H = N13//2)
      ws2:    [N2] bf16
      norm_w: [H] float32 (!)
      eps:    float
    Rueckgabe: [N2] bf16, persistenter Buffer (wird pro Call ueberschrieben)

Standalone: python fused_ffn_loader.py  -> Sanity + GEMV + FFN vs Torch-Referenz
"""
import os, ctypes, torch

KERNEL_DIR = os.path.dirname(os.path.abspath(__file__))
DLL_PATH = os.path.join(KERNEL_DIR, "fused_ffn_kernel.dll")

if not os.path.exists(DLL_PATH):
    raise FileNotFoundError(f"fused_ffn_kernel.dll nicht gefunden: {DLL_PATH}")

_lib = ctypes.CDLL(DLL_PATH)

_vp = ctypes.c_void_p
_int = ctypes.c_int
_lib.ffn_quant_launch.argtypes = [_vp, _vp, _vp, _vp, _int, _vp]
_lib.ffn_quant_launch.restype = _int
_lib.ffn_gemv4_launch.argtypes = [_vp, _vp, _vp, _vp, _vp, _vp, _int, _int, _int, _vp]
_lib.ffn_gemv4_launch.restype = _int
_lib.ffn_mid_a_launch.argtypes = [_vp, _vp, _int, _vp]
_lib.ffn_mid_a_launch.restype = _int
_lib.ffn_mid_b_launch.argtypes = [_vp, _vp, _vp, _vp, _vp, _vp, _int, _vp]
_lib.ffn_mid_b_launch.restype = _int
_lib.sanity_fill_launch.argtypes = [_vp, ctypes.c_float, _int, _vp]
_lib.sanity_fill_launch.restype = _int
_lib.fused_rmsnorm_launch.argtypes = [_vp, _vp, ctypes.c_float, _vp, _int, _int, _vp]
_lib.fused_rmsnorm_launch.restype = _int
_lib.fused_rope_cache_launch.argtypes = [_vp]*7 + [_int]*5 + [_vp]
_lib.fused_rope_cache_launch.restype = _int
_lib.ffn_quant_b_launch.argtypes = [_vp, _vp, _vp, _vp, _int, _int, _vp]
_lib.ffn_quant_b_launch.restype = _int
_lib.ffn_gemv5_launch.argtypes = [_vp, _vp, _vp, _vp, _vp, _vp, _int, _int, _int, _int, _vp]
_lib.ffn_gemv5_launch.restype = _int
_lib.ffn_mid_a_b_launch.argtypes = [_vp, _vp, _int, _int, _vp]
_lib.ffn_mid_a_b_launch.restype = _int
_lib.ffn_mid_b_b_launch.argtypes = [_vp, _vp, _vp, _vp, _vp, _vp, _int, _int, _vp]
_lib.ffn_mid_b_b_launch.restype = _int

_WPB = 8  # warps per block (Sweep: wpb=8 optimal auf RTX 3070)


def _check(err, what):
    if err != 0:
        raise RuntimeError(f"{what} fehlgeschlagen: CUDA error {err}")


def sanity_fill(buf, value):
    """buf: float32 CUDA tensor -> mit value fuellen. Testet DLL+ctypes+Launch."""
    stream = torch.cuda.current_stream().cuda_stream
    err = _lib.sanity_fill_launch(_vp(buf.data_ptr()), ctypes.c_float(value),
                                  buf.numel(), _vp(stream))
    _check(err, "sanity_fill_launch")


class FfnScratch:
    """Persistente, 16B-aligned Scratch-Buffer (CUDA-Graph-sicher).

    M = Batch-Groesse (1 = Decode, >1 = Prefill). Mit N13=0/N2=0 werden nur
    die Quant-Buffer angelegt (generischer Linear-Pfad, run_fused_linear).
    """
    def __init__(self, K, N13, N2, device, M=1):
        H = N13 // 2
        self.q_x = torch.zeros(M * K, dtype=torch.int8, device=device)
        self.s1 = torch.zeros(M, dtype=torch.float32, device=device)
        self.sumq1 = torch.zeros(M, dtype=torch.int32, device=device)
        self.x13 = torch.zeros(M * N13, dtype=torch.bfloat16, device=device)
        self.q2 = torch.zeros(M * H, dtype=torch.int8, device=device)
        self.s2 = torch.zeros(M, dtype=torch.float32, device=device)
        self.sumq2 = torch.zeros(M, dtype=torch.int32, device=device)
        self.y = torch.zeros(M * H, dtype=torch.bfloat16, device=device)
        self.out = torch.zeros(M * N2, dtype=torch.bfloat16, device=device)


_scratch_cache = {}

def _get_scratch(K, N13, N2, device, M=1):
    # Device normalisieren: "cuda" (str) und torch.device("cuda:0") muessen
    # denselben Key ergeben — sonst liest der Aufrufer stale Null-Buffer.
    d = torch.device(device)
    dev_key = (d.type, d.index if d.index is not None else torch.cuda.current_device())
    key = (K, N13, N2, dev_key, M)
    sc = _scratch_cache.get(key)
    if sc is None:
        sc = FfnScratch(K, N13, N2, device, M)
        _scratch_cache[key] = sc
    return sc


def quant_input_int8(x):
    """Bit-exakt wie model.py BitLinearKernel.quant_input (bf16-Ops, graph-safe).
    Nur noch fuer Referenz/Tests — Produktiv ist der ffn_quant Kernel."""
    abs_x = x.abs()
    max_abs = abs_x.amax(dim=-1, keepdim=True).clamp(min=1e-5)
    s = 127.0 / max_abs
    scaled = x.mul(s).add(0.0)
    quantized = scaled.floor().add(0.5).clamp(min=-128.0, max=127.0)
    return quantized.to(torch.int8), s


def run_fused_ffn(x, w13n, ws13, w2n, ws2, norm_w, eps, scratch=None):
    """FFN: x [.., K] bf16 -> [.., N2] bf16 (persistenter Buffer).

    M = x.numel()//K (1 = Decode, >1 = Prefill via Batch-Kernel).
    Graph-safe: keine Syncs, keine .item()-Aufrufe, Launches auf current stream.
    """
    K = x.shape[-1]
    N13, N2 = w13n.shape[0], w2n.shape[0]
    M = x.numel() // K
    device = x.device
    sc = scratch or _get_scratch(K, N13, N2, device, M)

    # Dtype-Vertrag des Kernels: norm_w wird als float* gelesen!
    assert norm_w.dtype == torch.float32, \
        f"norm_w muss float32 sein (Kernel liest float*), got {norm_w.dtype}"
    assert w13n.dtype == torch.int8 and w2n.dtype == torch.int8
    assert ws13.dtype == torch.bfloat16 and ws2.dtype == torch.bfloat16

    stream = torch.cuda.current_stream().cuda_stream
    H = N13 // 2
    x_flat = x.reshape(-1)

    if M == 1:
        err = _lib.ffn_quant_launch(_vp(x_flat.data_ptr()), _vp(sc.q_x.data_ptr()),
                                    _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                    K, _vp(stream))
        _check(err, "ffn_quant_launch")
        err = _lib.ffn_gemv4_launch(_vp(sc.q_x.data_ptr()), _vp(w13n.data_ptr()),
                                    _vp(ws13.data_ptr()), _vp(sc.x13.data_ptr()),
                                    _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                    K, N13, _WPB, _vp(stream))
        _check(err, "ffn_gemv4_launch(w13)")
        err = _lib.ffn_mid_a_launch(_vp(sc.x13.data_ptr()), _vp(sc.y.data_ptr()),
                                    N13, _vp(stream))
        _check(err, "ffn_mid_a_launch")
        # var/rstd in torch — identische Ops wie _PureRMSNorm (bit-exakt)
        x32 = sc.y.view(1, H).float()
        var = x32.pow(2).mean(-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        err = _lib.ffn_mid_b_launch(_vp(sc.y.data_ptr()), _vp(rstd.data_ptr()),
                                    _vp(norm_w.data_ptr()), _vp(sc.q2.data_ptr()),
                                    _vp(sc.s2.data_ptr()), _vp(sc.sumq2.data_ptr()),
                                    N13, _vp(stream))
        _check(err, "ffn_mid_b_launch")
        err = _lib.ffn_gemv4_launch(_vp(sc.q2.data_ptr()), _vp(w2n.data_ptr()),
                                    _vp(ws2.data_ptr()), _vp(sc.out.data_ptr()),
                                    _vp(sc.s2.data_ptr()), _vp(sc.sumq2.data_ptr()),
                                    H, N2, _WPB, _vp(stream))
        _check(err, "ffn_gemv4_launch(w2)")
        return sc.out

    # ---- M > 1 (Prefill): Batch-Kernel ----
    err = _lib.ffn_quant_b_launch(_vp(x_flat.data_ptr()), _vp(sc.q_x.data_ptr()),
                                  _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                  K, M, _vp(stream))
    _check(err, "ffn_quant_b_launch")
    err = _lib.ffn_gemv5_launch(_vp(sc.q_x.data_ptr()), _vp(w13n.data_ptr()),
                                _vp(ws13.data_ptr()), _vp(sc.x13.data_ptr()),
                                _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                K, N13, M, _WPB, _vp(stream))
    _check(err, "ffn_gemv5_launch(w13)")
    err = _lib.ffn_mid_a_b_launch(_vp(sc.x13.data_ptr()), _vp(sc.y.data_ptr()),
                                  N13, M, _vp(stream))
    _check(err, "ffn_mid_a_b_launch")
    # var/rstd pro Row in torch (Ops wie _PureRMSNorm auf [M, H])
    x32 = sc.y.view(M, H).float()
    var = x32.pow(2).mean(-1, keepdim=True)      # [M, 1]
    rstd = torch.rsqrt(var + eps).reshape(M).contiguous()
    err = _lib.ffn_mid_b_b_launch(_vp(sc.y.data_ptr()), _vp(rstd.data_ptr()),
                                  _vp(norm_w.data_ptr()), _vp(sc.q2.data_ptr()),
                                  _vp(sc.s2.data_ptr()), _vp(sc.sumq2.data_ptr()),
                                  N13, M, _vp(stream))
    _check(err, "ffn_mid_b_b_launch")
    err = _lib.ffn_gemv5_launch(_vp(sc.q2.data_ptr()), _vp(w2n.data_ptr()),
                                _vp(ws2.data_ptr()), _vp(sc.out.data_ptr()),
                                _vp(sc.s2.data_ptr()), _vp(sc.sumq2.data_ptr()),
                                H, N2, M, _WPB, _vp(stream))
    _check(err, "ffn_gemv5_launch(w2)")
    return sc.out


def run_fused_linear(x, w_km, ws, scratch=None):
    """Generischer BitLinear (beliebiges M): out = bf16(acc/s * ws) pro Row.

    Ersetzt BitLinearKernel.forward (quant + GEMV) durch 2 Kernel:
    ffn_quant/_b + ffn_gemv4/5. Output wird frisch alloziert
    (graph-pool-sicher, wie bitnet_int8xint2_linear's torch.zeros).
    """
    K = x.shape[-1]
    N = w_km.shape[0]
    M = x.numel() // K
    device = x.device
    sc = scratch or _get_scratch(K, 0, 0, device, M)

    assert w_km.dtype == torch.int8 and ws.dtype == torch.bfloat16

    stream = torch.cuda.current_stream().cuda_stream
    x_flat = x.reshape(-1)
    out = torch.empty(M * N, dtype=torch.bfloat16, device=device)

    if M == 1:
        err = _lib.ffn_quant_launch(_vp(x_flat.data_ptr()), _vp(sc.q_x.data_ptr()),
                                    _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                    K, _vp(stream))
        _check(err, "ffn_quant_launch")
        err = _lib.ffn_gemv4_launch(_vp(sc.q_x.data_ptr()), _vp(w_km.data_ptr()),
                                    _vp(ws.data_ptr()), _vp(out.data_ptr()),
                                    _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                    K, N, _WPB, _vp(stream))
        _check(err, "ffn_gemv4_launch(linear)")
    else:
        err = _lib.ffn_quant_b_launch(_vp(x_flat.data_ptr()), _vp(sc.q_x.data_ptr()),
                                      _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                      K, M, _vp(stream))
        _check(err, "ffn_quant_b_launch")
        err = _lib.ffn_gemv5_launch(_vp(sc.q_x.data_ptr()), _vp(w_km.data_ptr()),
                                    _vp(ws.data_ptr()), _vp(out.data_ptr()),
                                    _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                    K, N, M, _WPB, _vp(stream))
        _check(err, "ffn_gemv5_launch(linear)")
    return out.reshape(*x.shape[:-1], N)


# ---------------------------------------------------------------------------
# Torch-Referenz (bit-exakt zu model.py FeedForward, layout-agnostisch)
# ---------------------------------------------------------------------------
def naive_decode(p):
    """[N, K//4] int8 -> [N, K] int8, code-2, byte j = Elemente 4j..4j+3."""
    N, Kb = p.shape
    pu = p.to(torch.uint8).to(torch.int16)
    dec = torch.empty(N, Kb * 4, dtype=torch.int8, device=p.device)
    for i in range(4):
        dec[:, i::4] = ((pu >> (2 * i)) & 3).to(torch.int8) - 2
    return dec


def kmajor_decode(p):
    """[N, K//4] int8 kmajor -> [N, K] int8. byte j slot s = Element j + s*Kb."""
    N, Kb = p.shape
    K = Kb * 4
    pu = p.to(torch.uint8).to(torch.int16)
    dec = torch.empty(N, K, dtype=torch.int8, device=p.device)
    for s_ in range(4):
        dec[:, s_ * Kb:(s_ + 1) * Kb] = ((pu >> (2 * s_)) & 3).to(torch.int8) - 2
    return dec


def reference_ffn(x, w13n, ws13, w2n, ws2, norm_w, eps, layout="kmajor"):
    """model.py FeedForward nachgebaut (M=1). layout: 'kmajor' oder 'naive'."""
    decode = kmajor_decode if layout == "kmajor" else naive_decode
    x2d = x.reshape(-1, x.shape[-1])
    q, s = quant_input_int8(x2d)
    dec13 = decode(w13n).float()
    acc = q.float() @ dec13.t()
    x13 = (acc / s.float() * ws13.float()).to(torch.bfloat16)  # [1, N13]
    x1, x3 = x13.chunk(2, -1)
    hpre = torch.relu(x1) ** 2 * x3
    x32 = hpre.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    y = (x32 * torch.rsqrt(var + eps) * norm_w.float()).to(torch.bfloat16)
    q2, s2 = quant_input_int8(y)
    dec2m = decode(w2n).float()
    acc2 = q2.float() @ dec2m.t()
    out = (acc2 / s2.float() * ws2.float()).to(torch.bfloat16)
    return out[0], x13[0], y, q2, s2


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    K, N13, N2 = 2560, 13824, 2560
    H = N13 // 2

    # --- Test 0: sanity_fill (DLL/ctypes/Launch) ---
    buf = torch.zeros(1000, dtype=torch.float32, device=dev)
    sanity_fill(buf, 3.25)
    torch.cuda.synchronize()
    assert (buf == 3.25).all().item(), "sanity_fill FALSCH"
    print("[smoke] sanity_fill OK (DLL/ctypes/Launch funktioniert)")

    # --- Test 1: quant + GEMV allein vs Referenz ---
    from ms_repack import pack_naive, pack_kmajor
    W = torch.randint(-1, 2, (N13, K), dtype=torch.int8, device=dev)
    w13n = pack_kmajor(W)
    ws13 = (torch.rand(N13, device=dev) * 0.05 + 0.01).to(torch.bfloat16)
    x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
    q, s = quant_input_int8(x)
    sc = _get_scratch(K, N13, N2, x.device)
    stream = torch.cuda.current_stream().cuda_stream
    err = _lib.ffn_quant_launch(_vp(x.reshape(-1).data_ptr()), _vp(sc.q_x.data_ptr()),
                                _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                K, _vp(stream))
    _check(err, "ffn_quant_launch")
    torch.cuda.synchronize()
    dq = (sc.q_x.int() - q[0].int()).abs()
    print(f"[smoke] quant: q ungleich={(dq>0).float().mean().item()*100:.3f}% | "
          f"s knl={sc.s1.item():.4f} ref={s[0,0].float().item():.4f} | "
          f"sumq={sc.sumq1.item()} ref={q.sum().item()}")
    err = _lib.ffn_gemv4_launch(_vp(sc.q_x.data_ptr()), _vp(w13n.data_ptr()),
                                _vp(ws13.data_ptr()), _vp(sc.x13.data_ptr()),
                                _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                K, N13, _WPB, _vp(stream))
    _check(err, "ffn_gemv4_launch")
    torch.cuda.synchronize()
    ref = (q.float() @ W.float().t() / s.float() * ws13.float()).to(torch.bfloat16)
    d = (sc.x13.float() - ref[0].float()).abs()
    print(f"[smoke] GEMV w13 (kmajor): max_diff={d.max().item():.6f}, exakt={(d==0).float().mean().item()*100:.2f}%")

    # --- Test 2: voller FFN vs Referenz ---
    W2 = torch.randint(-1, 2, (N2, H), dtype=torch.int8, device=dev)
    w2n = pack_kmajor(W2)
    ws2 = (torch.rand(N2, device=dev) * 0.05 + 0.01).to(torch.bfloat16)
    norm_w = (torch.rand(H, device=dev) * 0.5 + 0.75).float()
    eps = 1e-5

    out_k = run_fused_ffn(x, w13n, ws13, w2n, ws2, norm_w, eps)
    torch.cuda.synchronize()
    out_r, x13_r, y_r, q2_r, s2_r = reference_ffn(x, w13n, ws13, w2n, ws2, norm_w, eps)

    d13 = (sc.x13.float() - x13_r.float()).abs()
    dy = (sc.y.float() - y_r[0].float()).abs()
    dq2 = (sc.q2.int() - q2_r[0].int()).abs()
    do = (out_k.float() - out_r.float()).abs()
    print(f"[smoke] x13:  max_diff={d13.max().item():.6f}, exakt={(d13==0).float().mean().item()*100:.2f}%")
    print(f"[smoke] y:    max_diff={dy.max().item():.6f}, exakt={(dy==0).float().mean().item()*100:.2f}%")
    print(f"[smoke] q2:   ungleich={(dq2>0).float().mean().item()*100:.3f}%, max={dq2.max().item()}")
    print(f"[smoke] s2:   kernel={sc.s2.item():.6f} ref={s2_r[0,0].float().item():.6f}")
    print(f"[smoke] out:  max_diff={do.max().item():.6f}, exakt={(do==0).float().mean().item()*100:.2f}%")
