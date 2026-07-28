"""int8-GEMV Loader (fuer int8 lm_head) + Selbsttest."""
import os, ctypes, torch

KERNEL_DIR = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(KERNEL_DIR, "gemv_i8_kernel.dll"))
_vp = ctypes.c_void_p
_int = ctypes.c_int
_lib.ffn_gemv_i8_launch.argtypes = [_vp, _vp, _vp, _vp, _vp, _int, _int, _int, _int, _vp]
_lib.ffn_gemv_i8_launch.restype = _int

# Quant-Kernel aus der fused_ffn DLL wiederverwenden
try:
    from bitnet_kernels.fused_ffn_loader import (
        _lib as _ffn_lib, _check, _get_scratch, _WPB)
except ImportError:
    from fused_ffn_loader import _lib as _ffn_lib, _check, _get_scratch, _WPB


def run_fused_linear_i8(x, w_int8, ws, scratch=None):
    """out = bf16(acc/s * ws) mit int8-Gewicht [N, K], beliebiges M."""
    K = x.shape[-1]
    N = w_int8.shape[0]
    M = x.numel() // K
    device = x.device
    sc = scratch or _get_scratch(K, 0, 0, device, M)
    assert w_int8.dtype == torch.int8 and ws.dtype == torch.float32

    stream = torch.cuda.current_stream().cuda_stream
    x_flat = x.reshape(-1)
    out = torch.empty(M * N, dtype=torch.bfloat16, device=device)

    if M == 1:
        err = _ffn_lib.ffn_quant_launch(_vp(x_flat.data_ptr()), _vp(sc.q_x.data_ptr()),
                                        _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                        K, _vp(stream))
        _check(err, "ffn_quant_launch")
    else:
        err = _ffn_lib.ffn_quant_b_launch(_vp(x_flat.data_ptr()), _vp(sc.q_x.data_ptr()),
                                          _vp(sc.s1.data_ptr()), _vp(sc.sumq1.data_ptr()),
                                          K, M, _vp(stream))
        _check(err, "ffn_quant_b_launch")
    err = _lib.ffn_gemv_i8_launch(_vp(sc.q_x.data_ptr()), _vp(w_int8.data_ptr()),
                                  _vp(ws.data_ptr()), _vp(out.data_ptr()),
                                  _vp(sc.s1.data_ptr()), K, N, M, _WPB, _vp(stream))
    _check(err, "ffn_gemv_i8_launch")
    return out.reshape(*x.shape[:-1], N)


def pack_int8_rows(w_bf16):
    """Per-row amax int8-Quantisierung: w_int8, scale(fp32) = max|W_row|/127."""
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale = amax / 127.0
    q = (wf / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.squeeze(-1).float()


if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    dev = "cuda"
    K, N = 2560, 128256

    w = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
    w8, ws = pack_int8_rows(w)
    x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)

    # Korrektheit: torch-Referenz (int8-Dequant + int8-Aktivierung)
    out_k = run_fused_linear_i8(x, w8, ws)
    torch.cuda.synchronize()
    from fused_ffn_loader import quant_input_int8
    q, s = quant_input_int8(x.reshape(-1, K))
    ref = (q.float() @ (w8.float() * ws.float().unsqueeze(-1)).t() / s.float()).to(torch.bfloat16)
    # Hinweis: Kernel rechnet (acc/s)*ws; Referenz acc*(w*ws)/s — mathematisch gleich,
    # bf16-Rundung leicht anders -> relativer Vergleich
    d = (out_k.float() - ref[0].float()).abs()
    rel = (d / ref[0].float().abs().clamp(min=1e-3)).max()
    print(f"[i8] max_abs={d.max().item():.5f} max_rel={rel.item():.4f} exakt={(d==0).float().mean().item()*100:.1f}%")

    # Speed vs cuBLAS bf16 (lm_head-Shape)
    def graph_time(fn, inner=20, reps=20):
        s2 = torch.cuda.Stream()
        s2.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s2):
            for _ in range(3): fn()
        torch.cuda.current_stream().wait_stream(s2)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(inner): fn()
        for _ in range(3): g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps): g.replay()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / reps / inner * 1e6

    xn = torch.randn(1, 1, K, dtype=torch.bfloat16, device=dev)
    t_i8 = graph_time(lambda: run_fused_linear_i8(xn, w8, ws))
    t_bf16 = graph_time(lambda: torch.nn.functional.linear(xn, w))
    print(f"[i8] int8 lm_head: {t_i8:.0f} us | bf16 cuBLAS: {t_bf16:.0f} us | bytes: {N*K/1e6:.0f}MB vs {N*K*2/1e6:.0f}MB")
