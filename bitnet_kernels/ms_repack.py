"""MS-Interleave -> naive Repack fuer BitNet INT2 Checkpoints.

Das MS-Format (pack_weight.convert_weight_int8_to_int2) macht:
  1. codes = W + 2            (ternary {-1,0,1} -> {1,2,3})
  2. permutate_weight_fastest: 16x32-Tile-Gather (B_global_16x32_to_shared_load layout)
  3. compress_int2_to_int8:   4 Codes pro Byte, LSB-first (slot sigma <-> jj = 4*b + sigma)
  4. interleave_weight_int8:  pro int32 (4 Bytes = 16 2-bit-Felder): Transposition der
                              (byte, slot)-Matrix: new[b', s'] = old[b=s', s=b']
  5. reshape [N/16, K/32, 16, 8] -> [N, K//4] (flach, Zeilen werden tile-uebergreifend
                              neu gemischt)

Dieses Modul invertiert das vektorisiert in torch (CPU oder CUDA):
  decode_ms_to_ternary(packed) -> W [N, K] int8 in {-1, 0, 1}
  repack_ms_to_naive(packed)   -> packed_naive [N, K//4] int8
      naive: byte j = codes[4j..4j+3] an shifts 0,2,4,6, code = W + 2

Selbsttest: python ms_repack.py  (braucht pack_weight.py aus dem gpu-Dir)
"""
import torch

WMMA_N = 16
WMMA_K = 32


def _permutation_maps(device):
    """mapR[ii,jj], mapC[ii,jj] gemaess B_global_16x32_to_shared_load_16x32_layout."""
    ii = torch.arange(WMMA_N, device=device).view(WMMA_N, 1).expand(WMMA_N, WMMA_K)
    jj = torch.arange(WMMA_K, device=device).view(1, WMMA_K).expand(WMMA_N, WMMA_K)
    thread_id = ii * 2 + jj // 16
    mapR = (thread_id // 16) * 8 + (thread_id % 8)
    mapC = (jj % 16) + 16 * ((thread_id % 16) // 8)
    return mapR, mapC


def decode_ms_to_ternary(packed: torch.Tensor) -> torch.Tensor:
    """MS-gepackte Gewichte [N, K//4] int8/uint8 -> dichte Ternary-Matrix [N, K] int8."""
    assert packed.dim() == 2
    N, Kb = packed.shape
    K = Kb * 4
    assert N % WMMA_N == 0 and K % WMMA_K == 0, (N, K)
    dev = packed.device
    pu = packed.to(torch.uint8).to(torch.int16)  # int16 fuer sichere Shifts

    # Schritt 5 rueckwaerts: [N, Kb] -> [N/16, K/32, 16, 8]
    # (flache Ordnung: ((i0*(K/32)+j0)*16+ii)*8+b = n*Kb + c  ->  reshape reicht)
    A = pu.reshape(N // WMMA_N, K // WMMA_K, WMMA_N, 8)

    # Codes extrahieren: slot sigma -> bits [2*sigma, 2*sigma+1]
    # Acodes[..., b, sigma]
    Acodes = ((A.unsqueeze(-1) >> (2 * torch.arange(4, device=dev, dtype=torch.int16))) & 3)

    # Schritt 4 rueckwaerts (Interleave ist Involution): (b, sigma)-Transposition pro int32
    # [.., 8, 4] -> [.., 2, 4(byte), 4(slot)] -> transpose -> [.., 2, 4, 4] -> [.., 8, 4]
    g = Acodes.reshape(N // WMMA_N, K // WMMA_K, WMMA_N, 2, 4, 4)
    g = g.transpose(-2, -1)
    Bcodes = g.reshape(N // WMMA_N, K // WMMA_K, WMMA_N, 8, 4)

    # Schritt 3 rueckwaerts: byte b, slot sigma <-> jj = 4*b + sigma  (reshape reicht)
    P4 = Bcodes.reshape(N // WMMA_N, K // WMMA_K, WMMA_N, WMMA_K)

    # Schritt 2 rueckwaerts: C[i0*16+mapR, j0*32+mapC] = P4[i0, j0, ii, jj]
    mapR, mapC = _permutation_maps(dev)
    C4 = torch.empty(N // WMMA_N, WMMA_N, K // WMMA_K, WMMA_K,
                     dtype=torch.int16, device=dev)
    # Advanced-Indexing: Broadcast-Dims (16,32) wandern nach vorne ->
    # Ergebnis [a=ii, b=jj, i0, j0] <-> C4[i0, mapR[a,b], j0, mapC[a,b]]
    C4[:, mapR, :, mapC] = P4.permute(2, 3, 0, 1)
    C = C4.reshape(N, K)

    # Schritt 1 rueckwaerts: code = W + 2
    W = (C - 2).to(torch.int8)
    return W


def repack_ms_to_naive(packed: torch.Tensor) -> torch.Tensor:
    """MS-gepackt [N, K//4] -> naive gepackt [N, K//4] (byte j = Elemente 4j..4j+3)."""
    W = decode_ms_to_ternary(packed)
    return pack_naive(W)


def pack_naive(W: torch.Tensor) -> torch.Tensor:
    """Dichte Ternary [N, K] int8 -> naive gepackt [N, K//4] int8, code = W + 2."""
    N, K = W.shape
    codes = (W.to(torch.int16) + 2).reshape(N, K // 4, 4)
    byte = (codes[..., 0]
            | (codes[..., 1] << 2)
            | (codes[..., 2] << 4)
            | (codes[..., 3] << 6))
    return byte.to(torch.uint8).to(torch.int8)


def pack_kmajor(W: torch.Tensor) -> torch.Tensor:
    """Dichte Ternary [N, K] int8 -> kmajor gepackt [N, K//4] int8.

    Layout: byte j, slot s (shifts 0,2,4,6) = Element j + s*(K//4), code = W + 2.
    Erlaubt im Kernel Decode ohne Byte-Spread (nur Shift+AND, siehe
    ffn_gemv3 in fused_ffn_kernel.cu).
    """
    N, K = W.shape
    Kb = K // 4
    Wm = (W.to(torch.int16) + 2).reshape(N, 4, Kb)  # Wm[n, s, j] = Element j + s*Kb
    byte = (Wm[:, 0]
            | (Wm[:, 1] << 2)
            | (Wm[:, 2] << 4)
            | (Wm[:, 3] << 6))
    return byte.to(torch.uint8).to(torch.int8)


def repack_ms_to_kmajor(packed: torch.Tensor) -> torch.Tensor:
    """MS-gepackt [N, K//4] -> kmajor gepackt (fuer ffn_gemv3)."""
    W = decode_ms_to_ternary(packed)
    return pack_kmajor(W)


def naive_decode_to_ternary(packed: torch.Tensor) -> torch.Tensor:
    """Naive-gepackt [N, K//4] -> dichte Ternary [N, K] int8.
    (byte j = Elemente 4j..4j+3 an Shifts 0,2,4,6, code = W + 2)"""
    pu = packed.to(torch.uint8).to(torch.int16)
    N, Kb = packed.shape
    dec = torch.empty(N, Kb * 4, dtype=torch.int8, device=packed.device)
    for i in range(4):
        dec[:, i::4] = ((pu >> (2 * i)) & 3).to(torch.int8) - 2
    return dec


def detect_layout(packed: torch.Tensor, weight_scale: torch.Tensor) -> str:
    """Erkennt das Checkpoint-Packing: 'ms' (interleaved) oder 'naive'.

    Prinzip: weight_scale[n] = mean(|W_row|) ist bei ternary Gewichten exakt
    die NONZERO-DICHTE der Zeile. Im korrekten Layout korreliert die decodierte
    Zeilen-Dichte stark mit ws (~0.94+); im falschen Layout verwischt sie
    (~0.21), weil das MS-Reshape 16 Zeilen vermischt.
    Verifiziert an allen int2-Checkpoints (layout_detect.py).
    """
    dn = naive_decode_to_ternary(packed).float()
    dm = decode_ms_to_ternary(packed).float()
    dens_n = (dn != 0).float().mean(dim=-1)
    dens_m = (dm != 0).float().mean(dim=-1)
    wsf = weight_scale.float()

    def corr(dens):
        a = dens - dens.mean()
        b = wsf - wsf.mean()
        return ((a * b).sum() / (a.norm() * b.norm() + 1e-12)).item()

    return "naive" if corr(dens_n) > corr(dens_m) else "ms"


def repack_to_kmajor(packed: torch.Tensor, layout: str = "ms") -> torch.Tensor:
    """Beliebiges Checkpoint-Layout ('ms' oder 'naive') -> kmajor."""
    if layout == "ms":
        W = decode_ms_to_ternary(packed)
    elif layout == "naive":
        W = naive_decode_to_ternary(packed)
    else:
        raise ValueError(f"unknown layout {layout!r}")
    return pack_kmajor(W)


def _selftest():
    import sys, os
    # pack_weight.py liegt in <repo>/tools/
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    import numpy as np
    from pack_weight import convert_weight_int8_to_int2

    torch.manual_seed(0)
    N, K = 13824, 2560
    W = torch.randint(-1, 2, (N, K), dtype=torch.int8)
    ref_packed = convert_weight_int8_to_int2(torch.from_numpy(W.numpy().copy()))  # MS-Pipeline
    W_back = decode_ms_to_ternary(ref_packed)
    match = (W_back.cpu() == W).float().mean().item()
    print(f"[selftest] decode_ms_to_ternary vs Original: match={match*100:.4f}%")
    assert match == 1.0, "Inverse Permutation FALSCH"

    naive = repack_ms_to_naive(ref_packed)
    # naive decode pruefen
    pu = naive.to(torch.uint8).to(torch.int16)
    dec = torch.empty(N, K, dtype=torch.int8)
    for q in range(4):
        dec[:, q::4] = ((pu >> (2 * q)) & 3).to(torch.int8) - 2
    match2 = (dec == W).float().mean().item()
    print(f"[selftest] naive repack decode vs Original: match={match2*100:.4f}%")
    assert match2 == 1.0, "Naive Repack FALSCH"
    print("[selftest] OK")


if __name__ == "__main__":
    _selftest()
