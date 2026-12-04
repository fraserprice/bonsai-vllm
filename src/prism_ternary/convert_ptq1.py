#!/usr/bin/env python3
"""Repack a prism_ternary checkpoint from 2-bit codes to PTQ1_0, losslessly.

Input weights: int32 [out, in/16], code = (w >> 2*lane) & 3, value = code - 1.
Output weights: uint8 [out, groups*26] in llama.cpp's PTQ1_0 order (per 128-group: qs 24 B + qh 2 B,
5 trits per byte); scales (fp16 [out, groups]) are unchanged. Every tensor is decoded back with
llama.cpp's formula and compared with the original codes before it is written.

Usage: python -m prism_ternary.convert_ptq1 SRC_DIR DST_DIR"""
import json, os, sys, shutil
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

POW3_5 = np.array([81, 27, 9, 3, 1], dtype=np.uint16)
POW3_4 = np.array([27, 9, 3, 1], dtype=np.uint16)

def unpack2(w32: np.ndarray) -> np.ndarray:
    """I32 [out, in/16] -> uint8 codes 0..2 [out, in]"""
    w = w32.view(np.uint32)
    shifts = (np.arange(16, dtype=np.uint32) * 2)
    codes = ((w[:, :, None] >> shifts) & 3).astype(np.uint8)
    return codes.reshape(w.shape[0], -1)

def pack_ptq1(codes: np.ndarray) -> np.ndarray:
    """codes [out, in] (0..2) -> uint8 [out, groups*26] in llama.cpp quantize_row_ptq1_0_ref order"""
    out, width = codes.shape
    g = codes.reshape(out, width // 128, 128).astype(np.uint16)
    # stage c=16: bytes 0..15, values 0..79, byte m <- x[m + n*16]
    s1 = g[:, :, 0:80].reshape(out, -1, 5, 16)            # [.., n, m]
    q1 = (s1 * POW3_5[None, None, :, None]).sum(2)         # [.., 16]
    # stage c=8: bytes 16..23, values 80..119, byte m <- x[80 + m + n*8]
    s2 = g[:, :, 80:120].reshape(out, -1, 5, 8)
    q2 = (s2 * POW3_5[None, None, :, None]).sum(2)         # [.., 8]
    # qh: bytes 24..25, values 120..127, byte h <- x[120 + h + m*2], then *3
    s3 = g[:, :, 120:128].reshape(out, -1, 4, 2)
    q3 = (s3 * POW3_4[None, None, :, None]).sum(2) * 3     # [.., 2]
    q = np.concatenate([q1, q2, q3], axis=2)               # [.., 26]
    q = (q * 256 + 242) // 243
    return q.astype(np.uint8).reshape(out, -1)

def unpack_ptq1(b: np.ndarray, width: int) -> np.ndarray:
    """Back to codes 0..2 [out, in] with llama.cpp dequantize_row_ptq1_0's formula"""
    out = b.shape[0]
    q = b.reshape(out, width // 128, 26)
    res = np.empty((out, width // 128, 128), dtype=np.uint8)
    def dig(qq, n):  # rotate digit n to the top in uint8, then take the top trit
        r = (qq.astype(np.uint16) * (3 ** n)) & 0xFF
        return ((r * 3) >> 8).astype(np.uint8)
    for n in range(5):
        res[:, :, n * 16:(n + 1) * 16] = dig(q[:, :, 0:16], n)
        res[:, :, 80 + n * 8:80 + (n + 1) * 8] = dig(q[:, :, 16:24], n)
    for n in range(4):
        res[:, :, 120 + n * 2:120 + (n + 1) * 2] = dig(q[:, :, 24:26], n)
    return res.reshape(out, width)

def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    shards = sorted(f for f in os.listdir(src) if f.startswith("model-0") and f.endswith(".safetensors"))
    n_conv = 0; bytes_old = 0; bytes_new = 0
    for sh in shards:
        tensors = {}
        with safe_open(os.path.join(src, sh), "pt") as f:
            meta = f.metadata()
            keys = list(f.keys())
            for k in keys:
                t = f.get_tensor(k)
                if k.endswith(".weight") and t.dtype == torch.int32 and k[:-7] + ".scales" in keys:
                    t = t.numpy()
                    parts = []
                    for r0 in range(0, t.shape[0], 2048):  # row chunks keep host RAM bounded
                        codes = unpack2(t[r0:r0 + 2048])
                        if codes.max() > 2:
                            raise SystemExit(f"{k}: code 3 found (not ternary)")
                        p = pack_ptq1(codes)
                        if not np.array_equal(unpack_ptq1(p, codes.shape[1]), codes):
                            raise SystemExit(f"{k}: decoded PTQ1 does not match the original codes")
                        parts.append(p)
                    p = np.concatenate(parts)
                    tensors[k] = torch.from_numpy(p)
                    n_conv += 1; bytes_old += t.nbytes; bytes_new += p.nbytes
                else:
                    tensors[k] = t
        save_file(tensors, os.path.join(dst, sh), metadata=meta)
        print(f"{sh}: done ({n_conv} tensors so far)", flush=True)
        del tensors
    # config: add the packing to quantization_config; everything else is linked
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["quantization_config"]["packing"] = "ptq1_0"
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2, ensure_ascii=False)
    for name in os.listdir(src):
        if name.startswith("model-0") or name == "config.json":
            continue
        s = os.path.join(src, name); d = os.path.join(dst, name)
        if not os.path.exists(d):
            os.symlink(os.path.realpath(s), d)
    print(f"repacked {n_conv} tensors: {bytes_old/2**30:.3f} GiB -> {bytes_new/2**30:.3f} GiB ({100*(1-bytes_new/bytes_old):.1f}% smaller)")

if __name__ == "__main__":
    main()
