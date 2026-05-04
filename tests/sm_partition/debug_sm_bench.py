"""Standalone SM-restriction diagnostic — no vLLM needed.

Answers two questions independently:
  1. Does libsmctrl_set_stream_mask actually restrict TPCs for a plain GEMM?
  2. Does libsmctrl_set_global_mask actually restrict TPCs (fallback path)?

Run inside the Docker container:
  python3 /tests/sm_partition/debug_sm_bench.py

Expected output if masking works:
  [GEMM stream bench]
  full GPU  (42 TPCs): ~X.XX ms
  25% GPU   (10 TPCs): ~Y.YY ms   (should be ~3-4× slower)
  Ratio: N.NNx  → PASS if > 1.5

If ratio ≈ 1.0, libsmctrl is not restricting SMs — likely wrong offset
or MPS is intercepting/ignoring the stream struct patch.
"""
import ctypes
import os
import sys
import time
from pathlib import Path

import torch

# ── Load libsmctrl ────────────────────────────────────────────────────────────
_lib_path = os.environ.get(
    "LIBSMCTRL_PATH",
    str(Path(__file__).parents[2] / "libsmctrl/build/libsmctrl.so"),
)
print(f"Loading libsmctrl from: {_lib_path}")
lib = ctypes.CDLL(_lib_path)

lib.libsmctrl_get_tpc_info_cuda.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
lib.libsmctrl_get_tpc_info_cuda.restype  = ctypes.c_int
lib.libsmctrl_make_mask.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32]
lib.libsmctrl_make_mask.restype  = ctypes.c_int
lib.libsmctrl_set_stream_mask.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
lib.libsmctrl_set_stream_mask.restype  = ctypes.c_int
lib.libsmctrl_set_global_mask.argtypes = [ctypes.c_uint64]
lib.libsmctrl_set_global_mask.restype  = None

# ── Initialise CUDA context (required before TPC query) ───────────────────────
_ = torch.zeros(1, device="cuda")
torch.cuda.synchronize()

# ── Query total TPCs ──────────────────────────────────────────────────────────
n_tpcs = ctypes.c_uint32(0)
ret = lib.libsmctrl_get_tpc_info_cuda(ctypes.byref(n_tpcs), 0)
if ret != 0 or n_tpcs.value == 0:
    print(f"ERROR: libsmctrl_get_tpc_info_cuda returned {ret}, n_tpcs={n_tpcs.value}")
    sys.exit(1)
total = n_tpcs.value
print(f"Total TPCs on device 0: {total}")


def make_mask(low: int, high: int) -> ctypes.c_uint64:
    mask = ctypes.c_uint64(0)
    ret = lib.libsmctrl_make_mask(ctypes.byref(mask), low, high)
    if ret != 0:
        print(f"  WARNING: libsmctrl_make_mask({low},{high}) returned {ret}")
    print(f"  make_mask({low}, {high}) → 0x{mask.value:016x}  (binary: {mask.value:064b})")
    return mask


def apply_stream_mask(stream_handle: int, low: int, high: int) -> None:
    mask = make_mask(low, high)
    ret = lib.libsmctrl_set_stream_mask(ctypes.c_void_p(stream_handle), mask)
    print(f"  set_stream_mask(handle=0x{stream_handle:x}, mask=0x{mask.value:016x}) → ret={ret}")
    if ret != 0:
        print(f"  ERROR: set_stream_mask returned non-zero: {ret}")


# ── GEMM workload: large enough to saturate compute ──────────────────────────
# 4096×4096 fp16 matmul: 137 GFLOPS, arithmetic intensity ~1370 FLOPS/byte → compute-bound
DIM = 4096
N_ITERS = 200
a = torch.randn(DIM, DIM, device="cuda", dtype=torch.float16)
b = torch.randn(DIM, DIM, device="cuda", dtype=torch.float16)

sm_stream = torch.cuda.Stream()
print(f"\nCUDA stream handle: 0x{sm_stream.cuda_stream:x}")


def bench_gemm_on_stream(label: str, n: int = N_ITERS) -> float:
    # Warmup
    with torch.cuda.stream(sm_stream):
        for _ in range(20):
            torch.mm(a, b)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.cuda.stream(sm_stream):
        for _ in range(n):
            torch.mm(a, b)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"  {label}: {ms:.3f} ms/iter")
    return ms


# ── Test 1: stream mask ───────────────────────────────────────────────────────
print("\n[Test 1: libsmctrl_set_stream_mask]")

print(f"\nApplying FULL mask (0 → {total}):")
apply_stream_mask(sm_stream.cuda_stream, 0, total)
t_full = bench_gemm_on_stream(f"full GPU ({total} TPCs)")

quarter = max(1, total // 4)
print(f"\nApplying 25% mask (0 → {quarter}):")
apply_stream_mask(sm_stream.cuda_stream, 0, quarter)
t_quarter = bench_gemm_on_stream(f"25% GPU  ({quarter} TPCs)")

print(f"\nRestoring FULL mask (0 → {total}):")
apply_stream_mask(sm_stream.cuda_stream, 0, total)
t_restore = bench_gemm_on_stream(f"restored ({total} TPCs)")

ratio = t_quarter / t_full
print(f"\n[STREAM MASK RESULT]")
print(f"  full={t_full:.3f} ms  quarter={t_quarter:.3f} ms  ratio={ratio:.2f}x")
if ratio > 1.5:
    print("  PASS: stream masking restricts SMs")
else:
    print("  FAIL: stream masking has no effect — masking does not work on this setup")
    print("        Likely cause: MPS virtual stream ignores TPC mask patch,")
    print("        or offset 0x51c is wrong for this CUDA driver version.")

# ── Test 2: global mask (fallback) ───────────────────────────────────────────
print("\n[Test 2: libsmctrl_set_global_mask (affects new streams, not default)]")
default_stream = torch.cuda.default_stream()
print(f"Default stream handle: 0x{default_stream.cuda_stream:x}")

# global mask — should affect any stream created after this call
print(f"\nApplying FULL global mask (0 → {total}):")
mask_full = make_mask(0, total)
lib.libsmctrl_set_global_mask(mask_full)
t_full_g = bench_gemm_on_stream(f"full GPU global ({total} TPCs)")

print(f"\nApplying 25% global mask (0 → {quarter}):")
mask_q = make_mask(0, quarter)
lib.libsmctrl_set_global_mask(mask_q)
t_quarter_g = bench_gemm_on_stream(f"25% GPU global ({quarter} TPCs)")

# Restore
lib.libsmctrl_set_global_mask(mask_full)

ratio_g = t_quarter_g / t_full_g
print(f"\n[GLOBAL MASK RESULT]")
print(f"  full={t_full_g:.3f} ms  quarter={t_quarter_g:.3f} ms  ratio={ratio_g:.2f}x")
if ratio_g > 1.5:
    print("  PASS: global masking restricts SMs")
else:
    print("  FAIL: global masking also has no effect")

print("\n[SUMMARY]")
print(f"  Stream mask: {'WORKS' if ratio > 1.5 else 'BROKEN'}")
print(f"  Global mask: {'WORKS' if ratio_g > 1.5 else 'BROKEN'}")
