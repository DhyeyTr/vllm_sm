"""CUDA graph + SM masking verification (standalone, no vLLM required).

Proves that libsmctrl stream masking applies at graph LAUNCH time, not
capture time — the same pattern shown in LithOS test_cudagraph.cu:

    libsmctrl_set_stream_mask(sm_stream, mask)
    cudaGraphLaunch(graph_exec, sm_stream)   # kernels obey mask

The graph is captured on sm_stream during setup; at replay time only
the mask is changed. Since PyTorch's CUDAGraph.replay() launches on the
capture stream, setting the mask on sm_stream before each replay is
sufficient for the masking to apply.

Expected output if masking works:
  full GPU  (42 TPCs): ~X.XXX ms/iter
  25% GPU   (10 TPCs): ~Y.YYY ms/iter   (should be ~3–4× slower)
  ratio: N.NNx → PASS if > 1.5

Run inside the Docker container:
  python3 /workspace/tests/sm_partition/test_cudagraph_masking.py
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

# ── Init CUDA context (required before TPC query) ─────────────────────────────
_ = torch.zeros(1, device="cuda")
torch.cuda.synchronize()

# ── Query total TPCs ──────────────────────────────────────────────────────────
n_tpcs = ctypes.c_uint32(0)
ret = lib.libsmctrl_get_tpc_info_cuda(ctypes.byref(n_tpcs), 0)
if ret != 0 or n_tpcs.value == 0:
    print(f"ERROR: libsmctrl_get_tpc_info_cuda returned {ret}", file=sys.stderr)
    sys.exit(1)
total = n_tpcs.value
quarter = max(1, total // 4)
print(f"Total TPCs: {total}  |  25% = {quarter} TPCs")


def _apply_mask(stream_handle: int, low: int, high: int) -> None:
    mask = ctypes.c_uint64(0)
    lib.libsmctrl_make_mask(ctypes.byref(mask), low, high)
    ret = lib.libsmctrl_set_stream_mask(ctypes.c_void_p(stream_handle), mask)
    if ret != 0:
        raise OSError(ret, f"libsmctrl_set_stream_mask returned {ret}")


# ── Compute-bound workload: 4096×4096 fp16 GEMM ───────────────────────────────
# Arithmetic intensity ~1370 FLOPS/byte → well above A6000 roofline (~390)
DIM = 4096
N_ITERS = 200
a = torch.randn(DIM, DIM, device="cuda", dtype=torch.float16)
b = torch.randn(DIM, DIM, device="cuda", dtype=torch.float16)

sm_stream = torch.cuda.Stream()
print(f"sm_stream handle: 0x{sm_stream.cuda_stream:x}")

# ── Capture GEMM as a CUDA graph on sm_stream ─────────────────────────────────
# Set full mask before capture so the warmup kernels run unrestricted.
_apply_mask(sm_stream.cuda_stream, 0, total)

with torch.cuda.stream(sm_stream):
    for _ in range(20):          # required warmup before graph capture
        torch.mm(a, b)
torch.cuda.synchronize()

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=sm_stream):
    out = torch.mm(a, b)

print("Graph captured on sm_stream.")


def _bench(label: str, n: int = N_ITERS) -> float:
    """Replay graph n times and return mean ms/iter.

    PyTorch's CUDAGraph.replay() re-launches on the capture stream (sm_stream).
    Setting the mask on sm_stream before calling replay() is what makes the
    restriction take effect — no re-capture is needed.
    """
    for _ in range(10):      # short warmup at new mask level
        g.replay()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n):
        g.replay()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"  {label}: {ms:.3f} ms/iter")
    return ms


def test_cudagraph_sm_masking() -> None:
    print("\n[CUDA graph SM masking test]")
    print(f"Workload: {DIM}×{DIM} fp16 GEMM, {N_ITERS} graph replays per measurement\n")

    _apply_mask(sm_stream.cuda_stream, 0, total)
    t_full = _bench(f"full GPU  ({total} TPCs)")

    _apply_mask(sm_stream.cuda_stream, 0, quarter)
    t_quarter = _bench(f"25% GPU   ({quarter} TPCs)")

    _apply_mask(sm_stream.cuda_stream, 0, total)
    t_restore = _bench(f"restored  ({total} TPCs)")

    ratio = t_quarter / t_full
    print(f"\nfull={t_full:.3f} ms  quarter={t_quarter:.3f} ms  "
          f"restored={t_restore:.3f} ms  ratio={ratio:.2f}×")

    assert ratio > 1.5, (
        f"FAIL: expected ≥1.5× slowdown at 25% SMs via graph replay, "
        f"got {ratio:.2f}×\n"
        f"  The mask is not being applied to CUDA graph replay.\n"
        f"  Possible cause: graph not captured on sm_stream (capture stream "
        f"must match the stream whose mask is being set).")

    assert t_restore < t_quarter * 0.75, (
        f"FAIL: expected recovery after restoring full mask, "
        f"got {t_restore:.3f} ms vs {t_quarter:.3f} ms restricted.")

    print("\nPASS: SM masking applies correctly through CUDA graph replay.")
    print("      Mask can be changed between replays without re-capturing the graph.")


if __name__ == "__main__":
    test_cudagraph_sm_masking()
