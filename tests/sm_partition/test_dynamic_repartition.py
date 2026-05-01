"""Integration test: SM partitions change at runtime without restarting vLLM.

Uses vllm.LLM offline API (not an HTTP server) so:
 - All prompts are fed to generate() at once — vLLM batches them in one or
   a few prefill steps, making the workload compute-bound.
 - No HTTP / FastAPI overhead masking the GPU time.
 - No MPS daemon required.

Why 32 long prompts?
  Prefill at batch=32, seq≈480 has arithmetic intensity ~10,000 FLOPS/byte,
  well above the A6000 roofline (~390). The workload is fully compute-bound,
  so TPC restriction produces a clear ~4× latency increase.

Run:
  python3 tests/sm_partition/test_dynamic_repartition.py
  # or
  pytest tests/sm_partition/test_dynamic_repartition.py -s
"""
import os
import sys
import time

SHM_NAME  = "vllm_sm_test"
MODEL     = "facebook/opt-1.3b"
N_PROMPTS = 32

# Must be set before importing vllm so worker processes inherit it
os.environ.setdefault("VLLM_SM_PARTITION_SHM", SHM_NAME)

from vllm import LLM, SamplingParams                          # noqa: E402
from vllm.sm_partition.shm_control import SMPartitionControl  # noqa: E402

# ~480 tokens: long enough to be compute-bound during prefill
_BASE = (
    "The quick brown fox jumps over the lazy dog near the river bank. "
    "Scientists have discovered that quantum entanglement allows particles "
    "to be correlated across large distances instantaneously. "
    "The global economy is influenced by many factors including trade policy, "
    "technological innovation, and geopolitical stability. "
)
LONG_PROMPT = (_BASE * 8).strip()


def _run(llm: LLM, params: SamplingParams, n: int = N_PROMPTS) -> float:
    """Return wall-clock seconds for generate() over n compute-bound prompts."""
    prompts = [LONG_PROMPT + f" Request {i}." for i in range(n)]
    t0 = time.perf_counter()
    llm.generate(prompts, params)
    return time.perf_counter() - t0


def test_dynamic_sm_repartition() -> None:
    ctrl = SMPartitionControl(SHM_NAME)
    ctrl.set_fraction(0.0, 1.0)

    llm = LLM(
        model=MODEL,
        enforce_eager=True,             # no CUDA graphs; mask takes effect each step
        gpu_memory_utilization=0.45,
        max_num_batched_tokens=16384,   # fit all 32×480 tokens in one prefill step
        enable_prefix_caching=False,    # prevent cache hits from hiding SM effect
    )
    params = SamplingParams(max_tokens=16, temperature=0.0)

    try:
        # ── Warmup ───────────────────────────────────────────────────────
        print("\nWarming up...")
        _run(llm, params, n=4)

        # ── Baseline: full GPU (42 TPCs) ──────────────────────────────────
        ctrl.set_fraction(0.0, 1.0)
        time.sleep(0.5)
        t_full = _run(llm, params)
        print(f"Full GPU  (100%): {t_full * 1000:.0f} ms for {N_PROMPTS} prompts")

        # ── Restrict to ~25% of TPCs (~10 TPCs) ──────────────────────────
        ctrl.set_fraction(0.0, 0.25)
        time.sleep(0.5)
        _run(llm, params, n=4)   # flush in-flight work, warm new mask
        t_quarter = _run(llm, params)
        print(f"Quarter GPU (25%): {t_quarter * 1000:.0f} ms for {N_PROMPTS} prompts")

        # ── Restore to full GPU ───────────────────────────────────────────
        ctrl.set_fraction(0.0, 1.0)
        time.sleep(0.5)
        _run(llm, params, n=4)
        t_restore = _run(llm, params)
        print(f"Restored  (100%): {t_restore * 1000:.0f} ms for {N_PROMPTS} prompts")

        assert t_quarter > t_full * 1.5, (
            f"Expected ≥50% higher time at 25% SM, got "
            f"{t_quarter * 1000:.0f} ms vs {t_full * 1000:.0f} ms baseline")
        assert t_restore < t_quarter * 0.75, (
            f"Expected time to recover (≤75% of restricted) after restore, got "
            f"{t_restore * 1000:.0f} ms vs {t_quarter * 1000:.0f} ms")

        print("\nPASS: dynamic SM repartitioning verified")
    finally:
        ctrl.close()


if __name__ == "__main__":
    test_dynamic_sm_repartition()
