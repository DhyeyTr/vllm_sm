"""Integration test: SM partitions change at runtime without restarting vLLM.

Prerequisites:
  - MPS daemon running  (bash /path/to/BulletServe/scripts/start_mps.sh)
  - libsmctrl.so built
  - LIBSMCTRL_PATH set if libsmctrl.so is not at the default location

Run:
  python tests/sm_partition/test_dynamic_repartition.py
  # or
  pytest tests/sm_partition/test_dynamic_repartition.py -s

Why 32 concurrent prefill-heavy requests?
  Decode at batch=1 is memory-bandwidth bound — SM count doesn't matter.
  Prefill with long prompts is O(n^2*d) compute vs O(n*d) memory per layer.
  At N=32, 480-token prompts: arithmetic intensity ~1280 FLOPS/byte >> A6000
  roofline (~390), so the prefill step is fully compute-bound and TPC restriction
  produces a clear ~4× latency increase.
  --max-num-batched-tokens 16384 ensures all 32 × 480 = 15360 tokens go through
  in a single forward pass so the batch is not split.
"""
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

SHM_NAME     = "vllm_sm_test"
MODEL        = "facebook/opt-1.3b"
PORT         = 18765
N_CONCURRENT = 32   # forces compute-bound prefill batch on A6000

# ~480 tokens — long enough to be compute-bound during prefill
_BASE = (
    "The quick brown fox jumps over the lazy dog near the river bank. "
    "Scientists have discovered that quantum entanglement allows particles "
    "to be correlated across large distances instantaneously. "
    "The global economy is influenced by many factors including trade policy, "
    "technological innovation, and geopolitical stability. "
)
LONG_PROMPT = (_BASE * 8).strip()


def _wait_for_server(timeout: int = 180) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(
                f"http://localhost:{PORT}/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError("vLLM server did not start within timeout")


def _send_one(prompt: str) -> None:
    payload = json.dumps({
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 16,   # minimal decode; workload is prefill-dominated
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        f"http://localhost:{PORT}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    urllib.request.urlopen(req, timeout=120).read()


def _time_batch(n: int = N_CONCURRENT) -> float:
    """Return total wall-clock seconds for n concurrent prefill requests.

    All n requests are fired simultaneously so vLLM batches them into one
    (or very few) forward passes. With SM restriction, those passes take
    proportionally longer — the total wall time reflects compute throughput.
    Each prompt is unique to defeat prefix caching.
    """
    prompts = [LONG_PROMPT + f" Request number {i}." for i in range(n)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futures = [ex.submit(_send_one, p) for p in prompts]
        for f in concurrent.futures.as_completed(futures):
            f.result()   # re-raise on error
    return time.perf_counter() - t0   # total wall time, not per-request


def _warmup(n: int = 4) -> None:
    """Sequential warmup requests to flush CUDA JIT / first-step overhead."""
    for i in range(n):
        _send_one(LONG_PROMPT + f" Warmup {i}.")


def test_dynamic_sm_repartition() -> None:
    from vllm.sm_partition.shm_control import SMPartitionControl

    ctrl = SMPartitionControl(SHM_NAME)
    ctrl.set_fraction(0.0, 1.0)   # start: full GPU

    env = {
        **os.environ,
        "VLLM_SM_PARTITION_SHM": SHM_NAME,
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "100",
    }
    if "LIBSMCTRL_PATH" not in env:
        default = os.path.join(
            os.path.dirname(__file__), "../..",
            "libsmctrl/build/libsmctrl.so")
        env["LIBSMCTRL_PATH"] = os.path.abspath(default)

    server = subprocess.Popen(
        [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", MODEL,
            "--port", str(PORT),
            "--enforce-eager",
            "--gpu-memory-utilization", "0.45",
            "--max-num-batched-tokens", "16384",   # fit all 32×480 in one step
            "--no-enable-prefix-caching",           # prevent cache hits masking SM effect
        ],
        env=env,
    )

    try:
        _wait_for_server()

        # ── Warmup ───────────────────────────────────────────────────────
        print("\nWarming up...")
        _warmup(4)

        # ── Baseline: full GPU (42 TPCs on A6000) ────────────────────────
        ctrl.set_fraction(0.0, 1.0)
        time.sleep(1.0)
        t_full = _time_batch()
        print(f"Full GPU  (100%): {t_full * 1000:.0f} ms total for {N_CONCURRENT} reqs")

        # ── Reduce to ~25% of TPCs (~10 TPCs) ────────────────────────────
        ctrl.set_fraction(0.0, 0.25)
        time.sleep(1.0)
        _warmup(4)
        t_quarter = _time_batch()
        print(f"Quarter GPU (25%): {t_quarter * 1000:.0f} ms total for {N_CONCURRENT} reqs")

        # ── Restore to full GPU ───────────────────────────────────────────
        ctrl.set_fraction(0.0, 1.0)
        time.sleep(1.0)
        _warmup(4)
        t_restore = _time_batch()
        print(f"Restored  (100%): {t_restore * 1000:.0f} ms total for {N_CONCURRENT} reqs")

        assert t_quarter > t_full * 1.5, (
            f"Expected ≥50% higher total time at 25% SM, got "
            f"{t_quarter * 1000:.0f} ms vs {t_full * 1000:.0f} ms baseline")
        assert t_restore < t_quarter * 0.75, (
            f"Expected total time to recover (≤75% of restricted) after restore, got "
            f"{t_restore * 1000:.0f} ms vs {t_quarter * 1000:.0f} ms")

        print("\nPASS: dynamic SM repartitioning verified")
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=15)
        ctrl.close()


if __name__ == "__main__":
    test_dynamic_sm_repartition()
