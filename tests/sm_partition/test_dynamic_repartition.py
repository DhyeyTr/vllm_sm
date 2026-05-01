"""Integration test: SM partitions change at runtime without restarting vLLM.

Prerequisites:
  - MPS daemon running  (bash /path/to/BulletServe/scripts/start_mps.sh)
  - libsmctrl.so built  (make -C /path/to/BulletServe/csrc build)
  - vLLM installed in editable mode  (pip install -e . --no-build-isolation)
  - LIBSMCTRL_PATH set if libsmctrl.so is not at the default location

Run:
  python tests/sm_partition/test_dynamic_repartition.py
  # or
  pytest tests/sm_partition/test_dynamic_repartition.py -s
"""
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

SHM_NAME = "vllm_sm_test"
MODEL    = "facebook/opt-125m"
PORT     = 18765


def _wait_for_server(timeout: int = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(
                f"http://localhost:{PORT}/health", timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise TimeoutError("vLLM server did not start within timeout")


def _time_requests(n: int = 5) -> float:
    """Return mean seconds-per-request for n completions."""
    payload = json.dumps({
        "model": MODEL, "prompt": "The capital of France is",
        "max_tokens": 32, "temperature": 0.0,
    }).encode()
    t0 = time.perf_counter()
    for _ in range(n):
        req = urllib.request.Request(
            f"http://localhost:{PORT}/v1/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=60).read()
    return (time.perf_counter() - t0) / n


def test_dynamic_sm_repartition() -> None:
    from vllm.sm_partition.shm_control import SMPartitionControl

    ctrl = SMPartitionControl(SHM_NAME)
    ctrl.set_fraction(0.0, 1.0)  # start: full GPU

    env = {
        **os.environ,
        "VLLM_SM_PARTITION_SHM": SHM_NAME,
        "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": "100",
    }
    if "LIBSMCTRL_PATH" not in env:
        # Default location relative to this repo
        default = os.path.join(
            os.path.dirname(__file__), "../../..",
            "BulletServe/csrc/build/libsmctrl.so")
        env["LIBSMCTRL_PATH"] = os.path.abspath(default)

    server = subprocess.Popen(
        [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", MODEL,
            "--port", str(PORT),
            "--enforce-eager",           # mask takes effect immediately
            "--gpu-memory-utilization", "0.45",
        ],
        env=env,
    )

    try:
        _wait_for_server()

        # ── Baseline: full GPU (42 TPCs on A6000) ──────────────────────────
        t_full = _time_requests(5)
        print(f"\nFull GPU  (100%): {t_full * 1000:.1f} ms/req")

        # ── Reduce to ~25% of TPCs ─────────────────────────────────────────
        ctrl.set_fraction(0.0, 0.25)
        time.sleep(0.2)  # next forward picks it up
        t_quarter = _time_requests(5)
        print(f"Quarter GPU (25%): {t_quarter * 1000:.1f} ms/req")

        # ── Restore to full GPU ────────────────────────────────────────────
        ctrl.set_fraction(0.0, 1.0)
        time.sleep(0.2)
        t_restore = _time_requests(5)
        print(f"Restored  (100%): {t_restore * 1000:.1f} ms/req")

        assert t_quarter > t_full * 1.3, (
            f"Expected higher latency at 25% SM, got "
            f"{t_quarter * 1000:.1f} ms vs {t_full * 1000:.1f} ms baseline")
        assert t_restore < t_quarter * 0.85, (
            f"Expected latency to recover after restore, got "
            f"{t_restore * 1000:.1f} ms vs {t_quarter * 1000:.1f} ms")

        print("\nPASS: dynamic SM repartitioning verified")
    finally:
        server.send_signal(signal.SIGTERM)
        server.wait(timeout=15)
        ctrl.close()


if __name__ == "__main__":
    test_dynamic_sm_repartition()
