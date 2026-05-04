import asyncio
import time
import httpx
import pytest
from tests.utils import RemoteOpenAIServer

MODEL = "meta-llama/Meta-Llama-3-8B"
N_PROMPTS = 32
SHM_NAME = "vllm_sm_overhead_test"

# ~480 tokens to ensure we are compute-bound during prefill
_BASE = (
    "The quick brown fox jumps over the lazy dog near the river bank. "
    "Scientists have discovered that quantum entanglement allows particles "
    "to be correlated across large distances instantaneously. "
    "The global economy is influenced by many factors including trade policy. "
)
LONG_PROMPT = (_BASE * 8).strip()


async def _run_workload(client) -> float:
    """Perform a batch of requests and return wall-clock time."""
    prompts = [LONG_PROMPT + f" Request {i}." for i in range(N_PROMPTS)]
    t0 = time.perf_counter()
    await asyncio.gather(
        *[
            client.completions.create(
                model=MODEL,
                prompt=p,
                max_tokens=16,
                temperature=0.0,
            )
            for p in prompts
        ]
    )
    return time.perf_counter() - t0


async def _set_sm_fraction(server: RemoteOpenAIServer, low: float, high: float):
    transport = httpx.AsyncHTTPTransport(uds=server.uds) if server.uds else None
    async with httpx.AsyncClient(transport=transport, timeout=30.0) as http_client:
        response = await http_client.post(
            server.url_for("v1", "sm_partition"),
            json={"low_fraction": low, "high_fraction": high},
        )
    response.raise_for_status()


@pytest.mark.asyncio
async def test_sm_management_overhead():
    common_args = [
        "--gpu-memory-utilization",
        "0.8",
        "--max-num-seqs",
        "256",
        "--dtype",
        "float16",
    ]

    # ── Phase 1: Baseline (No SHM Management) ────────────────────────
    print("\n[1/2] Measuring baseline (Normal vLLM behavior)...")
    # Running without VLLM_SM_PARTITION_SHM disables the masking logic
    with RemoteOpenAIServer(MODEL, common_args) as server:
        async with server.get_async_client() as client:
            # Warmup: Capture CUDA graphs for batch size N_PROMPTS
            await _run_workload(client)

            # Measure
            t_baseline = await _run_workload(client)
            print(f"  -> Baseline: {t_baseline * 1000:.2f} ms")

    # ── Phase 2: SHM Enabled @ 100% ──────────────────────────────────
    print("\n[2/2] Measuring modified vLLM (SHM enabled at 100%)...")
    env = {"VLLM_SM_PARTITION_SHM": SHM_NAME}
    with RemoteOpenAIServer(MODEL, common_args, env_dict=env) as server:
        async with server.get_async_client() as client:
            # Explicitly set to 100% SMs
            await _set_sm_fraction(server, 0.0, 1.0)

            # Warmup: Ensure recapture completes and graphs are ready
            await _run_workload(client)

            # Measure
            t_shm_100 = await _run_workload(client)
            print(f"  -> SHM 100%: {t_shm_100 * 1000:.2f} ms")

    # ── Comparison ───────────────────────────────────────────────────
    diff_ms = (t_shm_100 - t_baseline) * 1000
    overhead_pct = (t_shm_100 / t_baseline - 1) * 100

    print("\n" + "=" * 40)
    print(f"Overhead Analysis for {N_PROMPTS} requests")
    print(f"Baseline (Normal): {t_baseline * 1000:.2f} ms")
    print(f"Modified (100% SM): {t_shm_100 * 1000:.2f} ms")
    print(f"Absolute Diff:      {diff_ms:.2f} ms")
    print(f"Relative Overhead:  {overhead_pct:.2f}%")
    print("=" * 40)

    # Assert that overhead is within a reasonable margin (e.g., < 2%)
    # since masking 100% should be nearly identical to no masking.
    assert overhead_pct < 2.0, f"Overhead too high: {overhead_pct:.2f}%"
