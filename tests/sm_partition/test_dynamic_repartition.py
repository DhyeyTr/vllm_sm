"""Integration test: SM partitions change at runtime without restarting vLLM.

Uses the online OpenAI-compatible API (RemoteOpenAIServer) so tests can hit
real HTTP endpoints. N concurrent completions requests are fired with
asyncio.gather to keep the server compute-bound during prefill.

Run:
  pytest tests/sm_partition/test_dynamic_repartition.py -s
"""

import asyncio
import time

import httpx
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer

SHM_NAME = "vllm_sm_test"
MODEL = "meta-llama/Meta-Llama-3-8B"
N_PROMPTS = 32

# ~480 tokens: long enough to be compute-bound during prefill
_BASE = (
    "The quick brown fox jumps over the lazy dog near the river bank. "
    "Scientists have discovered that quantum entanglement allows particles "
    "to be correlated across large distances instantaneously. "
    "The global economy is influenced by many factors including trade policy, "
    "technological innovation, and geopolitical stability. "
)
LONG_PROMPT = (_BASE * 8).strip()


@pytest.fixture(scope="module")
def server():
    args = [
        "--gpu-memory-utilization",
        "0.9",
        "--max-num-seqs",
        "256",
        "--dtype",
        "float16",
    ]
    with RemoteOpenAIServer(
        MODEL,
        args,
        env_dict={"VLLM_SM_PARTITION_SHM": SHM_NAME},
    ) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with server.get_async_client() as async_client:
        yield async_client


async def _run(client, n: int = N_PROMPTS) -> float:
    """Return wall-clock seconds for n concurrent completions requests."""
    prompts = [LONG_PROMPT + f" Request {i}." for i in range(n)]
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


async def _set_sm_fraction(server: RemoteOpenAIServer, low: float, high: float) -> None:
    transport = httpx.AsyncHTTPTransport(uds=server.uds) if server.uds else None
    async with httpx.AsyncClient(transport=transport, timeout=30.0) as http_client:
        response = await http_client.post(
            server.url_for("v1", "sm_partition"),
            json={"low_fraction": low, "high_fraction": high},
        )
    response.raise_for_status()


@pytest.mark.asyncio
async def test_dynamic_sm_repartition(server, client) -> None:
    # ── Warmup ───────────────────────────────────────────────────────
    print("\nWarming up...")
    await _set_sm_fraction(server, 0.0, 1.0)
    await _run(client, n=4)

    # ── Baseline: full GPU (42 TPCs) ──────────────────────────────────
    await _set_sm_fraction(server, 0.0, 1.0)
    time.sleep(0.5)
    t_full = await _run(client)
    print(f"Full GPU  (100%): {t_full * 1000:.0f} ms for {N_PROMPTS} prompts")

    # ── Restrict to ~25% of TPCs (~10 TPCs) ──────────────────────────
    await _set_sm_fraction(server, 0.0, 0.25)
    time.sleep(0.5)
    await _run(client, n=4)  # flush in-flight work, warm new mask
    t_quarter = await _run(client)
    print(f"Quarter GPU (25%): {t_quarter * 1000:.0f} ms for {N_PROMPTS} prompts")

    # ── Restore to full GPU ───────────────────────────────────────────
    await _set_sm_fraction(server, 0.0, 1.0)
    time.sleep(0.5)
    await _run(client, n=4)
    t_restore = await _run(client)
    print(f"Restored  (100%): {t_restore * 1000:.0f} ms for {N_PROMPTS} prompts")

    assert t_quarter > t_full * 1.5, (
        f"Expected ≥50% higher time at 25% SM, got "
        f"{t_quarter * 1000:.0f} ms vs {t_full * 1000:.0f} ms baseline"
    )
    assert t_restore < t_quarter * 0.75, (
        f"Expected time to recover (≤75% of restricted) after restore, got "
        f"{t_restore * 1000:.0f} ms vs {t_quarter * 1000:.0f} ms"
    )

    print("\nPASS: dynamic SM repartitioning verified")
