"""Integration test: Colocated models with SM partitions changed at runtime using kvcached.

Uses two online OpenAI-compatible APIs (RemoteOpenAIServer) on the same GPU.
Verifies that SM partitioning works for colocation by setting disjoint SM masks,
and tests dynamically reducing the partition of one model while requests are in-flight.
Instead of static gpu-memory-utilization, this test uses kvcached for elastic memory allocation.

Run:
  pytest tests/sm_partition/test_colocated_kvcached.py -s
"""

import asyncio
import time

import httpx
import pytest
import pytest_asyncio

from tests.utils import RemoteOpenAIServer

# Distinct shared memory namespaces for the two colocated models for SM partition
SHM_NAME_1 = "vllm_sm_test_llama"
SHM_NAME_2 = "vllm_sm_test_e5"

MODEL_1 = "meta-llama/Meta-Llama-3-8B"
MODEL_2 = "intfloat/e5-base-v2"  # Embedding model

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
def server1():
    """Server for Model 1: Elastic memory via kvcached, constrained by SHM_NAME_1."""
    args = [
        "--max-num-seqs",
        "256",
        "--dtype",
        "float16",
        "--tensor-parallel-size",
        "1",
        "--enable-prefix-caching",
    ]
    env = {
        "VLLM_SM_PARTITION_SHM": SHM_NAME_1,
        "ENABLE_KVCACHED": "true",
        "KVCACHED_AUTOPATCH": "1",
        "KVCACHED_IPC_NAME": "kvcached_instance_1",
        "VLLM_USE_V1": "1",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
    }
    with RemoteOpenAIServer(
        MODEL_1,
        args,
        env_dict=env,
    ) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def server2():
    """Server for Model 2: Elastic memory via kvcached, constrained by SHM_NAME_2."""
    args = [
        "--max-num-seqs",
        "256",
        "--dtype",
        "float16",
        "--tensor-parallel-size",
        "1",
    ]
    env = {
        "VLLM_SM_PARTITION_SHM": SHM_NAME_2,
        "ENABLE_KVCACHED": "true",
        "KVCACHED_AUTOPATCH": "1",
        "KVCACHED_IPC_NAME": "kvcached_instance_2",
        "VLLM_USE_V1": "1",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
    }
    with RemoteOpenAIServer(
        MODEL_2,
        args,
        env_dict=env,
    ) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client1(server1):
    async with server1.get_async_client() as async_client:
        yield async_client


@pytest_asyncio.fixture
async def client2(server2):
    async with server2.get_async_client() as async_client:
        yield async_client


async def _run(client, model: str, n: int = N_PROMPTS) -> float:
    """Return wall-clock seconds for n concurrent completion/embedding requests."""
    prompts = [LONG_PROMPT + f" Request {i}." for i in range(n)]
    t0 = time.perf_counter()
    if model == MODEL_1:
        await asyncio.gather(
            *[
                client.completions.create(
                    model=model,
                    prompt=p,
                    max_tokens=16,
                    temperature=0.0,
                )
                for p in prompts
            ]
        )
    else:
        await asyncio.gather(
            *[
                client.embeddings.create(
                    model=model,
                    input=p,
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
async def test_colocated_dynamic_sm_repartition_kvcached(
    server1, server2, client1, client2
) -> None:
    # ── Warmup ───────────────────────────────────────────────────────
    print("\nWarming up both colocated models (elastic memory)...")
    await asyncio.gather(
        _set_sm_fraction(server1, 0.0, 0.7),
        _set_sm_fraction(server2, 0.7, 1.0),
    )
    # Use full N_PROMPTS to ensure CUDA graphs for this batch size are captured
    # and prefix cache is populated for both models.
    await asyncio.gather(
        _run(client1, MODEL_1, n=N_PROMPTS), _run(client2, MODEL_2, n=N_PROMPTS)
    )

    # ── Baseline: Colocated at 70% / 30% ──────────────────────────────
    print("\nRunning baseline: Llama (70% SM) + E5 (30% SM)...")

    # We await both models processing batches concurrently
    t_llama_70, t_e5_30 = await asyncio.gather(
        _run(client1, MODEL_1), _run(client2, MODEL_2)
    )

    print(f"Llama (70% SM): {t_llama_70 * 1000:.0f} ms for {N_PROMPTS} prompts")
    print(f"E5    (30% SM): {t_e5_30 * 1000:.0f} ms for {N_PROMPTS} prompts")

    # ── Dynamic Update During Inference ───────────────────────────────
    print(
        "\nDynamically reducing Llama SM partition (70% -> 50%) while requests are in flight..."
    )

    # Start a slightly larger workload as background tasks
    task_llama = asyncio.create_task(_run(client1, MODEL_1, n=N_PROMPTS * 2))
    task_opt = asyncio.create_task(_run(client2, MODEL_2, n=N_PROMPTS * 2))

    # Give the prefill phase 0.5s to saturate the SM compute units
    await asyncio.sleep(0.5)

    # Shrink Llama's partition on the fly
    await _set_sm_fraction(server1, 0.0, 0.5)
    print(" -> Llama SM partition dynamically updated to 50%.")

    # Wait for the in-flight tasks to finish
    t_llama_dyn, t_opt_dyn = await asyncio.gather(task_llama, task_opt)
    print(
        f"Llama (Dynamic 70%->50%): {t_llama_dyn * 1000:.0f} ms for {N_PROMPTS * 2} prompts"
    )
    print(
        f"E5    (Static 30%):       {t_opt_dyn * 1000:.0f} ms for {N_PROMPTS * 2} prompts"
    )

    # ── Verify New Static Baseline ────────────────────────────────────
    print("\nRunning pure 50% Llama workload to verify performance drop...")
    # Flush trailing blocks and warm up the 50% mask
    await _run(client1, MODEL_1, n=4)

    t_llama_50 = await _run(client1, MODEL_1)
    print(f"Llama (50% SM): {t_llama_50 * 1000:.0f} ms for {N_PROMPTS} prompts")

    # ── Assertions ────────────────────────────────────────────────────
    assert t_llama_50 > t_llama_70 * 1.15, (
        f"Expected slower time at 50% SM vs 70% SM baseline, got "
        f"{t_llama_50 * 1000:.0f} ms vs {t_llama_70 * 1000:.0f} ms"
    )

    print(
        "\nPASS: Colocated dynamic SM repartitioning verified successfully with kvcached"
    )
