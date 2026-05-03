# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import os as _os
import weakref as _weakref
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import torch
import gc

import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.compilation.monitor import validate_cudagraph_capturing_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.forward_context import BatchDescriptor, get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.offloader.base import get_offloader
from vllm.platforms import current_platform
from vllm.sm_partition.controller import get_controller as _get_sm_ctrl
from vllm.sm_partition.shm_control import SMPartitionReader as _SMReader
from vllm.utils.torch_utils import current_stream, weak_ref_tensors

logger = init_logger(__name__)

_sm_reader: "_SMReader | None" = None
_last_sm_range: "tuple[int, int] | None" = None

_all_wrappers: "list[_weakref.ref[CUDAGraphWrapper]]" = []


def clear_all_graph_entries() -> None:
    """Clear every CUDAGraphWrapper's entry cache and rotate to a fresh graph pool.

    Rotating the pool is required for recapture correctness. When old CUDAGraph
    objects are destroyed (use_count → 0 for their pool blocks), those "dead"
    blocks remain in PyTorch's pool tracking structures. If the same pool handle
    is reused for new captures, capture_begin iterates over the pool and asserts
    use_count > 0 for every block — failing on the stale zero-count blocks.
    Giving all wrappers a new pool handle means new captures go into a clean,
    empty pool while old graphs hold the old handle until they are GC'd.
    """
    new_pool = torch.cuda.graph_pool_handle()
    for ref in list(_all_wrappers):
        wrapper = ref()
        if wrapper is not None:
            for entry in wrapper.concrete_cudagraph_entries.values():
                entry.cudagraph = None  # free old CUDAGraph objects promptly
            wrapper.concrete_cudagraph_entries.clear()
            if wrapper.graph_pool is not None:
                wrapper.graph_pool = new_pool


def _read_sm_range(ctrl) -> "tuple[int, int]":
    """Read the current TPC range from shared memory."""
    global _sm_reader
    shm_name = _os.environ.get("VLLM_SM_PARTITION_SHM")
    if not shm_name:
        return (0, ctrl.total_tpcs)
    if _sm_reader is None:
        _sm_reader = _SMReader(shm_name, ctrl.total_tpcs)
    return _sm_reader.get_range()


def _apply_sm_mask(ctrl) -> "tuple[int, int]":
    """Apply the current shm TPC range to the active CUDA stream. Returns (low, high).

    Skips the libsmctrl write when the range is unchanged to avoid a hardware
    race: writing to the stream struct while kernels from the previous layer are
    still executing can corrupt dispatch if the new mask disables those TPCs.
    """
    low, high = _read_sm_range(ctrl)
    if ctrl.changed(low, high):
        logger.debug(
            "_apply_sm_mask: range changed (%d,%d) → (%d,%d), writing stream mask",
            ctrl._last_low,
            ctrl._last_high,
            low,
            high,
        )
        ctrl.set_tpc_range(low, high)
    return low, high


@dataclasses.dataclass(frozen=True)
class CUDAGraphStat:
    num_unpadded_tokens: int
    num_padded_tokens: int
    num_paddings: int
    runtime_mode: str


class CUDAGraphLogging:
    """Aggregate and log cudagraph metrics"""

    COLUMN_HEADERS = [
        "Unpadded Tokens",
        "Padded Tokens",
        "Num Paddings",
        "Runtime Mode",
        "Count",
    ]

    def __init__(
        self, cg_mode: CUDAGraphMode, cg_capture_sizes: list[int] | None
    ) -> None:
        self.reset()
        self.cg_mode = str(cg_mode)
        self.cg_capture_sizes = str(cg_capture_sizes or [])

        self.settings_header = (
            "**CUDAGraph Config Settings:**\n\n"
            f"- Mode: {self.cg_mode}\n"
            f"- Capture sizes: {self.cg_capture_sizes}\n\n"
            "**CUDAGraph Stats:**\n\n"
        )

    def reset(self) -> None:
        self.stats: list[CUDAGraphStat] = []

    def observe(self, cudagraph_stat: CUDAGraphStat) -> None:
        self.stats.append(cudagraph_stat)

    def generate_metric_table(self) -> str:
        stats_counts = Counter(self.stats)

        # Convert stats to rows of strings, in descending order of observed frequencies
        rows = []
        for stat, count in sorted(
            stats_counts.items(), key=lambda item: item[1], reverse=True
        ):
            rows.append(
                [
                    str(stat.num_unpadded_tokens),
                    str(stat.num_padded_tokens),
                    str(stat.num_paddings),
                    stat.runtime_mode,
                    str(count),
                ]
            )

        # Calculate column widths (max of header and data)
        col_widths = []
        for i, header_text in enumerate(self.COLUMN_HEADERS):
            max_width = len(header_text)
            for row in rows:
                max_width = max(max_width, len(row[i]))
            col_widths.append(max_width)

        table_header_list = [
            h.ljust(w) for h, w in zip(self.COLUMN_HEADERS, col_widths)
        ]
        table_header = "| " + " | ".join(table_header_list) + " |\n"

        table_separator = "|" + "|".join("-" * (w + 2) for w in col_widths) + "|\n"

        # Create data rows with proper alignment
        data_rows = []
        for row in rows:
            formatted_row = [
                str(val).ljust(width) for val, width in zip(row, col_widths)
            ]
            data_rows.append("| " + " | ".join(formatted_row) + " |")

        return (
            self.settings_header
            + table_header
            + table_separator
            + "\n".join(data_rows)
            + "\n"
        )

    def log(self, log_fn: Callable[..., Any] = logger.info) -> None:
        if not self.stats:
            return
        log_fn(self.generate_metric_table())
        self.reset()


@dataclasses.dataclass
class CUDAGraphEntry:
    batch_descriptor: BatchDescriptor
    cudagraph: torch.cuda.CUDAGraph | None = None
    output: Any | None = None

    # for cudagraph debugging, track the input addresses
    # during capture, and check if they are the same during replay
    input_addresses: list[int] | None = None

    # TPC range active when this graph was captured; used to detect whether
    # the SM partition changed and a re-capture is needed.
    captured_sm_range: "tuple[int, int] | None" = None


@dataclasses.dataclass
class CUDAGraphOptions:
    debug_log_enable: bool = True
    gc_disable: bool = False
    weak_ref_output: bool = True


class CUDAGraphWrapper:
    """Wraps a runnable to add CUDA graph capturing and replaying ability. And
    provide attribute access to the underlying `runnable` via `__getattr__`.

    The workflow of this wrapper in the cudagraph dispatching is as follows:
    1. At initialization, a runtime mode is assigned to the wrapper (FULL or
    PIECEWISE).
    2. At runtime, the wrapper receives a runtime_mode and a
    batch_descriptor(key) from the forward context and blindly trust them
    for cudagraph dispatching.
    3. If runtime_mode is NONE or runtime_mode does not match the mode of the
    wrapper, just call the runnable directly.
    4. Otherwise, i.e., the runtime_mode matches the mode of the wrapper,
    the wrapper will perform cudagraph capture(if key does not exist, create
    a new entry and cache it) or replay (if key exists in the cache).

    Note: CUDAGraphWrapper does not store persistent buffers or copy any
    runtime inputs into that buffers for replay. We assume implementing them
    is done outside of the wrapper. That is because we do not make any
    assumption on the dynamic shape (batch size) of the runtime inputs, as a
    trade-off for staying orthogonal to compilation logic. Nevertheless,
    tracing and checking the input addresses to be consistent during replay is
    guaranteed when VLLM_LOGGING_LEVEL == "DEBUG".
    """

    def __init__(
        self,
        runnable: Callable[..., Any],
        vllm_config: VllmConfig,
        runtime_mode: CUDAGraphMode,
        cudagraph_options: CUDAGraphOptions | None = None,
    ) -> None:
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.runtime_mode = runtime_mode
        self.compilation_config = vllm_config.compilation_config

        self.first_run_finished = False
        self.is_debugging_mode = envs.VLLM_LOGGING_LEVEL == "DEBUG"

        # assert runtime_mode is not NONE(no cudagraph), otherwise, we don't
        # need to initialize a CUDAGraphWrapper.
        assert self.runtime_mode != CUDAGraphMode.NONE
        # TODO: in the future, if we want to use multiple
        # streams, it might not be safe to share a global pool.
        # only investigate this when we use multiple streams
        self.graph_pool = current_platform.get_global_graph_pool()

        if cudagraph_options is None:
            cudagraph_options = CUDAGraphOptions()
        self.cudagraph_options = cudagraph_options
        # the entries for different batch descriptors that we need to capture
        # cudagraphs for.
        self.concrete_cudagraph_entries: dict[BatchDescriptor, CUDAGraphEntry] = {}
        _all_wrappers.append(_weakref.ref(self))

    def __getattr__(self, key: str) -> Any:
        # allow accessing the attributes of the runnable.
        if hasattr(self.runnable, key):
            return getattr(self.runnable, key)
        raise AttributeError(
            f"Attribute {key} not exists in the runnable of "
            f"cudagraph wrapper: {self.runnable}"
        )

    def unwrap(self) -> Callable[..., Any]:
        # in case we need to access the original runnable.
        return self.runnable

    def __call__(self, *args: Any, **kwargs: Any) -> Any | None:
        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        cudagraph_runtime_mode = forward_context.cudagraph_runtime_mode

        if (
            cudagraph_runtime_mode == CUDAGraphMode.NONE
            or cudagraph_runtime_mode != self.runtime_mode
        ):
            # CUDAGraphMode.NONE could mean the profile run, a warmup run, or
            # running without cudagraphs.
            # We do not trigger capture/replay if the runtime mode is not
            # matches. This enables properly dispatching to the correct
            # CUDAGraphWrapper when nesting multiple instances with different
            # runtime modes.
            _ctrl = _get_sm_ctrl()
            if _ctrl is not None:
                if torch.cuda.is_current_stream_capturing():
                    logger.debug(
                        "Skipping _apply_sm_mask inside graph capture context "
                        "(mode=%s, wrapper=%s)",
                        cudagraph_runtime_mode,
                        self.runtime_mode.name,
                    )
                else:
                    _apply_sm_mask(_ctrl)
            return self.runnable(*args, **kwargs)

        assert batch_descriptor is not None
        if batch_descriptor not in self.concrete_cudagraph_entries:
            # create a new entry for this batch descriptor
            self.concrete_cudagraph_entries[batch_descriptor] = CUDAGraphEntry(
                batch_descriptor=batch_descriptor
            )

        entry = self.concrete_cudagraph_entries[batch_descriptor]

        if entry.cudagraph is None:
            if self.cudagraph_options.debug_log_enable:
                # Since we capture cudagraph for many different shapes and
                # capturing is fast, we don't need to log it for every
                # shape. E.g. we only log it for the first subgraph in
                # piecewise mode.
                logger.debug(
                    "Capturing a cudagraph on (%s,%s)",
                    self.runtime_mode.name,
                    entry.batch_descriptor,
                )
            # validate that cudagraph capturing is legal at this point.
            validate_cudagraph_capturing_enabled()

            input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            entry.input_addresses = input_addresses
            cudagraph = torch.cuda.CUDAGraph()

            with ExitStack() as stack:
                if self.cudagraph_options.gc_disable:
                    # during every model forward for piecewise cudagraph
                    # mode, we will capture many pieces of cudagraphs
                    # (roughly one per layer). running gc again and again
                    # across layers will make the cudagraph capture very slow.
                    # therefore, we only run gc for the first graph,
                    # and disable gc for the rest of the graphs.
                    stack.enter_context(patch("gc.collect", lambda: None))
                    stack.enter_context(patch("torch.cuda.empty_cache", lambda: None))

                if self.graph_pool is not None:
                    set_graph_pool_id(self.graph_pool)
                else:
                    set_graph_pool_id(current_platform.graph_pool_handle())

                # Sync offloader's copy stream before capture.
                # Ensure any pre-capture prefetches from offloader are complete.
                get_offloader().sync_prev_onload()

                # Apply SM mask BEFORE entering graph recording mode.
                # libsmctrl writes to the stream struct at a fixed offset; doing
                # so while the stream is in CUDA-graph recording mode can corrupt
                # CUDA's internal capture state, causing cudaErrorIllegalAddress.
                _ctrl = _get_sm_ctrl()
                if _ctrl is not None:
                    _apply_sm_mask(_ctrl)
                    entry.captured_sm_range = (_ctrl._last_low, _ctrl._last_high)
                    logger.debug(
                        "Baking SM range (%d, %d) into cudagraph (%s, %s)",
                        _ctrl._last_low,
                        _ctrl._last_high,
                        self.runtime_mode.name,
                        entry.batch_descriptor,
                    )

                # mind-exploding: carefully manage the reference and memory.
                with torch.cuda.graph(
                    cudagraph,
                    pool=self.graph_pool,
                    stream=current_stream(),
                ):
                    # `output` is managed by pytorch's cudagraph pool
                    output = self.runnable(*args, **kwargs)
                    # Join offloader's copy stream after forward to avoid
                    # unjoined stream error. The last layer's start_prefetch
                    # forks copy_stream, but wait_prefetch only happens in
                    # the next forward pass.
                    get_offloader().join_after_forward()
                    if self.cudagraph_options.weak_ref_output:
                        # by converting it to weak ref,
                        # the original `output` will immediately be released
                        # to save memory. It is only safe to do this for
                        # the last graph in piecewise cuadgraph mode, because
                        # the output of the last graph will not be used by
                        # any other cuda graph.
                        output = weak_ref_tensors(output)

            # here we always use weak ref for the output
            # to save memory
            entry.output = weak_ref_tensors(output)
            entry.cudagraph = cudagraph

            compilation_counter.num_cudagraph_captured += 1

            # important: we need to return the output, rather than
            # the weak ref of the output, so that pytorch can correctly
            # manage the memory during cuda graph capture
            return output

        if self.is_debugging_mode:
            # check if the input addresses are the same
            new_input_addresses = [
                x.data_ptr() for x in args if isinstance(x, torch.Tensor)
            ]
            assert new_input_addresses == entry.input_addresses, (
                f"Input addresses for cudagraphs are different "
                f"during replay. Expected {entry.input_addresses}, "
                f"got {new_input_addresses}"
            )

        # Sync offloader before replay - ensures any external dependencies
        # from pre-capture prefetches are satisfied.
        get_offloader().sync_prev_onload()

        _ctrl = _get_sm_ctrl()
        if _ctrl is not None:
            low, high = _read_sm_range(_ctrl)
            if entry.captured_sm_range is not None and entry.captured_sm_range != (
                low,
                high,
            ):
                # execute_model should have triggered re-capture before reaching
                # here. This branch is a safety net for any edge case that slips
                # through (e.g., partition changed mid-forward).
                logger.warning(
                    "SM range changed %s → %s without prior re-capture; "
                    "falling back to eager for this request.",
                    entry.captured_sm_range,
                    (low, high),
                )
                _apply_sm_mask(_ctrl)

                # We can clear the cached graph here

                clear_all_graph_entries()
                gc.collect()  # This shouldn't happen often so it won't slow down
                # inference

                return self.runnable(*args, **kwargs)
            # Only write to the stream struct if the range actually changed;
            # repeated writes while the previous mini-graph is still in flight
            # can corrupt dispatch when the mask disables active TPCs.
            if _ctrl.changed(low, high):
                _ctrl.set_tpc_range(low, high)

        entry.cudagraph.replay()
        return entry.output
