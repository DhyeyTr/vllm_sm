"""Unit tests for SM partition control plane — no GPU required.

Run: pytest tests/sm_partition/test_unit.py -v
"""
import ctypes
import os

import pytest
from unittest.mock import MagicMock, patch


def test_shm_roundtrip():
    """Control writes fractions; reader converts them to correct TPC integers."""
    from vllm.sm_partition.shm_control import SMPartitionControl, SMPartitionReader

    ctrl = SMPartitionControl("_test_unit_shm", total_tpcs=42)
    reader = SMPartitionReader("_test_unit_shm", total_tpcs=42)
    try:
        ctrl.set_fraction(0.0, 0.6)
        low, high = reader.get_range()
        assert low == 0 and high == 25, f"expected (0, 25), got ({low}, {high})"

        ctrl.set_fraction(0.4, 1.0)
        low, high = reader.get_range()
        assert low == 16 and high == 42, f"expected (16, 42), got ({low}, {high})"

        # Degenerate: both fractions at zero → must still yield low < high
        ctrl.set_fraction(0.0, 0.0)
        low, high = reader.get_range()
        assert high > low, "get_range() must always return low < high"
    finally:
        reader.close()
        ctrl.close()


def test_sm_controller_calls_libsmctrl():
    """SMController wires up ctypes correctly and delegates to libsmctrl."""
    mock_lib = MagicMock()

    def _fake_tpc_info(ptr, dev):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)).contents.value = 42
        return 0

    mock_lib.libsmctrl_get_tpc_info_cuda.side_effect = _fake_tpc_info
    mock_lib.libsmctrl_make_mask.return_value = 0
    mock_lib.libsmctrl_set_stream_mask.return_value = 0

    with patch("ctypes.CDLL", return_value=mock_lib), \
         patch("torch.cuda.current_stream") as mock_stream:
        mock_stream.return_value.cuda_stream = 0xDEADBEEF

        import importlib
        import vllm.sm_partition.controller as mod
        importlib.reload(mod)

        ctrl = mod.SMController()
        assert ctrl.total_tpcs == 42

        ctrl.set_tpc_range(0, 25)
        mock_lib.libsmctrl_make_mask.assert_called_once()
        mock_lib.libsmctrl_set_stream_mask.assert_called_once()

        assert ctrl._last_low == 0 and ctrl._last_high == 25
        assert not ctrl.changed(0, 25)
        assert ctrl.changed(0, 30)


def test_get_controller_disabled_without_env():
    """get_controller() returns None when VLLM_SM_PARTITION_SHM is unset."""
    import importlib
    import vllm.sm_partition.controller as mod
    importlib.reload(mod)  # reset singleton

    saved = os.environ.pop("VLLM_SM_PARTITION_SHM", None)
    try:
        result = mod.get_controller()
        assert result is None
    finally:
        if saved is not None:
            os.environ["VLLM_SM_PARTITION_SHM"] = saved
