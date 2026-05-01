"""libsmctrl ctypes wrapper for runtime SM (TPC) partitioning."""
import ctypes
import os
from pathlib import Path

_DEFAULT_LIB = Path(__file__).parents[3] / "libsmctrl/build/libsmctrl.so"


class SMController:
    """Wraps libsmctrl to set the TPC mask on a dedicated non-default CUDA stream."""

    def __init__(self) -> None:
        path = os.environ.get("LIBSMCTRL_PATH", str(_DEFAULT_LIB))
        self._lib = ctypes.CDLL(path)

        self._lib.libsmctrl_set_stream_mask.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64]
        self._lib.libsmctrl_set_stream_mask.restype = ctypes.c_int

        self._lib.libsmctrl_set_global_mask.argtypes = [ctypes.c_uint64]
        self._lib.libsmctrl_set_global_mask.restype = None

        self._lib.libsmctrl_make_mask.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32]
        self._lib.libsmctrl_make_mask.restype = ctypes.c_int

        self._lib.libsmctrl_get_tpc_info_cuda.argtypes = [
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int]
        self._lib.libsmctrl_get_tpc_info_cuda.restype = ctypes.c_int

        n = ctypes.c_uint32(0)
        ret = self._lib.libsmctrl_get_tpc_info_cuda(ctypes.byref(n), 0)
        if ret != 0 or n.value == 0:
            raise RuntimeError(
                f"libsmctrl_get_tpc_info_cuda failed (ret={ret}). "
                "Is a CUDA context initialised before creating SMController?")
        self.total_tpcs: int = n.value
        self._last_low: int = 0
        self._last_high: int = self.total_tpcs
        self._stream_handle: int = 0  # set via update_stream() once stream exists

    def update_stream(self, stream_handle: int) -> None:
        """Register the dedicated non-default CUDA stream and apply current mask."""
        self._stream_handle = stream_handle
        self.set_tpc_range(self._last_low, self._last_high)

    def set_tpc_range(self, low: int, high: int) -> None:
        """Enable TPCs [low, high). Uses stream mask if stream registered, else global."""
        low  = max(0, min(low,  self.total_tpcs - 1))
        high = max(low + 1, min(high, self.total_tpcs))
        mask = ctypes.c_uint64(0)
        self._lib.libsmctrl_make_mask(ctypes.byref(mask), low, high)
        if self._stream_handle != 0:
            ret = self._lib.libsmctrl_set_stream_mask(
                ctypes.c_void_p(self._stream_handle), mask)
            if ret != 0:
                raise OSError(ret, f"libsmctrl_set_stream_mask returned {ret}")
        else:
            self._lib.libsmctrl_set_global_mask(mask)
        self._last_low, self._last_high = low, high

    def changed(self, low: int, high: int) -> bool:
        """True if (low, high) differs from the last applied range."""
        return (low, high) != (self._last_low, self._last_high)


_instance: "SMController | None" = None


def get_controller() -> "SMController | None":
    """Return the process-level SMController singleton.

    Returns None (no-op) unless VLLM_SM_PARTITION_SHM is set, so the code
    path is zero-overhead when SM partitioning is disabled.
    """
    global _instance
    if not os.environ.get("VLLM_SM_PARTITION_SHM"):
        return None
    if _instance is None:
        _instance = SMController()
    return _instance