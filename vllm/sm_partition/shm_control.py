"""Shared-memory control plane for runtime SM partition changes.

Usage (control process):
    ctrl = SMPartitionControl("vllm_inst_a")
    ctrl.set_fraction(0.0, 0.6)   # instance A owns TPCs 0–60%
    ...
    ctrl.set_fraction(0.0, 0.4)   # shrink at runtime, no restart needed
    ctrl.close()

Usage (vLLM worker process — read-only):
    reader = SMPartitionReader("vllm_inst_a")
    low, high = reader.get_range()   # returns integer TPC indices
    reader.close()
"""

import numpy as np
from multiprocessing.shared_memory import SharedMemory

_DTYPE = np.float64  # two float64s: (low_frac, high_frac)
_SIZE = 2 * np.dtype(_DTYPE).itemsize  # 16 bytes


class SMPartitionControl:
    """Writer side: creates the shared memory segment and writes fractions."""

    def __init__(self, name: str, total_tpcs: int = 42) -> None:
        self.total_tpcs = total_tpcs
        try:
            self._shm = SharedMemory(name=name, create=False, size=_SIZE)
        except FileNotFoundError:
            self._shm = SharedMemory(name=name, create=True, size=_SIZE)
            self._arr = np.ndarray((2,), dtype=_DTYPE, buffer=self._shm.buf)
            self._arr[:] = [0.0, 1.0]  # Start with full GPU access
            return
        self._arr = np.ndarray((2,), dtype=_DTYPE, buffer=self._shm.buf)
        # Always reset to full GPU when the control process (Frontend)
        # starts up, even if attaching to a stale existing segment.
        self._arr[:] = [0.0, 1.0]

    def set_fraction(self, low_frac: float, high_frac: float) -> None:
        """Set the TPC allocation as fractions of total_tpcs.

        Example:
            set_fraction(0.0, 0.6)  → TPCs 0 .. floor(0.6 * total)
            set_fraction(0.6, 1.0)  → TPCs floor(0.6*total) .. total
        """
        self._arr[0] = max(0.0, min(1.0, low_frac))
        self._arr[1] = max(0.0, min(1.0, high_frac))

    def close(self) -> None:
        self._shm.close()
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass


class SMPartitionReader:
    """Reader side: attaches to an existing segment and returns TPC integers."""

    def __init__(self, name: str, total_tpcs: int = 42) -> None:
        self.total_tpcs = total_tpcs
        self._shm = SharedMemory(name=name, create=False, size=_SIZE)
        self._arr = np.ndarray((2,), dtype=_DTYPE, buffer=self._shm.buf)
        # Reader never owns the segment — writer calls unlink. Unregister so
        # that resource_tracker doesn't warn when the worker exits without
        # an explicit close().
        try:
            from multiprocessing import resource_tracker as _rt

            _rt.unregister(f"/{self._shm.name}", "shared_memory")
        except Exception:
            pass

    def get_range(self) -> tuple[int, int]:
        """Return (low_tpc, high_tpc) integer indices, always low < high."""
        # Read fractions into local variables.
        fractions = self._arr[:2]
        low_f, high_f = fractions[0], fractions[1]

        # If the memory is zeroed out (uninitialized) or corrupted (low >= high),
        # return the full GPU range. This is robust against cases where
        # shared memory names collide or segments are stale.
        # Since the API validator enforces low < high, any other state
        # is considered invalid.
        if low_f >= high_f:
            return 0, self.total_tpcs

        low = max(0, int(low_f * self.total_tpcs))
        high = min(self.total_tpcs, max(low + 1, int(high_f * self.total_tpcs)))
        return low, high

    def close(self) -> None:
        self._shm.close()
