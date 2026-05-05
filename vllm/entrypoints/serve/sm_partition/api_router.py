# SPDX-License-Identifier: Apache-2.0

import os
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from vllm.sm_partition.shm_control import SMPartitionControl


class SMPartitionRequest(BaseModel):
    low_fraction: float = Field(..., ge=0.0, le=1.0)
    high_fraction: float = Field(..., ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_fractions(self) -> "SMPartitionRequest":
        if self.low_fraction >= self.high_fraction:
            raise ValueError("low_fraction must be strictly less than high_fraction")
        return self


router = APIRouter()
_sm_ctrl: Optional[SMPartitionControl] = None


def init_sm_control(shm_name: Optional[str] = None) -> None:
    """Initialize the SMPartitionControl singleton.

    This should be called early during server startup so that the shared memory
    segment is created before worker processes attempt to read from it.
    """
    global _sm_ctrl
    if _sm_ctrl is not None:
        return

    if shm_name is None:
        shm_name = os.environ.get("VLLM_SM_PARTITION_SHM")

    if not shm_name:
        # Generate a unique name for this instance to prevent collisions
        # when running multiple vLLM instances on the same host.
        shm_name = f"vllm_sm_{os.getpid()}"
    elif shm_name == os.environ.get("KVCACHED_IPC_NAME"):
        # Collision detected: Using the same name for SM partition and
        # kvcached will corrupt memory. Append a suffix to isolate them.
        shm_name = f"{shm_name}_sm"

    # Propagate the resolved (and possibly isolated) name to workers.
    os.environ["VLLM_SM_PARTITION_SHM"] = shm_name

    _sm_ctrl = SMPartitionControl(shm_name)
    # Initialize to full GPU so the engine doesn't start restricted.
    _sm_ctrl.set_fraction(0.0, 1.0)


@router.post("/v1/sm_partition")
def set_sm_partition(req: SMPartitionRequest):
    global _sm_ctrl
    if _sm_ctrl is None:
        # If it wasn't initialized early, try to initialize it now.
        shm_name = os.environ.get("VLLM_SM_PARTITION_SHM")
        if not shm_name:
            raise HTTPException(
                status_code=400,
                detail="VLLM_SM_PARTITION_SHM environment variable is not set. "
                "SM partitioning is disabled.",
            )
        try:
            init_sm_control(shm_name)
        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Failed to initialize SMPartitionControl: {e}"
            )

    try:
        _sm_ctrl.set_fraction(req.low_fraction, req.high_fraction)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to set SM partition fractions: {e}"
        )

    return {
        "status": "success",
        "low_fraction": req.low_fraction,
        "high_fraction": req.high_fraction,
    }


def attach_router(app):
    app.include_router(router)
