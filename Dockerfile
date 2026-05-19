FROM vllm/vllm-openai:v0.17.0

# Build libsmctrl
RUN apt-get update && apt-get install -y --no-install-recommends cmake && rm -rf /var/lib/apt/lists/*

COPY libsmctrl /workspace/libsmctrl
RUN cmake -B /workspace/libsmctrl/build \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -S /workspace/libsmctrl && \
    cmake --build /workspace/libsmctrl/build --target smctrl -j$(nproc)

# Find where vllm is installed and patch it
COPY vllm/sm_partition /tmp/sm_partition
COPY vllm/compilation/cuda_graph.py /tmp/cuda_graph.py
COPY vllm/entrypoints/openai/api_server.py /tmp/api_server.py
COPY vllm/entrypoints/serve/__init__.py /tmp/serve_init.py
COPY vllm/entrypoints/serve/sm_partition/__init__.py /tmp/sm_partition_init.py
COPY vllm/entrypoints/serve/sm_partition/api_router.py /tmp/sm_partition_api_router.py
COPY vllm/v1/engine/core.py /tmp/core.py
COPY vllm/v1/worker/gpu_model_runner.py /tmp/gpu_model_runner.py
COPY vllm/v1/worker/gpu_worker.py /tmp/gpu_worker.py
COPY vllm/v1/worker/worker_base.py /tmp/worker_base.py
COPY vllm/envs.py /tmp/envs.py

RUN VLLM_DIR=$(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))") && \
    mkdir -p $VLLM_DIR/entrypoints/serve/sm_partition && \
    cp -r /tmp/sm_partition        $VLLM_DIR/sm_partition && \
    cp    /tmp/cuda_graph.py       $VLLM_DIR/compilation/cuda_graph.py && \
    cp    /tmp/api_server.py       $VLLM_DIR/entrypoints/openai/api_server.py && \
    cp    /tmp/serve_init.py       $VLLM_DIR/entrypoints/serve/__init__.py && \
    cp    /tmp/sm_partition_init.py $VLLM_DIR/entrypoints/serve/sm_partition/__init__.py && \
    cp    /tmp/sm_partition_api_router.py $VLLM_DIR/entrypoints/serve/sm_partition/api_router.py && \
    cp    /tmp/core.py             $VLLM_DIR/v1/engine/core.py && \
    cp    /tmp/gpu_model_runner.py $VLLM_DIR/v1/worker/gpu_model_runner.py && \
    cp    /tmp/gpu_worker.py       $VLLM_DIR/v1/worker/gpu_worker.py && \
    cp    /tmp/worker_base.py      $VLLM_DIR/v1/worker/worker_base.py && \
    cp    /tmp/envs.py             $VLLM_DIR/envs.py

COPY tests /workspace/tests

ENV LIBSMCTRL_PATH=/workspace/libsmctrl/build/libsmctrl.so

# Install kvcached
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs:${LIBRARY_PATH} \
    pip install kvcached --no-build-isolation

# Add kvcached environment variables
ENV ENABLE_KVCACHED=true
ENV KVCACHED_AUTOPATCH=1
ENV KVCACHED_IPC_NAME=VLLM
# Default 16000 tokens caps the prefix cache far below num_gpu_blocks; 0 = unlimited
ENV KVCACHED_MAX_CACHED_TOKENS=0

# Expose the additional ports
EXPOSE 8080 12346 30000 30001

