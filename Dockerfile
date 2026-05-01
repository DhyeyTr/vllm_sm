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
COPY vllm/v1/worker/gpu_model_runner.py /tmp/gpu_model_runner.py
COPY vllm/envs.py /tmp/envs.py

RUN VLLM_DIR=$(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))") && \
    cp -r /tmp/sm_partition        $VLLM_DIR/sm_partition && \
    cp    /tmp/cuda_graph.py       $VLLM_DIR/compilation/cuda_graph.py && \
    cp    /tmp/gpu_model_runner.py $VLLM_DIR/v1/worker/gpu_model_runner.py && \
    cp    /tmp/envs.py             $VLLM_DIR/envs.py

COPY tests /workspace/tests

ENV LIBSMCTRL_PATH=/workspace/libsmctrl/build/libsmctrl.so
