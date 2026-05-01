FROM vllm/vllm-openai:v0.17.0

# Build libsmctrl
RUN apt-get update && apt-get install -y --no-install-recommends cmake && rm -rf /var/lib/apt/lists/*

COPY libsmctrl /workspace/libsmctrl
RUN CUDA_ARCH=$(python -c "import torch; print(torch.cuda.get_device_capability()[0] * 10 + torch.cuda.get_device_capability()[1])") && \
    cmake -B /workspace/libsmctrl/build \
          -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH \
          -G "Unix Makefiles" \
          -DCMAKE_BUILD_TYPE=Release \
          -S /workspace/libsmctrl && \
    cmake --build /workspace/libsmctrl/build --target all -j$(nproc)

# Find where vllm is installed and patch it
COPY vllm/sm_partition /tmp/sm_partition
COPY vllm/compilation/cuda_graph.py /tmp/cuda_graph.py
COPY vllm/v1/worker/gpu_model_runner.py /tmp/gpu_model_runner.py

RUN VLLM_DIR=$(python -c "import vllm, os; print(os.path.dirname(vllm.__file__))") && \
    cp -r /tmp/sm_partition        $VLLM_DIR/sm_partition && \
    cp    /tmp/cuda_graph.py       $VLLM_DIR/compilation/cuda_graph.py && \
    cp    /tmp/gpu_model_runner.py $VLLM_DIR/v1/worker/gpu_model_runner.py

ENV LIBSMCTRL_PATH=/workspace/libsmctrl/build/libsmctrl.so
