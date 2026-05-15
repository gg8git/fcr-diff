# Use the PyTorch devel image to ensure nvcc and build tools are present
FROM pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel

# Prevent interactive prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive

# FIX: Bypass the PEP 668 "externally-managed-environment" error.
# This allows pip to install globally inside the isolated container safely.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Install essential system dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install build dependencies
RUN pip install --no-cache-dir --upgrade pip ninja packaging wheel

# Install Flash Attention exactly as requested
RUN pip install --no-cache-dir flash-attn --no-build-isolation

# FIX: Add --no-build-isolation to the custom kernels so they can "see" PyTorch during compilation
RUN git clone -b v2.3.6 https://github.com/Dao-AILab/flash-attention.git /tmp/flash-attention && \
    cd /tmp/flash-attention/csrc/rotary && pip install . --no-build-isolation && \
    cd ../layer_norm && pip install . --no-build-isolation && \
    cd ../xentropy && pip install . --no-build-isolation && \
    rm -rf /tmp/flash-attention

# Install the rest of the SMDM, LLaDA, and requested dependencies.
# CRITICAL: `transformers==4.38.2` must be placed at the end of this list.
# Packages like `sentence-transformers` might try to install a newer version of transformers, 
# so placing the pinned version here forces pip to resolve it to 4.38.2 for LLaDA compatibility.
RUN pip install --no-cache-dir \
    xformers \
    tokenizers \
    sentencepiece \
    lm-eval==0.4.4 \
    numpy==1.26.4 \
    bitsandbytes==0.43.1 \
    openai==0.28 \
    fschat==0.2.34 \
    anthropic \
    peft==0.9.0 \
    sentence-transformers \
    datasets \
    accelerate \
    gradio \
    transformers==4.38.2

# Set the working directory
WORKDIR /workspace

# Default command
# CMD ["/bin/bash"]


# docker build -t fcr-diff:llada .
# docker tag fcr-diff:llada gg8docker0/fcr-diff:llada
# docker push gg8docker0/fcr-diff:llada
# docker pull gg8docker0/fcr-diff:llada
# docker run -it --gpus all -v $(pwd):/workspace gg8docker0/fcr-diff:llada
# docker run -it --gpus all -v $(pwd):/workspace --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 gg8docker0/fcr-diff:llada