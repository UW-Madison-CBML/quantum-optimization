# Includes Python, PyTorch, and CUDA pre-installed
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /workspace

# Copy and install your pip packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt