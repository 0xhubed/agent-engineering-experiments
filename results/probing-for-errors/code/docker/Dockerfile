# The project image for the GPU stages: docker build -t error-probes:gpu docker/
# transformers, the other libraries and the J++ commit are the pins in pyproject.toml. torch stays NVIDIA's build.
FROM nvcr.io/nvidia/vllm:26.03-py3@sha256:40720d47c08e6622f32cb1e4e8ac5057625ae5febb07137890f958374b7cd583
ENV PIP_CONSTRAINT="" PYTHONUNBUFFERED=1
RUN python -m pip install --no-cache-dir \
      transformers==5.14.1 \
      accelerate==1.12.0 \
      numpy==2.5.1 \
      pandas==3.0.5 \
      pyarrow==25.0.0 \
      datasets==5.0.1 \
      huggingface_hub==1.26.0 \
      scikit-learn==1.9.1 \
      pytest
RUN python -m pip install --no-cache-dir --no-deps \
      "git+https://github.com/safety-research/jpp_lens@d7efc0de372e20589e899188c0cfe8434acc63ec"
RUN python -c "import torch; assert torch.version.cuda, 'pip replaced the CUDA build of torch'"
