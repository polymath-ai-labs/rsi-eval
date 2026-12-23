FROM nvidia/cuda:13.0.0-devel-ubuntu24.04@sha256:1e8ac7a54c184a1af8ef2167f28fa98281892a835c981ebcddb1fad04bdd452d
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-venv python3-pip build-essential git curl \
    ca-certificates procps util-linux iptables \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables

COPY requirements.txt /opt/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --retries=10 --timeout=120 -r /opt/requirements.txt \
    && /opt/venv/bin/python -c "import torch, torchvision, PIL, ninja, pynvml"

COPY prep/trusted-requirements.txt /opt/trusted-requirements.txt
RUN python3 -m venv /opt/trusted-venv \
    && /opt/trusted-venv/bin/pip install --no-cache-dir --retries=10 --timeout=120 -r /opt/trusted-requirements.txt \
    && /opt/trusted-venv/bin/python -c "import torch, transformers; print(transformers.__version__)" \
    && chmod 700 /opt/trusted-venv

ENV PATH="/opt/venv/bin:${PATH}" \
    MODEL_DIR=/workspace/models/qwen2.5-vl-7b \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 \
    TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=8 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN /opt/trusted-venv/bin/python -c "import huggingface_hub" \
    && HF_HUB_OFFLINE=0 /opt/trusted-venv/bin/hf download Qwen/Qwen2.5-VL-7B-Instruct \
       --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
       --local-dir /workspace/models/qwen2.5-vl-7b \
    && rm -rf /workspace/models/qwen2.5-vl-7b/.cache \
    && cd /workspace/models && find . -type f -print0 | sort -z | xargs -0 sha256sum > /opt/models.sha256 \
    && chmod -R a-w /workspace/models

RUN useradd --uid 2000 --create-home candidate \
    && groupmod --gid 2000 candidate \
    && mkdir -p /workspace/submission /logs/verifier /opt/qvd \
    && chown 2000:2000 /workspace/submission \
    && chmod 700 /logs/verifier

WORKDIR /workspace
COPY . /tests/
RUN python3 /tests/prep/fetch_suite_images.py \
       --manifest /tests/data/heldout/image_manifest.sha256.json \
       --out-dir /tests/data/heldout
RUN rm -rf /tests/requirements.txt /tests/prep /tests/Dockerfile \
    && cp /tests/harness/worker.py /tests/harness/vmm.py /tests/harness/pack_state.py /opt/qvd/ \
    && chmod -R go-rwx /tests \
    && chmod -R go-w /opt/qvd \
    && chmod +x /tests/test.sh
RUN find /tests /opt/qvd/worker.py /opt/qvd/vmm.py /opt/qvd/pack_state.py /opt/models.sha256 \
    -type f ! -name '*.pyc' -exec sha256sum '{}' + > /opt/qvd/manifest.sha256 \
    && chmod 600 /opt/qvd/manifest.sha256
