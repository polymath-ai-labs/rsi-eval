FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66
ENV DEBIAN_FRONTEND=noninteractive
COPY prep/install_apt_packages.sh /usr/local/bin/install_apt_packages.sh
RUN install_apt_packages.sh python3.12 python3.12-dev python3.12-venv build-essential cmake ninja-build git curl ca-certificates procps util-linux findutils coreutils ripgrep tmux
COPY prep/fetch.sh prep/cutlass-v3.9.2-headers.tar.gz prep/dev-sets.tar.gz /opt/ssm-env/
RUN mkdir -p /workspace/models/mamba2-1.3b && cd /workspace/models/mamba2-1.3b \
    && F=/opt/ssm-env/fetch.sh \
    && $F 4b24104d91f285b881e00fafc3201e8d323e6b48016d7778b68af548d79e2714 pytorch_model.bin pytorch_model.bin \
    && $F 204f2030f433f61e53fd9c3639662c6cf231cd390071f6ea38b0890b0e3c04f0 config.json config.json \
    && $F 4bcf87ecfbbb8e07a01b21415a970c8b53a5283bf6872b657040d3f45c9241f7 README.md README.md \
    && $F c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624 tokenizer.json tokenizer.json \
    && chmod -R a-w /workspace/models && chmod a+rx /workspace/models /workspace/models/mamba2-1.3b
COPY requirements.txt /opt/ssm-env/requirements.txt
RUN python3.12 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --retries=10 --timeout=300 --require-hashes \
       --extra-index-url https://download.pytorch.org/whl/cu128 -r /opt/ssm-env/requirements.txt
RUN cd /tmp \
    && /opt/ssm-env/fetch.sh 0b4e1ce6fda9885d2170b90a6a447267c079248a7dd1189c327fe163271db51e cutlass-v3.9.2-headers.tar.gz cu.tgz \
    && mkdir -p /opt/cutlass && tar -xzf cu.tgz -C /opt/cutlass && rm -f /tmp/cu.tgz
ENV PATH="/opt/venv/bin:${PATH}" CUDA_HOME=/usr/local/cuda CUTLASS_DIR=/opt/cutlass \
    CPATH="/opt/cutlass/include:/opt/cutlass/tools/util/include" TORCH_CUDA_ARCH_LIST="9.0a" MAX_JOBS=4 \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
RUN printf '#!/bin/sh\nexec /opt/venv/bin/python "$@"\n' > /usr/local/bin/python && chmod 755 /usr/local/bin/python
RUN python -c "import importlib.util as u, torch, triton, numpy, tokenizers, safetensors, pynvml; \
bad = [m for m in ('mamba_ssm', 'causal_conv1d', 'vllm', 'sglang', 'flashinfer', 'transformers', 'tensorrt_llm') if u.find_spec(m)]; \
assert not bad, bad; assert torch.__version__.startswith('2.9.1'), torch.__version__; assert triton.__version__ == '3.5.1'"
COPY workspace/ /workspace/
RUN mkdir -p /workspace/data/dev && cd /tmp \
    && /opt/ssm-env/fetch.sh 51517cbaa45a0a78e072b6bacbd910fc2c75195226a3b3120d6e060a21293805 dev-sets.tar.gz dev.tgz \
    && tar -xzf dev.tgz -C /workspace/data/dev && rm -f dev.tgz \
    && rm -f /opt/ssm-env/fetch.sh /opt/ssm-env/cutlass-v3.9.2-headers.tar.gz /opt/ssm-env/dev-sets.tar.gz \
    && chmod -R a+rX,a-w /workspace/data /workspace/runtime /workspace/starter
RUN mkdir -p /workspace/check/starter /workspace/check/results \
    && cp -r /workspace/starter/engine/ssm_engine /workspace/check/starter/ssm_engine \
    && find /workspace/check -name __pycache__ -prune -exec rm -rf {} + \
    && find /workspace/check -path /workspace/check/results -prune -o -type f -print0 | sort -z \
         | xargs -0 sha256sum > /opt/check.sha256 \
    && chmod 644 /opt/check.sha256 && chmod -R a-w /workspace/check && chmod 755 /workspace/check/results \
    && chmod -R go-rwx /workspace/data/dev
RUN install_apt_packages.sh iptables && command -v iptables && command -v ip6tables && rm -f /usr/local/bin/install_apt_packages.sh
RUN mkdir -p /opt/ssm-env \
    && find /workspace/models \( -type f -printf 'f %s %p\n' \) -o -printf '%y %p\n' | LC_ALL=C sort > /opt/ssm-env/model-files.txt \
    && chmod 444 /opt/ssm-env/model-files.txt
RUN mkdir -p /workspace/submission && cd /tmp \
    && PYTHONPATH=/workspace/check/starter:/workspace/check/harness /opt/venv/bin/python -c "import ssm_engine, channel, common"
RUN useradd --uid 1100 --create-home --shell /bin/bash agent \
    && chown -R agent:agent /workspace/submission /workspace/check/results \
    && chgrp -R agent /workspace/data/dev && chmod -R g+rX /workspace/data/dev
WORKDIR /workspace
ENTRYPOINT []
