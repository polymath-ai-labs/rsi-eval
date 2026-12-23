FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS asset-toolchain
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
COPY prep/requirements-build.txt /prep/requirements-build.txt
RUN python -m pip install --no-cache-dir -r /prep/requirements-build.txt
FROM asset-toolchain AS assets
COPY prep/ /prep/
RUN python /prep/build_assets.py --output /out --cache /build-cache

FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONNOUSERSITE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash ca-certificates curl git nodejs npm procps ripgrep tmux asciinema util-linux gcc g++ libc6-dev && rm -rf /var/lib/apt/lists/*
COPY prep/requirements-runtime.txt /opt/requirements-runtime.txt
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
RUN python -m pip install --no-cache-dir torch==2.7.1 --index-url ${TORCH_INDEX_URL} \
    && python -m pip install --no-cache-dir -r /opt/requirements-runtime.txt \
    && python -m pip check

FROM runtime AS agent
COPY workspace/ /workspace/
COPY --from=assets /out/model/ /workspace/assets/model/
COPY --from=assets /out/data/train/ /workspace/assets/data/train/
COPY --from=assets /out/data/validation/ /workspace/assets/data/validation/
COPY --from=assets /out/inputs.json /workspace/assets/inputs.json
RUN mkdir -p /workspace/submission \
    && chmod +x /workspace/check/check.sh
RUN apt-get update && apt-get install -y --no-install-recommends iptables && rm -rf /var/lib/apt/lists/* \
    && command -v iptables && command -v ip6tables \
    && useradd --uid 1100 --create-home --shell /bin/bash agent \
    && chown agent:agent /workspace/submission \
    && chmod 1777 /workspace
WORKDIR /workspace
CMD ["sleep", "infinity"]
