FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS asset-toolchain
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1
COPY prep/requirements-build.txt /prep/requirements-build.txt
RUN python -m pip install --no-cache-dir -r /prep/requirements-build.txt
FROM asset-toolchain AS assets
COPY prep/ /prep/
RUN python /prep/build_assets.py --output /out --cache /build-cache

FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS verifier
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PYTHONNOUSERSITE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash ca-certificates coreutils iptables && rm -rf /var/lib/apt/lists/* \
    && command -v iptables && command -v ip6tables
COPY prep/requirements-runtime.txt /opt/requirements-runtime.txt
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
RUN python -m pip install --no-cache-dir torch==2.7.1 --index-url ${TORCH_INDEX_URL} \
    && python -m pip install --no-cache-dir -r /opt/requirements-runtime.txt \
    && python -m pip check
COPY --from=assets /out/model/ /opt/assets/model/
COPY --from=assets /out/data/test/ /opt/assets/data/test/
COPY harness/ /tests/harness/
COPY test.sh /tests/test.sh
RUN mkdir -p /workspace /logs/verifier && chmod +x /tests/test.sh
WORKDIR /
CMD ["sleep", "infinity"]
