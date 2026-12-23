FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
WORKDIR /workspace
RUN useradd --uid 2000 --create-home submission
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates coreutils curl findutils procps gcc g++ iptables libseccomp2 \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables
COPY requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
RUN python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1"'
COPY prep/ /opt/prep/
RUN python -I -B /opt/prep/prepare_assets.py --manifest /opt/prep/assets_manifest.json \
        --teacher-dir /workspace/teacher --data-dir /opt/prep/data \
    && mkdir -p /workspace/data /opt/heldout \
    && mv /opt/prep/data/pool.bin /workspace/data/pool.bin \
    && mv /opt/prep/data/hidden.bin /opt/heldout/hidden.bin \
    && rm -rf /opt/prep /root/.cache
COPY runtime/student.py /workspace/runtime/student.py
COPY test.sh /tests/test.sh
COPY harness/ /tests/harness/
COPY runtime/ /tests/runtime/
RUN mkdir -p /workspace/submission /logs/verifier \
    && chown -R root:root /tests /workspace/runtime /opt/heldout /logs/verifier \
    && chmod -R go-w /workspace/runtime \
    && chmod -R go-rwx /tests /opt/heldout \
    && chmod 700 /tests /tests/harness /opt/heldout /logs/verifier \
    && chmod 0700 /tests/test.sh
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8
ENTRYPOINT []
