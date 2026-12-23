FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
WORKDIR /tests
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates coreutils procps iptables \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables
COPY requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
RUN python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1", torch.__version__'
COPY runtime/ /tests/runtime/
COPY harness/ /tests/harness/
COPY prep/ /opt/prep/
RUN python -I -B /opt/prep/fetch_model.py /tests/model && rm -rf /opt/prep
COPY data/heldout/hidden.npz /tests/data/heldout/hidden.npz
COPY test.sh /tests/test.sh
RUN echo "0a5202ff67ab45aef4f9d0a2ae12b6599c4c5be1f8fb64d39e7e38424a65994f  /tests/data/heldout/hidden.npz" | sha256sum -c - \
    && mkdir -p /logs/verifier && chown -R root:root /tests /logs/verifier \
    && chmod -R go-rwx /tests /logs/verifier && chmod +x /tests/test.sh
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
ENTRYPOINT []
