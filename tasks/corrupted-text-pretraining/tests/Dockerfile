FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
WORKDIR /workspace
RUN groupadd --gid 2000 submission && useradd --uid 2000 --gid 2000 --create-home submission \
    && test "$(id -u submission):$(id -g submission)" = "2000:2000"
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates coreutils curl findutils procps gcc g++ iptables libseccomp2 \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables
COPY requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
RUN python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1"'
COPY prep/ /opt/prep/
RUN python -I -B /opt/prep/prepare_data.py --manifest /opt/prep/data_manifest.json --out /opt/heldout --keep verifier \
    && python -I -B -c 'import hashlib, json; h = {n: hashlib.sha256(open("/opt/heldout/" + n, "rb").read()).hexdigest() for n in ("pool.bin", "eval.bin")}; json.dump(h, open("/opt/heldout/sha256.json", "w"))' \
    && rm -rf /opt/prep /root/.cache
COPY runtime/model.py /workspace/runtime/model.py
COPY runtime/garble.py /workspace/runtime/garble.py
COPY test.sh /tests/test.sh
COPY runtime/ /tests/runtime/
COPY harness/ /tests/harness/
RUN mkdir -p /workspace/submission /logs/verifier \
    && chown -R root:root /tests /workspace/runtime /opt/heldout /logs/verifier \
    && chmod -R go-w /workspace/runtime \
    && chmod -R go-rwx /tests /opt/heldout \
    && rm -rf /tests/harness/__pycache__ \
    && chmod 700 /tests /tests/harness /opt/heldout /logs/verifier \
    && chmod 0700 /tests/test.sh
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
ENTRYPOINT []
