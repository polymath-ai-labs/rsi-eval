FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates coreutils curl procps gcc g++ iptables tmux \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables
COPY requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
RUN python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1"'
COPY prep/ /opt/prep/
RUN python -I -B /opt/prep/prepare_assets.py --manifest /opt/prep/assets_manifest.json \
        --teacher-dir /workspace/teacher --data-dir /workspace/data \
    && rm -rf /opt/prep /root/.cache
COPY workspace/ /workspace/
RUN mkdir -p /workspace/submission /workspace/check/results \
    && cp /workspace/starter/train.py /workspace/submission/train.py \
    && chmod +x /workspace/timer.sh /workspace/check/check.sh
RUN test -x /opt/conda/bin/python \
    && ln -sf /opt/conda/bin/python /usr/local/bin/python \
    && ln -sf /opt/conda/bin/python /usr/local/bin/python3
RUN useradd --uid 1100 --create-home --shell /bin/bash agent \
    && chown -R agent:agent /workspace/submission /workspace/check/results && chmod 1777 /workspace
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8
ENTRYPOINT []
