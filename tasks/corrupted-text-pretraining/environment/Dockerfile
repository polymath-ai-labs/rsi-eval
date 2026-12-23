FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates coreutils curl procps gcc g++ iptables tmux \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables
COPY requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
RUN python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1"'
COPY prep/ /opt/prep/
RUN python -I -B /opt/prep/prepare_data.py --manifest /opt/prep/data_manifest.json --out /workspace/data --keep agent \
    && rm -rf /opt/prep /root/.cache
COPY workspace/ /workspace/
RUN mkdir -p /workspace/submission /workspace/check/results \
    && cp /workspace/starter/trainer.py /workspace/submission/trainer.py \
    && chmod +x /workspace/timer.sh /workspace/check/check.sh
RUN ln -sf /opt/conda/bin/python /usr/local/bin/python && ln -sf /opt/conda/bin/python3 /usr/local/bin/python3
RUN useradd --uid 1100 --create-home --shell /bin/bash agent \
    && chown -R agent:agent /workspace/check/results /workspace/submission/trainer.py \
    && chown root:agent /workspace/submission \
    && chmod 0775 /workspace/submission \
    && chmod 1777 /workspace
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
ENTRYPOINT []
