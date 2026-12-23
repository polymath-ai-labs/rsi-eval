FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime@sha256:2b59b1b91885677814f78be1f8df48a25d5dc952eb6580eaecfefca510f9afd3
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends bash ca-certificates coreutils curl procps iptables tmux gcc g++ \
    && rm -rf /var/lib/apt/lists/* && command -v iptables && command -v ip6tables
COPY requirements.txt /opt/task-requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/task-requirements.txt
RUN python -c 'import torch; assert torch.__version__.split("+")[0] == "2.7.1", torch.__version__'
COPY workspace/ /workspace/
COPY prep/ /opt/prep/
RUN python -I -B /opt/prep/fetch_assets.py --model-dir /opt/model --sources-dir /opt/data/sources \
    && python -I -B /opt/prep/make_starter.py /workspace/starter \
    && rm -rf /opt/prep \
    && mkdir -p /workspace/submission && cp /workspace/starter/* /workspace/submission/
RUN chmod +x /workspace/timer.sh /workspace/check/check.sh \
    && chmod -R a-w /opt/model /workspace/runtime /opt/data /workspace/data /workspace/starter
RUN useradd --uid 1100 --create-home --shell /bin/bash agent \
    && chown -R agent:agent /workspace/submission \
    && chmod 1777 /workspace /workspace/check
ENV VLLM_HOST_IP=127.0.0.1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false
ENTRYPOINT []
