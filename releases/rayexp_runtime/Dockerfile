FROM docker.m.daocloud.io/rayproject/ray:2.54.1-py310

USER root

ARG TORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONUNBUFFERED=1
ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

RUN apt-get update \
    && apt-get install -y --no-install-recommends bash curl gcc libc6-dev procps rsync tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/rayexp/app

COPY app/ /opt/rayexp/app/

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install --index-url "${TORCH_CPU_INDEX_URL}" --extra-index-url "${PIP_INDEX_URL}" torch==2.9.1 \
    && grep -vE '^(#|$|nvidia-|torch==)' /opt/rayexp/app/requirements.txt > /tmp/requirements.release.txt
RUN python -m pip install -r /tmp/requirements.release.txt

ENV PYTHONPATH=/opt/rayexp/app:/opt/rayexp/app/examples/http_project_demo/src:/opt/rayexp/app/examples/stable_v2_demo/src:/opt/rayexp/app/examples/stable_v2_reward_shaping_exp/src
EXPOSE 18083

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash", "-lc", "uvicorn src.http_service:app --host 0.0.0.0 --port ${HTTP_SERVICE_PORT:-18083}"]
