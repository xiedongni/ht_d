FROM rayproject/ray:2.54.1-py310.19-custom-r2

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_EXTRA_INDEX_URL=

ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_NO_CACHE_DIR=1

COPY requirements-kuberay-cluster.txt /tmp/requirements-kuberay-cluster.txt
COPY verify_cluster_python.py /tmp/verify_cluster_python.py

RUN /opt/python31019/bin/python3 -m pip install -r /tmp/requirements-kuberay-cluster.txt
RUN /opt/python31019/bin/python3 /tmp/verify_cluster_python.py

