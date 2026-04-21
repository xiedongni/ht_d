# KubeRay 镜像重建与分发

本文记录 `raycluster-kuberay` 从“`postStart` 补包”切换到“自定义镜像预装依赖”的正式做法。

目标：

- 把 `rayexp + stable_v2_demo` 远程执行所需依赖预装进 Ray 镜像
- 避免 Pod 重建后再次丢失 `fsspec`、`torch`、`boto3`、`tensorboard` 等依赖
- 让 242 head 与 240/241 worker 三个节点都拿到同一份镜像

## 文件

- Dockerfile: `dockers/ray_cluster/Dockerfile`
- 依赖清单: `dockers/ray_cluster/requirements-kuberay-cluster.txt`
- 构建校验: `dockers/ray_cluster/verify_cluster_python.py`
- 构建与发布脚本: `dockers/ray_cluster/build_and_rollout_kuberay_image.sh`

## 默认镜像标签

- 基础镜像: `rayproject/ray:2.54.1-py310.19-custom-r2`
- 新镜像: `rayproject/ray:2.54.1-py310.19-custom-r3`

## 构建内容

镜像内会安装并校验这些关键模块：

- `ray.tune`
- `torch`
- `stable_baselines3`
- `tensorboard`
- `boto3`
- `fsspec`
- `omegaconf`
- `pyarrow`
- `redis`
- `astropy`
- `poliastro`

## 使用方式

在当前仓库根目录执行：

```bash
export HEAD_PASSWORD='...'
export WORKER_PASSWORD='...'
export HEAD_SUDO_PASSWORD='...'
export WORKER_SUDO_PASSWORD='...'

bash dockers/ray_cluster/build_and_rollout_kuberay_image.sh
```

可选参数：

- `IMAGE_REPO`
- `IMAGE_TAG`
- `PIP_INDEX_URL`
- `PIP_EXTRA_INDEX_URL`
- `HEAD_HOST`
- `WORKER_HOSTS`

## 说明

- 脚本默认使用清华 PyPI 镜像：`https://pypi.tuna.tsinghua.edu.cn/simple`
- 构建发生在 `192.168.99.242`
- 构建完成后会导出 tar 包，并导入到 242/240/241 三个 K3s 节点的 containerd
- 最后会 patch `RayCluster`，把 head/worker 镜像统一切到新标签，并删除旧的 `postStart` 补包逻辑
