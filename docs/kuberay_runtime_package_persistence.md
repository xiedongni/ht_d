# KubeRay 运行时包持久化说明

本文记录 `2026-04-07` 在 `192.168.99.242` 上对当前 KubeRay 集群执行的运行时包持久化处理。

目标：

- 不再只依赖 `kubectl exec ... pip install ...` 这种一次性热修
- 让 Ray Pod 在重建后仍能自动补齐指定包

当前针对的包分两层：

- Ray 基础运行与项目管理链路：
  `numpy==1.26.4`、`gymnasium==1.2.3`、`omegaconf==2.3.0`、`PyYAML==6.0.3`、
  `pandas==2.3.3`、`pyarrow==23.0.1`、`redis==5.2.1`、`dm-tree==0.1.9`、
  `lz4==4.4.5`、`ormsgpack==1.12.2`
- 卫星环境与训练链路：
  `scipy==1.15.3`、`astropy==5.3.4`、`poliastro==0.17.0`、`sgp4==2.25`、
  `networkx==3.4.2`、`stable-baselines3==2.7.1`、`tensorboard==2.20.0`

说明：

- 仅安装 `stable-baselines3` 和 `tensorboard` 不足以支持当前 `stable_v2_demo`
  的远程任务恢复、manager actor 启动和卫星环境执行
- 当实验配置使用 `ray.dependency_strategy: cluster_preinstalled` 时，至少需要保证
  上述“Ray 基础运行与项目管理链路”这一层已经在 head / worker 中可导入

## 1. 当前集群背景

当前在线集群：

- RayCluster：`default/raycluster-kuberay`
- 管理方式：KubeRay CRD，带 Helm 注解
- Ray 镜像：`rayproject/ray:2.54.1-py310.19-custom-r2`
- Python：`3.10.19`

节点映射：

- `10.42.0.135` -> 宿主机 `192.168.99.242` -> head
- `10.42.1.49` -> 宿主机 `192.168.99.240` -> worker
- `10.42.2.42` -> 宿主机 `192.168.99.241` -> worker

## 2. 采用的方案

本次没有重建 Ray 镜像，而是在 `RayCluster` 模板里加入 `lifecycle.postStart`。

最终采用的是分层策略：

- head 容器：阻塞式检查并安装
- worker 容器：后台检查并安装，不阻塞 Pod Ready

这样做的结果是：

- 新 Pod 创建时会自动补齐包
- Pod 删除重建后仍会执行
- 不需要每次手工进入 Pod 安装

head 使用的核心命令应至少覆盖基础运行依赖，推荐命令如下：

```bash
/opt/python31019/bin/python3 -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('numpy') and importlib.util.find_spec('omegaconf') and importlib.util.find_spec('pandas') and importlib.util.find_spec('pyarrow') and importlib.util.find_spec('redis') and importlib.util.find_spec('astropy') and importlib.util.find_spec('poliastro') else 1)" \
  || /opt/python31019/bin/python3 -m pip install --disable-pip-version-check --no-cache-dir \
       numpy==1.26.4 gymnasium==1.2.3 omegaconf==2.3.0 pyyaml==6.0.3 pandas==2.3.3 \
       pyarrow==23.0.1 redis==5.2.1 dm-tree==0.1.9 lz4==4.4.5 ormsgpack==1.12.2 \
       scipy==1.15.3 astropy==5.3.4 poliastro==0.17.0 sgp4==2.25 networkx==3.4.2
```

worker 使用的核心命令可以按“缺什么补什么”的方式执行，推荐命令如下：

```bash
(
  /opt/python31019/bin/python3 -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('omegaconf') and importlib.util.find_spec('pyarrow') and importlib.util.find_spec('redis') and importlib.util.find_spec('astropy') and importlib.util.find_spec('poliastro') else 1)" \
    || /opt/python31019/bin/python3 -m pip install --disable-pip-version-check --no-cache-dir \
         omegaconf==2.3.0 pyarrow==23.0.1 redis==5.2.1 dm-tree==0.1.9 lz4==4.4.5 \
         ormsgpack==1.12.2 scipy==1.15.3 astropy==5.3.4 poliastro==0.17.0 sgp4==2.25
) >/tmp/runtime-package-bootstrap.log 2>&1 &
```

这里特意加了两点：

- worker 改为后台安装，避免长期卡在 `PodInitializing`
- 不再只依赖 `stable-baselines3` / `tensorboard` 这类高层包，而是显式安装 manager actor、
  环境构建、卫星仿真会直接 import 的底层依赖

## 3. 为什么这次不用“重建镜像”

从工程长期维护角度看，最佳做法仍然是：

- 重建 Ray 基础镜像
- 把这些包直接烘进镜像

但这次在线处理优先考虑：

- 先恢复当前集群可用性
- 不依赖重新构建和推送镜像
- 不要求宿主机预装 Docker / Helm 工具链

因此采用了 K8s 层可直接生效的 `postStart` 方案。

## 4. 实际执行内容

### 4.1 热修安装

先对当前在线的 3 个 Ray Pod 执行了临时安装：

- `raycluster-kuberay-head-*`
- `raycluster-kuberay-gpu-workers-worker-*`

目的：

- 先恢复当前运行环境
- 便于后续验证包本身可正常安装

### 4.2 持久化到 RayCluster 模板

随后把安装逻辑写入了 `default/raycluster-kuberay` 的：

- `spec.headGroupSpec.template.spec.containers[0].lifecycle.postStart`
- `spec.workerGroupSpecs[0].template.spec.containers[0].lifecycle.postStart`

并保留了原有关键字段：

- `image`
- `imagePullPolicy`
- `volumeMounts`
- `volumes`
- `nodeSelector`
- `tolerations`
- `resources`

### 4.3 Pod 重建验证

执行了如下验证动作：

1. 删除旧 worker Pod
2. 删除旧 head Pod
3. 等待新 head / worker Pod 创建
4. 检查新 Pod 内是否自动安装目标包
5. 恢复宿主机到 head Pod 的端口转发

## 5. 当前验证结果

### 5.1 head Pod

新 head Pod：

- `raycluster-kuberay-head-hj57x`

已验证：

- 新 head Pod 内 `stable_baselines3` 可导入
- 新 head Pod 内 `tensorboard` 可导入
- head Pod 已恢复 `Running`

### 5.2 worker Pod

新 worker Pod：

- `raycluster-kuberay-gpu-workers-worker-blv58`
- `raycluster-kuberay-gpu-workers-worker-zdhsg`

已验证：

- worker Pod 已恢复 `Running`
- Ray 外部连接已能看到 2 个新 worker 节点存活
- 两个新 worker Pod 内都已确认：
  - `stable_baselines3` 可导入
  - `tensorboard` 可导入

最终 worker 方案的特点是：

- worker 可以先 Ready，再后台补包
- 不会因为可选包安装把整个 GPU 集群长期卡在 `PodInitializing`

### 5.3 宿主机访问恢复

由于 head Pod 重建后，原宿主机访问链路中断，本次额外恢复了：

- `192.168.99.242:10001`
- `192.168.99.242:8265`

恢复方式：

- 在宿主机上重启了 `kubectl port-forward`

恢复后已验证：

- `ray://192.168.99.242:10001` 可重新连接
- `192.168.99.242:8265` 可重新访问 dashboard

## 6. 已知限制

这次方案是“可持续运行”，但还不是“最终最优解”。

主要限制有：

### 6.1 head 启动仍会变慢

每次新建 head Pod 时，如果目标包尚未安装，就会在 `postStart` 里触发安装。

影响：

- head 启动更慢
- 首次恢复时间增加

worker 已改成后台安装，因此不再把 Pod Ready 长时间卡住。

### 6.2 依赖外网或内部制品源

如果 worker 节点无法访问对应 pip 源，`postStart` 会卡住或失败。

因此：

- 这套方案适合“先跑起来”
- 不适合长期作为高稳定生产方案

### 6.3 Helm 升级可能覆盖

当前 `RayCluster` 带 Helm 注解，但宿主机上没有 `helm` 命令可直接同步 release values。

这意味着：

- 当前修改已经写进在线 CR
- Pod 重建会继承
- 但如果后续通过 Helm 重新发布，可能会把这段 `postStart` 覆盖掉

### 6.4 可选包不应默认重新解析大依赖

这次真实验证中发现：

- 如果直接执行 `pip install stable-baselines3 tensorboard`
- `pip` 可能会重新解析并拉取新的 `torch`、`numpy`、`gymnasium`
- 这会导致 worker 下载数百 MB 甚至更大的包

因此当前文档推荐的最终版本统一使用：

- `--no-deps`

前提是：

- Ray 基础镜像已经预装好核心运行依赖

需要说明：

- 仅把依赖补到在线 Pod，无法替代最终的自定义镜像
- 尤其是 `torch` 这类大依赖，不建议长期依赖 `postStart + pip install`
- 对于 `cluster_preinstalled` 策略，长期仍应把完整训练栈直接烘进 Ray 基础镜像

## 7. 推荐的长期方案

长期建议按优先级分两步。

### 7.1 最推荐

重建自定义 Ray 镜像，把这些包直接烘进去：

- `stable-baselines3`
- `tensorboard`
- 以及后续确定需要固定预装的其它包

优点：

- Pod 启动更快
- 不依赖在线 `pip install`
- 节点行为更一致

### 7.2 次优先

如果暂时不重建镜像，至少应把当前 `RayCluster` 的完整 YAML 或 Helm values 保存到版本库中。

优点：

- 可以重复部署
- 不会因为在线 patch 遗失上下文

## 8. 本次操作的运维建议

如果后续要继续沿用这套方案，建议：

1. 把当前 `RayCluster` YAML 导出归档
2. 在版本库中保存 `postStart` 片段
3. 明确哪些包是“镜像预装”，哪些包仍允许 `runtime_env` 动态安装
4. 后续有条件时，把这批包迁移到镜像层

## 9. 相关文档

- 依赖放置原则：
  [runtime_env_dependency_guide.md](/workspace/RayRL_2/HT-EXP/docs/runtime_env_dependency_guide.md)
- HTTP 接口说明：
  [http_api_guide.md](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
