# Rayexp Runtime Release

这个目录用于生成可迁移部署的最小运行时发布包。

目标：

- 基于 Docker 运行当前 `rayexp` HTTP 服务
- 保留本地 Ray 兼容能力
- 不部署 Ray 集群本身，但可连接外部 Ray / MinIO
- 支持在目标服务器上一键安装、卸载、smoke test 和全量自动化测试

## 目录

- `build_release_tree.sh`
  从主仓裁剪出发布副本到 `app/`
- `build_image.sh`
  构建运行时镜像
- `package_bundle.sh`
  打包远端安装 bundle；本地 Docker 可用时附带镜像，不可用时附带源码构建上下文
- `upload_to_cloud.sh`
  上传 bundle 到云服务器并可选远端执行安装/测试
- `remote/install.sh`
  目标服务器一键安装
- `remote/uninstall.sh`
  目标服务器卸载并清理容器
- `remote/smoke_test.sh`
  目标服务器 smoke test
- `remote/run_full_tests.sh`
  目标服务器执行默认全量测试

## 默认流程

```bash
cd releases/rayexp_runtime
./package_bundle.sh
./upload_to_cloud.sh --install --smoke --full-tests
```

如果本地 Docker daemon 不可用，也可以直接这样做。远端 `install.sh` 会自动在云服务器上构建镜像。

如果只想在远端手动安装：

```bash
tar -xzf rayexp-runtime-bundle.tar.gz
cd rayexp-runtime-bundle
./remote/install.sh
./remote/smoke_test.sh
./remote/run_full_tests.sh
```

全量测试报告默认落在：

```bash
/opt/rayexp-runtime/test-reports/<UTC时间戳>/
```

其中 `test-suite.log` 是完整命令输出。
