# 根目录 `configs/` 说明

仓库根目录 `configs/` 现在只作为旧入口链路的遗留参考，不再是当前主系统的运行时配置来源。

## 当前推荐做法

- CLI / `rayexp` 项目使用项目目录下的 `.rayexp/ + configs/ + experiments/`
- HTTP 项目化接口使用 `project_dir + experiment_ref`
- HTTP 原始配置接口直接接收完整请求 JSON

## 这里为什么还保留

- 部分旧测试仍然覆盖 `src/entry.py` / `src.entry_service`
- 一些历史脚本和说明文档仍引用这些模板
- 部分环境参数文件仍可作为字段参考

## 使用边界

- 当前项目化实验渲染不会自动读取仓库根目录 `configs/`
- 新实验不要继续往这里新增主路径配置
- 如果需要给 CLI 用户提供默认模板，应放进项目初始化模板，而不是放回仓库根级 `configs/`
