# 阶段 00：Docker 环境搭建（准备工作）

**日期**：2026-10-11（侦察）/ 2026-10-12（建容器）
**状态**：✅ 容器 `xule_kv` 已建并验证通过

---

## 一、做了什么

1. 阅读 `docker常用指南-v3.pdf`，提取关键信息：
   - 镜像：`docker.1ms.run/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-devel`（国内站 1ms.run）
   - 启动参数：`--gpus all --network=host --ipc=host -v <宿主机>:/workspace -itd --privileged`
   - 核心红线：Docker 权限≈root；`docker system prune -a`、`docker rm -f $(docker ps -aq)` 等危险命令黑名单。

2. 探测并登录两台服务器（账号 `xule`，均在 `docker` 组）：
   - SL3060 = 端口 43060；SL3061 = 端口 43061。

3. 体检结果（两台一致）：
   - 8× RTX 5090 (32G)、128 核、503G 内存、driver 595.84。
   - **磁盘双盘 ~100% 打满**：SL3060 `/data` 剩 ~17G、`/` 剩 ~2.3G；SL3061 更紧张（`/data` 剩 ~627M）。

4. 选定 **SL3060** 作为实验机器，理由：
   - 指南镜像 `pytorch:2.7.0-cuda12.8-cudnn9-devel` **已存在**（省 26G 拉取）。
   - `/data` 可用空间比 SL3061 略多（17G vs 627M）。
   - 有共享模型目录可复用。

5. 定位可复用模型权重（**免下载，省 ~16G+**）：
   - `/data/my_models/Llama-3.1-8B-Instruct`
   - `/data/my_models/Qwen2.5-7B-Instruct`
   - `/data/models/DeepSeek-V2-Lite-hf`

---

## 二、关键结论

- 机器：**SL3060（43060）**。
- 镜像无需拉取。
- 8B 模型权重无需下载（直接挂载/软链 `/data/my_models`）。

## 三、风险与注意

- **磁盘是最大约束**：`/data`、`/` 均已 99~100% 满。新增任何数据前评估体积，用完即清；不 `docker prune`（会动他人）。
- 版本冲突（README §4 已知坑）：KVCache-Factory 需 Py3.10 + transformers 4.44.2 + flash-attn；镜像自带更高版本 torch/Python，**必须容器内建独立 conda 环境**，勿污染镜像系统 Python。

## 四、已执行命令（2026-10-12）

```bash
mkdir -p /data/xule/kv_workspace
docker run --gpus all --network=host --ipc=host \
  -v /data/xule/kv_workspace:/workspace \
  -v /data/my_models:/workspace/models:ro \
  -itd --privileged --name xule_kv \
  docker.1ms.run/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-devel
```

**验证结果**：
- 容器 `xule_kv` Up，8× RTX 5090 全可见（各 32G 空闲）。
- `torch 2.7.0+cu128`，`cuda.is_available()=True`，8 设备。
- 模型只读挂载 `/workspace/models` 可见（Llama-3.1-8B / Qwen2.5-7B）。

**复用方式**：后续 `docker exec -it xule_kv bash` 进入容器即可。
