import ray
import socket
import time
import os

ray.init("ray://192.168.99.242:10001")

# 给远端 worker 装齐依赖：torch + numpy
# 如果远端不能联网，这一步会卡住；那就得改为“镜像内预装”（我下面也给你方案）
runtime_env = {
    "pip": [
        "numpy",
        # "torch"
    ]
}

@ray.remote(num_gpus=1, runtime_env=runtime_env)
def burn_gpu(task_id: int, seconds: int = 60, n: int = 8192):
    import subprocess
    import torch
    import numpy as np  # 确保 numpy 可用，避免 torch 报 warning

    info = {
        "task_id": task_id,
        "hostname": socket.gethostname(),
        "ip": ray.util.get_node_ip_address(),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch_version": torch.__version__,
    }

    # 先做“事实核验”：到底有没有 CUDA
    info["cuda_available"] = bool(torch.cuda.is_available())
    if not info["cuda_available"]:
        # 把原因尽量带回去
        info["cuda_device_count"] = 0
        try:
            info["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"]).decode().strip()
        except Exception as e:
            info["nvidia_smi"] = f"nvidia-smi failed: {e}"
        return info

    torch.cuda.set_device(0)
    info["cuda_device_count"] = int(torch.cuda.device_count())
    info["device_name"] = torch.cuda.get_device_name(0)

    # 尽量提高 GPU 利用率：大矩阵 fp16 matmul + 频繁同步
    torch.backends.cuda.matmul.allow_tf32 = True
    dt = torch.float16

    a = torch.randn((n, n), device="cuda", dtype=dt)
    b = torch.randn((n, n), device="cuda", dtype=dt)

    # warmup
    for _ in range(3):
        c = a @ b
        a = c + 0.0001
    torch.cuda.synchronize()

    start = time.time()
    iters = 0

    # 让 GPU 持续忙：每次都 synchronize，util 会更明显（代价是略慢但更“可见”）
    while time.time() - start < seconds:
        c = a @ b
        a = c + 0.0001
        torch.cuda.synchronize()
        iters += 1

    info["iters"] = iters
    info["seconds"] = seconds
    info["matrix"] = f"{n}x{n}"

    # 返回一行实时利用率/显存占用（最直观）
    try:
        info["nvidia_smi"] = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"]
        ).decode().strip()
    except Exception as e:
        info["nvidia_smi"] = f"nvidia-smi failed: {e}"

    return info


# ===== 可调参数 =====
SECONDS_PER_TASK = 90
MATRIX_N = 8192  # 若显存够：10240 更猛；不够就降到 6144/4096

total_gpus = int(ray.cluster_resources().get("GPU", 0))
print(f"Cluster GPUs: {total_gpus}, launching {total_gpus} GPU burn tasks...")

refs = [burn_gpu.remote(i, SECONDS_PER_TASK, MATRIX_N) for i in range(total_gpus)]

# 为了不让你“以为卡住”，每 5 秒打印一次完成进度
done = 0
pending = refs
while pending:
    ready, pending = ray.wait(pending, num_returns=1, timeout=5)
    done += len(ready)
    print(f"Progress: {done}/{total_gpus} finished...")

results = ray.get(refs)

print("\n=== Results ===")
for r in results:
    print(r)

print("\nUnique IPs:", sorted({r["ip"] for r in results}))
