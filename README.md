# gpu-benchmark-linux — GPU 基准 / 监控 / AI 推理测试台

GPU Benchmark Linux 0.4.4：CUDA 算力与显存带宽基准、实时监控、HTML/CSV/JSON 报告，以及 LLM 文本生成 + Stable Diffusion 图像生成推理测试。

## 开箱即用（推荐：下载 Release 完全自包含包）

完全自包含 deb（2.6 GB）内置独立 Python 3.13 运行时、CUDA 13 运行库、torch 2.14.1+cu130、torchvision 0.29.1+cu130、pycuda 2026.1、cupy-cuda13x、transformers、diffusers、accelerate、sentencepiece 等全部依赖，**无需 pip / apt 安装任何 Python 包**。因超过 GitHub Release 单附件 2GB 上限，拆为 3 个分卷（part0 / part1 / part2），请全部下载到同一目录后合并安装：

```bash
# 1. 从 Releases 下载全部 3 个分卷到同一目录：
#    gpu-benchmark-linux_0.4.4_amd64.deb.part0
#    gpu-benchmark-linux_0.4.4_amd64.deb.part1
#    gpu-benchmark-linux_0.4.4_amd64.deb.part2

# 2. 合并并校验大小（应为 2716572050 字节）
cat gpu-benchmark-linux_0.4.4_amd64.deb.part{0,1,2} > gpu-benchmark-linux_0.4.4_amd64.deb
stat -c '%s' gpu-benchmark-linux_0.4.4_amd64.deb   # 期望 2716572050

# 3. 安装
sudo apt install ./gpu-benchmark-linux_0.4.4_amd64.deb

# 4. 运行
gpu-benchmark-linux --test env       # 环境体检
gpu-benchmark-linux --test cuda      # CUDA 基准
gpu-benchmark-linux --test model     # LLM + SD 推理（首次需联网下权重）
```

仓库内也提供了 `merge_parts.sh` 可一键完成合并与校验。

## 关于模型权重下载

启动器已固化默认从 `https://hf-mirror.com` 下载（并禁用 Xet CAS、禁用 hub kernel 信任检查），无需手动设置环境变量；首次运行 `--test model` 会从镜像拉取 DialoGPT-small + SD v1.5 权重并缓存于 `~/.cache/huggingface`，之后离线可复用。

## 仓库内容（源码）

- `gpu_benchmark_linux-0.4.4/`：原版 Python 源码、pyproject.toml、LICENSE、README
- `archive/`：原始 tar.gz 归档
- `使用说明.md` — 详细命令与参数
- `验证结果.md` — 本机实测数据（RTX 4060 Laptop，CUDA 矩阵乘法 5449.66 GFLOPS，model 测试 2/2 成功）

## 环境要求

x86_64 Linux + NVIDIA 驱动支持 CUDA 13.x；`--test model` 首次运行需联网。
