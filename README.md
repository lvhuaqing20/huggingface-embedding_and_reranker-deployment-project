# Hugging Face Transformers 本地部署：Qwen3-0.6B Embedding & Reranker

本目录提供一个最小可用的本地部署方案（FastAPI，Ascend NPU 可用），用于：
- `Qwen/Qwen3-Embedding-0.6B`：向量化（embedding）
- `Qwen/Qwen3-Reranker-0.6B`：重排序打分（rerank）

## 0. 环境说明（NPU / torch-npu）

如果你要在昇腾 NPU 上跑，`torch-npu` 需要能找到 `libhccl.so`（通常来自 Ascend Toolkit）。

本项目默认会：
- 自动把常见的 `libhccl.so` 所在目录加入 `LD_LIBRARY_PATH`（例如 `~/Ascend/ascend-toolkit/latest/x86_64-linux/lib64`），见 `hf_deploy/runtime.py`。
- 若检测到 `torch_npu` 存在且环境变量未设置，设置 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 并显式 `import torch_npu`，避免 PyTorch 在导入阶段因自动加载失败而直接报错/崩溃。
- 对 `transformers` 的 `is_torch_npu_available()` 做一次“安全补丁”（torch_npu 导入失败时返回 False），避免模型导入被硬失败。

如果你希望完全交给 Ascend 官方脚本设置环境，一般是：

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
```

然后用下面命令确认 NPU 可用：

```bash
python -c "import torch_npu, torch; print(torch.__version__); print(torch.npu.is_available()); print(torch.npu.device_count())"
```

## 1. 安装依赖

在激活 `qwen_v2` 后：

```bash
python -m pip install -r requirements.txt
```

如果你要在 **Ascend NPU** 上运行，建议额外安装（用于避免 `No module named 'decorator'` 这类 TE/AOE 初始化错误）：

```bash
python -m pip install -r requirements-npu.txt
```

## 2. 启动服务

默认会优先使用你已经下载到本机的路径：
- `../models/Qwen/Qwen3-Embedding-0___6B`
- `../models/Qwen/Qwen3-Reranker-0___6B`

如果你要在 NPU 上跑，建议先在当前 shell 里加载 Ascend 环境：

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
```

启动：

```bash
python run_server.py
```

或使用 uvicorn：

```bash
uvicorn hf_deploy.api:app --host 0.0.0.0 --port 8080
```

或直接用本目录的 NPU 启动脚本（会自动 source 上面的 set_env.sh）：

```bash
bash run_server_npu.sh
```

推荐按下面顺序一次性准备好环境：

```bash
source ~/Ascend/ascend-toolkit/set_env.sh
bash scripts/install.sh
bash scripts/env_check.sh
bash scripts/start_npu.sh
```

## 3. API 示例

### 3.1 Embedding

```bash
curl -s http://127.0.0.1:8080/embed \\
  -H "Content-Type: application/json" \\
  -d '{"texts":["如何重置Linux密码？","电子科技大学在哪里？"],"normalize":true,"max_length":512}'
```

### 3.2 Rerank

```bash
curl -s http://127.0.0.1:8080/rerank \\
  -H "Content-Type: application/json" \\
  -d '{"query":"电子科技大学的特色是什么？","documents":["电子科技大学坐落于成都...","今天天气真不错...","Qwen3 是一个强大的大语言模型系列。"],"max_length":1024,"return_sorted":true}'
```

## 4. 本目录脚本

- `test_embedding.py`：本地跑 embedding（不启服务）
- `test_reranker.py`：本地跑 reranker（不启服务）
- `download_models.py`：使用 ModelScope 下载（可选）
