import os
from modelscope import snapshot_download

# 设定下载目录
download_dir = os.path.expanduser("~/Graduation-Project/models")

print(f"准备下载模型到: {download_dir}")

# 1. 下载 Qwen3-Embedding-0.6B (根据截图修正 ID)
try:
    print("\n[1/3] 正在下载 Qwen3-Embedding-0.6B ...")
    # 修正点：加上了 "-0.6B" 后缀
    path1 = snapshot_download('Qwen/Qwen3-Embedding-0.6B', cache_dir=download_dir)
    print(f"SUCCESS! Embedding 模型已下载至: {path1}")
except Exception as e:
    print(f"下载 Embedding 失败: {e}")

# 2. 下载 Qwen3-Reranker-0.6B (推测 Reranker 也带后缀)
try:
    print("\n[2/3] 正在下载 Qwen3-Reranker-0.6B ...")
    # 修正点：尝试加上 "-0.6B" 后缀
    path2 = snapshot_download('Qwen/Qwen3-Reranker-0.6B', cache_dir=download_dir)
    print(f"SUCCESS! Reranker 模型已下载至: {path2}")
except Exception as e:
    # 如果带后缀的失败了，尝试不带后缀的旧名字（双重保险）
    print(f"带后缀的 Reranker 下载失败，尝试备用 ID...")
    try:
        path2 = snapshot_download('Qwen/Qwen3-Reranker', cache_dir=download_dir)
        print(f"SUCCESS! Reranker 模型已下载至: {path2}")
    except Exception as e2:
        print(f"下载 Reranker 彻底失败: {e2}")

# 3. 下载 Qwen3-0.6B (之前成功过，保留作为基座)
try:
    print("\n[3/3] 检查 Qwen3-0.6B (基座模型) ...")
    path3 = snapshot_download('Qwen/Qwen3-0.6B', cache_dir=download_dir)
    print(f"SUCCESS! Qwen3-0.6B 模型已就绪: {path3}")
except Exception as e:
    print(f"下载 Qwen3-0.6B 失败: {e}")
