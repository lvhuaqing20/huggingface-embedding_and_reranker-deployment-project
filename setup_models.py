import os
import shutil
import json
import subprocess
from modelscope import snapshot_download

# ================= 配置区域 =================
# 1. 模型下载目录
base_dir = os.path.expanduser("~/Graduation-Project/models")
# 2. ModelScope 上的准确 ID (根据你的截图确认)
emb_model_id = 'Qwen/Qwen3-Embedding-0.6B'     #
rerank_model_id = 'Qwen/Qwen3-Reranker-0.6B'    #
# 3. 代码源：Qwen3 的官方 GitHub 仓库 (用于补全缺失的 .py 文件)
github_code_url = "https://github.com/QwenLM/Qwen3.git"  #
# ===========================================

def run_cmd(cmd):
    print(f"执行命令: {cmd}")
    subprocess.check_call(cmd, shell=True)

def fix_import_bug(file_path):
    """修复 modeling_qwen.py 中缺失 accelerate 引用的 bug"""
    if not os.path.exists(file_path): return
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 如果没引用，就加在第一行
    if "init_empty_weights" in content and "from accelerate import init_empty_weights" not in content:
        print(f"  [Fix] 正在修复 {os.path.basename(file_path)} 的 import 缺失...")
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("from accelerate import init_empty_weights\n" + content)

def setup_model(model_id, code_source_dir):
    print(f"\n>>> 处理模型: {model_id} ...")
    
    # 1. 下载权重 (如果已存在会自动跳过或更新)
    try:
        model_dir = snapshot_download(model_id, cache_dir=base_dir)
        print(f"  [√] 权重已就绪: {model_dir}")
    except Exception as e:
        print(f"  [X] 下载失败: {e}")
        return

    # 2. 补全代码文件 (.py)
    print("  -> 检查并补全 Python 代码文件...")
    code_files = ["configuration_qwen.py", "modeling_qwen.py", "tokenization_qwen.py"]
    
    for filename in code_files:
        src = os.path.join(code_source_dir, filename)
        dst = os.path.join(model_dir, filename)
        
        # 如果 GitHub 里也没这文件，尝试去 src 子目录找
        if not os.path.exists(src):
            src = os.path.join(code_source_dir, "src", filename)

        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"    已复制: {filename}")
            # 顺手修复 Bug
            if filename == "modeling_qwen.py":
                fix_import_bug(dst)
        else:
            print(f"    [Warning] 在代码源中未找到 {filename}，可能导致加载失败")

    # 3. 强制修改 config.json 以启用自定义代码
    config_path = os.path.join(model_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # 添加 auto_map 映射
        config["auto_map"] = {
            "AutoConfig": "configuration_qwen.QwenConfig",
            "AutoModel": "modeling_qwen.QwenModel",
            "AutoModelForCausalLM": "modeling_qwen.QwenForCausalLM", 
            "AutoModelForSequenceClassification": "modeling_qwen.QwenForSequenceClassification"
        }
        # 统一模型类型名称，防止 transformers 不认识 "qwen3"
        config["model_type"] = "qwen"
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        print("  [√] config.json 已修正 (添加 auto_map)")

def main():
    # 1. 先把代码仓库拉下来 (作为“零件库”)
    code_dir = os.path.join(base_dir, "Qwen3_Code_Repo")
    if not os.path.exists(code_dir):
        print("\n>>> 正在克隆 GitHub 代码仓库 (用于补全缺失文件)...")
        try:
            run_cmd(f"git clone {github_code_url} {code_dir}")
        except:
            print("[Error] Git clone 失败，请检查网络或代理。")
            return
    else:
        print(f"\n>>> 代码仓库已存在: {code_dir}")

    # 2. 分别处理 Embedding 和 Reranker
    setup_model(emb_model_id, code_dir)
    setup_model(rerank_model_id, code_dir)

    print("\n====== 所有模型准备就绪！请重新运行测试脚本 ======")

if __name__ == "__main__":
    main()
