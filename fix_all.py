import os
import shutil
import json

# 定义路径
base_model_dir = os.path.expanduser("~/Graduation-Project/models/Qwen/Qwen3-0___6B")
emb_model_dir = os.path.expanduser("~/Graduation-Project/models/Qwen/Qwen3-Embedding-0___6B")
rerank_model_dir = os.path.expanduser("~/Graduation-Project/models/Qwen/Qwen3-Reranker-0___6B")

# 需要复制的文件列表
files_to_copy = ["configuration_qwen.py", "modeling_qwen.py", "tokenization_qwen.py"]

def fix_model(target_dir, model_name):
    print(f"\n正在修复 {model_name} ...")
    
    # 1. 检查基座模型里有没有代码
    src_files = [f for f in files_to_copy if os.path.exists(os.path.join(base_model_dir, f))]
    if not src_files:
        print(f"[Error] 基座模型 {base_model_dir} 里也没有代码文件！请先确认基座模型下载完整。")
        return

    # 2. 复制代码文件
    for filename in src_files:
        src = os.path.join(base_model_dir, filename)
        dst = os.path.join(target_dir, filename)
        shutil.copy(src, dst)
        print(f"  - 已复制 {filename}")
        
        # 3. 修复 init_empty_weights Bug (如果存在)
        if filename == "modeling_qwen.py":
            with open(dst, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if "init_empty_weights" in content and "from accelerate import init_empty_weights" not in content:
                print(f"  - 正在修复 {filename} 中的 import Bug...")
                new_content = "from accelerate import init_empty_weights\n" + content
                with open(dst, 'w', encoding='utf-8') as f:
                    f.write(new_content)

    # 4. 修改 config.json 添加 auto_map
    config_path = os.path.join(target_dir, "config.json")
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # 强制添加 auto_map，告诉它用我们刚才复制进去的文件
        config["auto_map"] = {
            "AutoConfig": "configuration_qwen.QwenConfig",
            "AutoModel": "modeling_qwen.QwenModel",
            "AutoModelForCausalLM": "modeling_qwen.QwenForCausalLM", 
            "AutoModelForSequenceClassification": "modeling_qwen.QwenForSequenceClassification"
        }
        # 确保 model_type 匹配代码里的定义 (通常 Qwen3 代码里定义的 model_type 是 "qwen")
        # 这里我们先不改 model_type，只加 auto_map，让 trust_remote_code 生效
        
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        print(f"  - 已更新 config.json (添加了 auto_map)")
        
    except Exception as e:
        print(f"  - 修改 config.json 失败: {e}")

# 执行修复
fix_model(emb_model_dir, "Embedding 模型")
fix_model(rerank_model_dir, "Reranker 模型")

print("\n[Done] 所有修复工作已完成！")
