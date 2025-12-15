from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from .runtime import configure_runtime

configure_runtime()

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


def _default_device() -> torch.device:
    if hasattr(torch, "npu") and getattr(torch.npu, "is_available", lambda: False)():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # 来自模型 README 的官方实现：兼容 left padding / right padding
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f"Instruct: {task_description}\nQuery:{query}"


@dataclass
class LoadedEmbeddingModel:
    tokenizer: Any
    model: Any
    device: torch.device


@dataclass
class LoadedRerankerModel:
    tokenizer: Any
    model: Any
    device: torch.device
    token_yes_id: int
    token_no_id: int
    prefix_tokens: list[int]
    suffix_tokens: list[int]


def _resolve_default_model_paths() -> tuple[str, str]:
    # 默认使用 Graduation-Project/models 下的 ModelScope 缓存目录（本机已存在）。
    embed_local = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "Qwen", "Qwen3-Embedding-0___6B")
    )
    rerank_local = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "models", "Qwen", "Qwen3-Reranker-0___6B")
    )
    return embed_local, rerank_local


def load_embedding_model(model_id_or_path: Optional[str] = None, *, device: Optional[torch.device] = None) -> LoadedEmbeddingModel:
    embed_local, _ = _resolve_default_model_paths()
    model_id_or_path = model_id_or_path or os.environ.get("QWEN_EMBED_MODEL") or (embed_local if os.path.exists(embed_local) else "Qwen/Qwen3-Embedding-0.6B")
    device = device or _default_device()

    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, padding_side="left")
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if device.type in {"cuda", "npu"} else torch.float32
    model = AutoModel.from_pretrained(model_id_or_path, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()
    return LoadedEmbeddingModel(tokenizer=tokenizer, model=model, device=device)


def embed_texts(
    loaded: LoadedEmbeddingModel,
    texts: list[str],
    *,
    max_length: int = 8192,
    normalize: bool = True,
) -> torch.Tensor:
    batch = loaded.tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    batch = {k: v.to(loaded.device) for k, v in batch.items()}
    with torch.no_grad():
        outputs = loaded.model(**batch)
        emb = last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
        if normalize:
            emb = F.normalize(emb, p=2, dim=1)
    return emb


def load_reranker_model(model_id_or_path: Optional[str] = None, *, device: Optional[torch.device] = None) -> LoadedRerankerModel:
    _, rerank_local = _resolve_default_model_paths()
    model_id_or_path = model_id_or_path or os.environ.get("QWEN_RERANK_MODEL") or (rerank_local if os.path.exists(rerank_local) else "Qwen/Qwen3-Reranker-0.6B")
    device = device or _default_device()

    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.float16 if device.type in {"cuda", "npu"} else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id_or_path, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()

    token_yes = tokenizer("yes", add_special_tokens=False).input_ids
    token_no = tokenizer("no", add_special_tokens=False).input_ids
    if not token_yes or not token_no:
        raise RuntimeError("无法从 tokenizer 获取 'yes'/'no' 的 token id")
    token_yes_id = token_yes[0]
    token_no_id = token_no[0]

    prefix = (
        "<|im_start|>system\n"
        'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
        'Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n"
        "<|im_start|>user\n"
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    prefix_tokens = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(suffix, add_special_tokens=False)

    return LoadedRerankerModel(
        tokenizer=tokenizer,
        model=model,
        device=device,
        token_yes_id=token_yes_id,
        token_no_id=token_no_id,
        prefix_tokens=prefix_tokens,
        suffix_tokens=suffix_tokens,
    )


def _format_reranker_input(instruction: str, query: str, doc: str) -> str:
    return f"<Instruct>: {instruction}\n\n<Query>: {query}\n\n<Document>: {doc}"


def rerank(
    loaded: LoadedRerankerModel,
    query: str,
    documents: list[str],
    *,
    instruction: Optional[str] = None,
    max_length: int = 8192,
) -> list[float]:
    instruction = instruction or "Given a web search query, retrieve relevant passages that answer the query"
    contents = [_format_reranker_input(instruction, query, d) for d in documents]

    # 手动拼接 prefix/suffix，确保最后一个位置预测 yes/no
    input_ids = []
    for c in contents:
        ids = loaded.prefix_tokens + loaded.tokenizer.encode(c, add_special_tokens=False)
        ids = ids[: max_length - len(loaded.suffix_tokens)] + loaded.suffix_tokens
        input_ids.append(ids)

    batch = loaded.tokenizer.pad(
        {"input_ids": input_ids},
        padding=True,
        return_tensors="pt",
    )
    batch = {k: v.to(loaded.device) for k, v in batch.items()}

    with torch.no_grad():
        outputs = loaded.model(**batch)
        last_logits = outputs.logits[:, -1, :]
        yes_logits = last_logits[:, loaded.token_yes_id]
        no_logits = last_logits[:, loaded.token_no_id]
        probs = torch.softmax(torch.stack([yes_logits, no_logits], dim=-1), dim=-1)
        yes_probs = probs[:, 0]

    return [float(x) for x in yes_probs.detach().cpu().tolist()]
