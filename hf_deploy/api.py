from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .models import embed_texts, load_embedding_model, load_reranker_model, rerank


app = FastAPI(title="Qwen3 Embedding & Reranker (Transformers)")


class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1)
    max_length: int = 8192
    normalize: bool = True


class EmbedResponse(BaseModel):
    embeddings: list[list[float]]
    dim: int


class RerankRequest(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1)
    instruction: Optional[str] = None
    max_length: int = 8192
    return_sorted: bool = False


class RerankItem(BaseModel):
    index: int
    document: str
    score: float


class RerankResponse(BaseModel):
    results: list[RerankItem]


_embed_loaded = None
_rerank_loaded = None


@app.on_event("startup")
def _startup() -> None:
    global _embed_loaded, _rerank_loaded
    _embed_loaded = load_embedding_model()
    _rerank_loaded = load_reranker_model()


@app.get("/health")
def health() -> dict:
    # 与 ModelArts/ModelEngine 自定义镜像健康检查示例兼容：
    # - 返回 200 即表示健康；内容无强制，但示例常用 {"health": "true"}
    return {"ok": True, "health": "true"}


@app.post("/embed", response_model=EmbedResponse)
def do_embed(req: EmbedRequest) -> EmbedResponse:
    emb = embed_texts(_embed_loaded, req.texts, max_length=req.max_length, normalize=req.normalize)
    emb_list = emb.detach().cpu().tolist()
    dim = len(emb_list[0]) if emb_list else 0
    return EmbedResponse(embeddings=emb_list, dim=dim)


@app.post("/rerank", response_model=RerankResponse)
def do_rerank(req: RerankRequest) -> RerankResponse:
    scores = rerank(
        _rerank_loaded,
        req.query,
        req.documents,
        instruction=req.instruction,
        max_length=req.max_length,
    )
    results = [RerankItem(index=i, document=d, score=s) for i, (d, s) in enumerate(zip(req.documents, scores))]
    if req.return_sorted:
        results.sort(key=lambda x: x.score, reverse=True)
    return RerankResponse(results=results)
