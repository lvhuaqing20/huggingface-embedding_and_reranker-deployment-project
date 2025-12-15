from hf_deploy.models import load_reranker_model, rerank


def main() -> None:
    loaded = load_reranker_model()
    print("[Info] device:", loaded.device)
    query = "电子科技大学的特色是什么？"
    docs = [
        "电子科技大学坐落于成都，是一所完整覆盖整个电子信息类学科，以电子信息科学技术为核心的大学。",
        "今天天气真不错，适合去公园散步。",
        "Qwen3 是一个强大的大语言模型系列。",
    ]
    scores = rerank(loaded, query, docs, max_length=1024)
    results = sorted(list(enumerate(zip(docs, scores))), key=lambda x: x[1][1], reverse=True)
    print("-" * 30)
    print("[Success] rerank OK")
    for i, (doc, score) in results:
        print(f"idx={i} score={score:.4f} doc={doc}")
    print("-" * 30)


if __name__ == "__main__":
    main()
