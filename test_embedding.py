from hf_deploy.models import embed_texts, load_embedding_model


def main() -> None:
    loaded = load_embedding_model()
    print("[Info] device:", loaded.device)
    texts = ["如何重置Linux密码？", "电子科技大学在哪里？"]
    emb = embed_texts(loaded, texts, max_length=512, normalize=True)
    print("-" * 30)
    print("[Success] embedding OK")
    print("shape:", tuple(emb.shape))
    print("sample[:10]:", emb[0][:10].detach().cpu().tolist())
    print("-" * 30)


if __name__ == "__main__":
    main()
