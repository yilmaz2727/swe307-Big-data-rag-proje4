import argparse
from pathlib import Path

from langchain_ollama import OllamaEmbeddings

from rag.chunking import chunk_markdown


EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def create_embedder() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBEDDING_MODEL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test document embeddings.")
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()

    sample_chunks = chunk_markdown(args.markdown)[:3]
    texts = [chunk.page_content for chunk in sample_chunks]
    vectors = create_embedder().embed_documents(texts)

    print(f"Embedded {len(vectors)} chunks using {EMBEDDING_MODEL}.")
    print(f"Embedding dimensions: {len(vectors[0])}")