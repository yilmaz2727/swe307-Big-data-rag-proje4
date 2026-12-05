import argparse
from pathlib import Path

import chromadb
from langchain_core.documents import Document

from rag.chunking import chunk_markdown
from rag.embeddings import create_embedder


DB_PATH = Path("data/chroma")
COLLECTION_NAME = "sau_regulation"


def open_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def index_markdown(markdown_path: Path) -> int:
    chunks = chunk_markdown(markdown_path)
    texts = [chunk.page_content for chunk in chunks]
    vectors = create_embedder().embed_documents(texts)

    collection = open_collection()
    source = markdown_path.name
    chunk_ids = [f"{source}:{index}" for index in range(len(chunks))]
    previous_ids = collection.get(where={"source": source})["ids"]

    collection.upsert(
        ids=chunk_ids,
        documents=texts,
        embeddings=vectors,
        metadatas=[chunk.metadata for chunk in chunks],
    )

    stale_ids = sorted(set(previous_ids) - set(chunk_ids))
    if stale_ids:
        collection.delete(ids=stale_ids)

    return len(chunks)


def search_chunks(question: str, top_k: int = 4) -> list[Document]:
    collection = open_collection()
    count = collection.count()

    if count == 0:
        raise RuntimeError("The collection is empty. Index the Markdown file first.")

    query_vector = create_embedder().embed_query(question)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, count),
        include=["documents", "metadatas"],
    )

    return [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(
            results["documents"][0],
            results["metadatas"][0],
            strict=True,
        )
    ]


def get_article_chunks(article: str) -> list[Document]:
    result = open_collection().get(
        where={"article": article},
        include=["documents", "metadatas"],
    )

    rows = sorted(
        zip(result["ids"], result["documents"], result["metadatas"], strict=True),
        key=lambda row: int(row[0].rsplit(":", 1)[1]),
    )

    return [
        Document(page_content=text, metadata=metadata)
        for _, text, metadata in rows
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index or search the regulation.")
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index")
    index_parser.add_argument("markdown", type=Path)

    search_parser = commands.add_parser("search")
    search_parser.add_argument("question")

    args = parser.parse_args()

    if args.command == "index":
        count = index_markdown(args.markdown)
        print(f"Indexed {count} chunks in {DB_PATH}.")
    else:
        for chunk in search_chunks(args.question):
            print(f"\n{chunk.metadata['article']} | {chunk.metadata['source']}")
            print(chunk.page_content)