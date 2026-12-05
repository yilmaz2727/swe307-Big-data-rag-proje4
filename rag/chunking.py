import argparse
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


ARTICLE_HEADING = re.compile(
    r"\b(?P<article>(?:(?:GEÇİCİ|EK)\s+)?MADDE\s+\d+)\s*[-–—]"
)


def chunk_markdown(markdown_path: Path) -> list[Document]:
    markdown = markdown_path.read_text(encoding="utf-8")
    headings = list(ARTICLE_HEADING.finditer(markdown))

    if not headings:
        raise ValueError("No article headings found in the Markdown file.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    documents = []

    for index, heading in enumerate(headings):
        start = heading.start()
        end = headings[index + 1].start() if index + 1 < len(headings) else len(markdown)
        article_text = markdown[start:end].strip()

        documents.extend(
            splitter.create_documents(
                texts=[article_text],
                metadatas=[
                    {
                        "source": markdown_path.name,
                        "article": heading.group("article"),
                    }
                ],
            )
        )

    return documents


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split regulation articles into chunks."
    )
    parser.add_argument("markdown", type=Path)
    args = parser.parse_args()

    chunks = chunk_markdown(args.markdown)
    articles = list(dict.fromkeys(chunk.metadata["article"] for chunk in chunks))

    print(f"Found {len(articles)} articles and created {len(chunks)} chunks.")
    print("First 10 article headings:", ", ".join(articles[:10]))