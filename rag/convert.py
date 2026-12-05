import argparse
from pathlib import Path

from docling.document_converter import DocumentConverter


def pdf_to_markdown(pdf_path: Path) -> Path:
    if not pdf_path.is_file():
       raise FileNotFoundError(f"PDF not found: {pdf_path}")

    result = DocumentConverter().convert(str(pdf_path))
    markdown = result.document.export_to_markdown()

    output_dir = Path("data/markdown")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{pdf_path.stem}.md"
    output_path.write_text(markdown, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a PDF file to Markdown.")
    parser.add_argument("pdf", type=Path)
    args = parser.parse_args()

    output_path = pdf_to_markdown(args.pdf)
    print(f"Markdown saved to {output_path}")