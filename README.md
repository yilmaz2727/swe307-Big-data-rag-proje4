# SAÜ Regulation Q&A

A local Flask application for asking questions about Sakarya University's education and examination regulations. It answers in Turkish or English and displays the regulation articles retrieved for each answer.

## How it works

1. **Convert** the regulation PDF to Markdown with Docling.
2. **Index** article-based text chunks in ChromaDB using Qwen3 embeddings from Ollama. Each chunk keeps its source filename and article label.
3. **Retrieve** an explicitly requested article or use cosine similarity to find relevant material.
4. **Answer** with Llama 3.2 using the retrieved excerpts, and return the article labels alongside the answer.

## Run locally

Install Python 3.10 or later and Ollama. Start Ollama before indexing or asking questions.

```bash
git clone https://github.com/yilmaz2727/swe307-Big-data-rag-proje4.git
cd swe307-Big-data-rag-proje4
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b

python -m rag.convert data/pdf/SauPdf.pdf
python -m rag.vector_store index data/markdown/SauPdf.md

python -m flask --app main run
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` before installing the dependencies.

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), choose an answer language, and enter a question. Run the conversion and indexing commands again when the source PDF changes.

## Try it from the command line

```bash
python -m rag.generation "Madde 5 neyi düzenliyor?" --language tr
```

The command prints the generated answer, followed by the article labels and source filenames used to produce it.
