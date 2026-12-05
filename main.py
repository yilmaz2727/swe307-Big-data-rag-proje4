from flask import Flask, render_template, request

from rag.generation import answer_question


app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    question = ""
    language = "en"
    answer = None
    sources = []
    error = None
    status = 200

    if request.method == "POST":
        question = request.form.get("question", "").strip()
        language = request.form.get("language", "en")

        app.logger.warning("Soru alındı: %s", bool(question))

        if not question:
            answer = "Lütfen bir soru yazın."
            sources = []
        else:
            answer, sources = answer_question(question, language=language)
            app.logger.warning(
                "Yanıt: %r | Kaynak sayısı: %d", answer, len(sources)
            )
            if not answer.strip():
                answer = "Model boş yanıt döndürdü."

    return render_template(
        "index.html",
        question=question,
        language=language,
        answer=answer,
        sources=sources,
        error=error,
    ), status