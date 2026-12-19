"""Bundle the fitted model and source into a double-clickable offline page."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    page = (ROOT / "web/index.html").read_text(encoding="utf-8")
    for token, source in [("@@MODEL@@", "results/model.json"), ("@@STYLE@@", "web/style.css"),
                          ("@@APP@@", "web/app.js")]:
        page = page.replace(token, (ROOT / source).read_text(encoding="utf-8"))
    (ROOT / "GrainLab.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    build()
