"""Minimal Vercel entrypoint for the isolated CYT Review application."""
from flask import Flask, redirect
from cyt_routes import cyt_bp
from swmp_routes import swmp_bp

app = Flask(__name__)
app.register_blueprint(cyt_bp)
app.register_blueprint(swmp_bp)


@app.get("/review/<symbol>")
def coin_review_page(symbol: str):
    """Serve a dedicated URL for one futures symbol's CYT review."""
    import re
    from pathlib import Path
    from flask import abort, send_from_directory

    if not re.fullmatch(r"[A-Z0-9]{3,30}", symbol.upper()):
        abort(404)
    ui_dir = Path(__file__).resolve().parent / "cyt_ui"
    return send_from_directory(ui_dir, "index.html")


@app.get("/")
def home():
    """Open the dashboard at the project root instead of returning JSON."""
    return redirect("/api/cyt/ui", code=302)
