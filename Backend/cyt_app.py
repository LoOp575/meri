"""Minimal Vercel entrypoint for the isolated CYT Review application."""
from flask import Flask, redirect
from cyt_routes import cyt_bp

app = Flask(__name__)
app.register_blueprint(cyt_bp)


@app.get("/")
def home():
    """Open the dashboard at the project root instead of returning JSON."""
    return redirect("/api/cyt/ui", code=302)
