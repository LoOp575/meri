"""Minimal Vercel entrypoint for the isolated CYT Review application."""
from flask import Flask
from cyt_routes import cyt_bp

app = Flask(__name__)
app.register_blueprint(cyt_bp)

@app.get("/")
def home():
    return {"ok": True, "service": "MERI CYT Review", "ui": "/api/cyt/ui"}
