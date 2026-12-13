"""Application entrypoint for the NLP Customer Support Chatbot Flask server."""

from __future__ import annotations

from config import FLASK_DEBUG, FLASK_HOST, FLASK_PORT
from src.api.routes import create_app


app = create_app(eager_load=True)


if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG)
