"""Runs the ShelfCast API on a free Hugging Face Space (Gradio SDK).

A Gradio Space simply runs `python app.py` and shows whatever serves on port 7860, so this starts
the ShelfCast FastAPI app there. The Space's page opens on the interactive API docs.
"""
import uvicorn

from shelfcast.api import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, proxy_headers=True, forwarded_allow_ips="*")
