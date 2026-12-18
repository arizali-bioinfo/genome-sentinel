"""WSGI entry point for production hosting (Render, Railway, PythonAnywhere).

    gunicorn wsgi:app

The model is trained once, when the worker boots, and then frozen — the same
behaviour as `python run.py`.
"""
from genome_sentinel.api import create_app

app = create_app(train_on_start=True)
