#!/usr/bin/env python3
"""
WSGI entry point for Gunicorn.
Запуск: gunicorn wsgi:app -b 0.0.0.0:5050 -w 4
"""
from server import app

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050)