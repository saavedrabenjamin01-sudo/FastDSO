"""
Entrypoint de Vercel (runtime Python serverless).

Reutiliza el objeto `app` de módulo ya existente en app.py — al importarlo,
init_database() corre incondicionalmente (ver Fase 0 de la migración a
Supabase), así que el esquema/seed de RBAC/admin quedan listos en el
primer cold start de la función.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from app import app as app  # noqa: E402,F401
