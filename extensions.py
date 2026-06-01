"""
Flask extensions — instancias sin app.
Importar desde aquí para evitar imports circulares.
"""
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()
