"""
Flask extensions — instancias sin app.
Importar desde aquí para evitar imports circulares.
"""
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager

db           = SQLAlchemy()
login_manager = LoginManager()
