"""
Blueprint de autenticación y shell global de FastDSO.

Rutas:  /login  /logout  /  /home
Además registra:
  - Flask-Login user_loader
  - Context processors globales (inject_globals, inject_sidebar_counts)
"""
from datetime import date, datetime

from flask import (
    Blueprint, flash, redirect, render_template,
    request, url_for,
)
from flask_login import (
    current_user, login_required, login_user, logout_user,
)
from werkzeug.security import check_password_hash

from extensions import db, login_manager
from models import (
    DistributionRecord, Prediction, Run,
    ROLES, ROLE_PERMISSIONS, PERMISSION_MODULES,
    StockCD, StockSnapshot,
    User,
)
from utils import is_mobile_request, is_wms_mobile_user

bp = Blueprint('auth', __name__)


# ---------------------------------------------------------------------------
# Flask-Login: user loader
# ---------------------------------------------------------------------------

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# ---------------------------------------------------------------------------
# Context processors globales — @bp.app_context_processor aplica a TODOS
# los templates, no sólo a las rutas de este blueprint.
# ---------------------------------------------------------------------------

@bp.app_context_processor
def inject_globals():
    """Inyecta helpers de permisos y constantes RBAC en todos los templates."""
    def can(permission_code):
        if current_user and current_user.is_authenticated:
            return current_user.has_permission(permission_code)
        return False

    return {
        'date':               date,
        'ROLES':              ROLES,
        'ROLE_PERMISSIONS':   ROLE_PERMISSIONS,
        'PERMISSION_MODULES': PERMISSION_MODULES,
        'can':                can,
    }


@bp.app_context_processor
def inject_sidebar_counts():
    """Inyecta sidebar_counts en todos los templates que extienden base.html."""
    try:
        sales_count      = DistributionRecord.query.count()
        sku_sales        = db.session.query(DistributionRecord.product_id).distinct().count()
        store_stock_skus = db.session.query(StockSnapshot.product_id).distinct().count()
        cd_stock_skus    = (
            db.session.query(StockCD.product_id)
            .filter(StockCD.quantity > 0)
            .distinct()
            .count()
        )
        latest_week = db.session.query(db.func.max(Prediction.target_period_start)).scalar()
        predictions_count = (
            Prediction.query
            .filter(Prediction.target_period_start == latest_week)
            .count()
        ) if latest_week else 0

        pending_approvals_count = 0
        if current_user.is_authenticated and current_user.has_permission('runs:approve'):
            pending_approvals_count = Run.query.filter_by(status='PENDING_APPROVAL').count()

        counts = {
            'dashboard':        sales_count,
            'upload':           sku_sales,
            'stock_store':      store_stock_skus,
            'stock_cd':         cd_stock_skus,
            'predictions':      predictions_count,
            'pending_approvals': pending_approvals_count,
        }
    except Exception:
        counts = {k: 0 for k in
                  ('dashboard', 'upload', 'stock_store', 'stock_cd',
                   'predictions', 'pending_approvals')}

    return dict(sidebar_counts=counts)


# ---------------------------------------------------------------------------
# Rutas de autenticación
# ---------------------------------------------------------------------------

@bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('auth.home'))

    if request.method == 'POST':
        username = (request.form.get('username') or '').strip().lower()
        password =  request.form.get('password') or ''

        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            if not user.is_active:
                flash('Tu cuenta está desactivada. Contacta al administrador.', 'danger')
                return render_template('login.html')
            login_user(user)
            next_url = request.args.get('next') or request.form.get('next')
            if next_url and next_url.startswith('/') and not next_url.startswith('//'):
                return redirect(next_url)
            if is_mobile_request(request) and is_wms_mobile_user(user):
                return redirect(url_for('wms_mobile_home'))
            return redirect(url_for('auth.home'))

        flash('Credenciales inválidas.', 'danger')

    return render_template('login.html')


@bp.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('auth.login'))


@bp.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('auth.home'))
    return redirect(url_for('auth.login'))


@bp.route('/home')
@login_required
def home():
    if (is_mobile_request(request)
            and is_wms_mobile_user(current_user)
            and (current_user.role or '') != 'Admin'):
        return redirect(url_for('wms_mobile_home'))
    return render_template('home.html')
