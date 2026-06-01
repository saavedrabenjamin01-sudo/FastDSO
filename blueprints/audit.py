"""
Blueprint de auditoría de FastDSO.

Ruta: /audit — vista del trail de auditoría con filtros y paginación.
"""
from datetime import datetime, timedelta

from flask import Blueprint, render_template, request
from flask_login import login_required

from extensions import db
from models import AuditLog
from utils import Pagination, require_permission

bp = Blueprint('audit', __name__)


@bp.route('/audit', methods=['GET'])
@login_required
@require_permission('audit:view')
def audit_view():
    """Trail de auditoría con filtros por acción, usuario, estado y fechas."""
    page     = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 25, type=int)

    action_filter = request.args.get('action', '').strip()
    user_filter   = request.args.get('user',   '').strip()
    status_filter = request.args.get('status', '').strip()
    date_from     = request.args.get('date_from', '').strip()
    date_to       = request.args.get('date_to',   '').strip()

    query = AuditLog.query

    if action_filter:
        query = query.filter(AuditLog.action.ilike(f'%{action_filter}%'))
    if user_filter:
        query = query.filter(AuditLog.username_snapshot.ilike(f'%{user_filter}%'))
    if status_filter:
        query = query.filter(AuditLog.status == status_filter)
    if date_from:
        try:
            query = query.filter(
                AuditLog.created_at >= datetime.strptime(date_from, '%Y-%m-%d'))
        except ValueError:
            pass
    if date_to:
        try:
            query = query.filter(
                AuditLog.created_at < datetime.strptime(date_to, '%Y-%m-%d') + timedelta(days=1))
        except ValueError:
            pass

    total = query.count()
    logs  = (query.order_by(AuditLog.created_at.desc())
             .offset((page - 1) * per_page).limit(per_page).all())

    pagination     = Pagination(page, per_page, total, logs)
    unique_actions = [a[0] for a in
                      db.session.query(AuditLog.action).distinct()
                      .order_by(AuditLog.action).all()]

    return render_template(
        'audit.html',
        logs=logs,
        pagination=pagination,
        unique_actions=unique_actions,
        filters={
            'action':    action_filter,
            'user':      user_filter,
            'status':    status_filter,
            'date_from': date_from,
            'date_to':   date_to,
        },
    )
