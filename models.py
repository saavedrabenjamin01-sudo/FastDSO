"""
Modelos SQLAlchemy de FastDSO.

Importar `db` desde extensions para evitar imports circulares.
Todos los modelos comparten la misma instancia de SQLAlchemy y por tanto
el mismo metadata; las relaciones con string-ref ('Product', 'Store', etc.)
se resuelven correctamente en tiempo de primera consulta.
"""
import json
from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy import func as sa_func

from extensions import db


# ---------------------------------------------------------------------------
# RBAC — definido aquí para que User.has_permission() pueda referenciarlo
# sin crear imports circulares. app.py importa estos valores desde models.
# ---------------------------------------------------------------------------
ROLES = ['Admin', 'Management', 'CategoryManager', 'WarehouseOps',
         'WarehouseManager', 'WarehouseOperator', 'Viewer']

ROLE_PERMISSIONS = {
    'Admin': [
        'dashboard:view', 'sales:upload', 'sales_macro:upload', 'stock_store:upload', 'stock_cd:upload',
        'stock:query', 'stock:upload', 'stock:export', 'distribution:generate', 'distribution:export',
        'distribution:manual', 'distribution:edit',
        'forecast_v2:view', 'forecast_v2:run', 'runs:view', 'runs:submit', 'runs:approve',
        'admin:users', 'admin:reset', 'audit:view',
        'rebalancing:view', 'rebalancing:run', 'slow_stock:view', 'slow_stock:run',
        'store_health:view', 'alerts:view',
        'planner:view', 'planner:operate', 'planner:manage', 'planner:approve', 'planner:assign_picker',
        'wms:view', 'wms:moves', 'wms:pick', 'wms:kpis', 'wms:count_manage', 'wms:count_execute',
        'wms:replen_manage', 'wms:replen_execute', 'wms:receive_manage', 'wms:pack_manage',
        'users:manage', 'roles:manage',
    ],
    'Management': [
        'dashboard:view', 'stock:query', 'stock:export', 'distribution:export', 'distribution:edit',
        'forecast_v2:view', 'runs:view', 'runs:approve', 'audit:view',
        'rebalancing:view', 'slow_stock:view', 'store_health:view', 'alerts:view',
        'planner:view', 'planner:manage', 'planner:approve', 'wms:view', 'wms:kpis',
    ],
    'CategoryManager': [
        'dashboard:view', 'sales:upload', 'sales_macro:upload',
        'distribution:generate', 'distribution:export', 'distribution:manual', 'distribution:edit',
        'forecast_v2:view', 'forecast_v2:run', 'runs:view', 'runs:submit',
        'rebalancing:view', 'rebalancing:run',
        'slow_stock:view', 'slow_stock:run', 'store_health:view', 'alerts:view',
        'planner:view',
    ],
    'WarehouseOps': [
        'dashboard:view', 'stock_store:upload', 'stock_cd:upload', 'stock:query', 'stock:upload',
        'distribution:export', 'rebalancing:view', 'rebalancing:run',
        'slow_stock:view', 'slow_stock:run', 'store_health:view', 'alerts:view',
        'planner:view', 'planner:operate', 'planner:assign_picker',
        'wms:view', 'wms:moves', 'wms:kpis',
        'wms:count_manage', 'wms:count_execute',
        'wms:replen_manage', 'wms:replen_execute', 'wms:receive_manage', 'wms:pack_manage',
    ],
    'WarehouseManager': [
        'dashboard:view', 'stock:query', 'stock_store:upload', 'stock_cd:upload', 'stock:upload',
        'planner:view', 'planner:operate', 'planner:assign_picker', 'planner:approve',
        'wms:view', 'wms:moves', 'wms:kpis', 'alerts:view', 'store_health:view',
        'wms:count_manage', 'wms:count_execute',
        'wms:replen_manage', 'wms:replen_execute', 'wms:receive_manage', 'wms:pack_manage',
    ],
    'WarehouseOperator': [
        'wms:view', 'wms:pick', 'wms:count_execute', 'wms:replen_execute',
    ],
    'Viewer': [
        'dashboard:view', 'stock:query', 'alerts:view',
    ],
}

PERMISSION_MODULES = {
    'Dashboard':        ['dashboard:view'],
    'Ventas':           ['sales:upload', 'sales_macro:upload'],
    'Stock':            ['stock_store:upload', 'stock_cd:upload', 'stock:upload', 'stock:query', 'stock:export'],
    'Distribución':     ['distribution:generate', 'distribution:export', 'distribution:manual', 'distribution:edit'],
    'Forecast':         ['forecast_v2:view', 'forecast_v2:run'],
    'Corridas':         ['runs:view', 'runs:submit', 'runs:approve'],
    'Rebalanceo':       ['rebalancing:view', 'rebalancing:run'],
    'Inventario lento': ['slow_stock:view', 'slow_stock:run', 'store_health:view', 'alerts:view'],
    'Planner':          ['planner:view', 'planner:operate', 'planner:manage', 'planner:approve', 'planner:assign_picker'],
    'WMS':              ['wms:view', 'wms:moves', 'wms:pick', 'wms:kpis', 'wms:count_manage', 'wms:count_execute',
                         'wms:replen_manage', 'wms:replen_execute', 'wms:receive_manage', 'wms:pack_manage'],
    'Administración':   ['admin:users', 'admin:reset', 'audit:view', 'users:manage', 'roles:manage'],
}

# Etiquetas humanas por código de permiso, para que la UI de roles no muestre
# códigos crudos (ej. "wms:replen_execute") sin explicación. `seed_rbac()`
# usa `description` para poblar/actualizar Permission.description.
PERMISSION_LABELS = {
    'dashboard:view':        {'label': 'Ver dashboard', 'description': 'Acceso al Dashboard principal de KPIs'},
    'sales:upload':          {'label': 'Cargar ventas', 'description': 'Puede subir archivos de ventas (capa granular, Generador de distribución)'},
    'sales_macro:upload':    {'label': 'Cargar ventas macro', 'description': 'Puede subir archivos de ventas semanales agregadas (capa macro)'},
    'stock_store:upload':    {'label': 'Cargar stock tiendas', 'description': 'Puede subir archivos de stock de tiendas'},
    'stock_cd:upload':       {'label': 'Cargar stock CD', 'description': 'Puede subir archivos de stock del Centro de Distribución'},
    'stock:upload':          {'label': 'Cargar stock', 'description': 'Puede subir archivos de stock (uso general)'},
    'stock:query':           {'label': 'Consultar stock', 'description': 'Acceso a la consulta detallada de inventario por producto y tienda'},
    'stock:export':          {'label': 'Exportar stock', 'description': 'Puede exportar consultas de stock a Excel'},
    'distribution:generate': {'label': 'Generar distribución', 'description': 'Puede ejecutar el motor de distribución para generar sugerencias'},
    'distribution:export':   {'label': 'Exportar distribución', 'description': 'Puede exportar corridas de distribución a Excel'},
    'distribution:manual':   {'label': 'Distribución manual', 'description': 'Puede cargar un plan de distribución propio desde archivo'},
    'distribution:edit':     {'label': 'Editar distribución', 'description': 'Puede ajustar manualmente las cantidades sugeridas en una corrida'},
    'forecast_v2:view':      {'label': 'Ver forecast', 'description': 'Acceso al módulo de Forecast de Compra'},
    'forecast_v2:run':       {'label': 'Ejecutar forecast', 'description': 'Puede correr el forecast de compra (individual, masivo o por categoría)'},
    'runs:view':             {'label': 'Ver corridas', 'description': 'Acceso al Centro de Corridas (historial y comparación)'},
    'runs:submit':           {'label': 'Enviar corridas a aprobación', 'description': 'Puede enviar una corrida en borrador a aprobación'},
    'runs:approve':          {'label': 'Aprobar corridas', 'description': 'Puede aprobar o rechazar una corrida de distribución pendiente'},
    'rebalancing:view':      {'label': 'Ver rebalanceo', 'description': 'Acceso al módulo de Redistribución tienda-a-tienda'},
    'rebalancing:run':       {'label': 'Ejecutar rebalanceo', 'description': 'Puede generar sugerencias de redistribución tienda-a-tienda'},
    'slow_stock:view':       {'label': 'Ver stock lento', 'description': 'Acceso al módulo de Stock Lento'},
    'slow_stock:run':        {'label': 'Ejecutar stock lento', 'description': 'Puede generar sugerencias de redistribución de stock sin movimiento'},
    'store_health:view':     {'label': 'Ver salud de tiendas', 'description': 'Acceso al Índice de Salud de Tiendas'},
    'alerts:view':           {'label': 'Ver alertas', 'description': 'Acceso al módulo de Alertas (quiebres, sobrestock, SKUs sin movimiento)'},
    'planner:view':          {'label': 'Ver FastPlanner', 'description': 'Acceso de solo lectura al Kanban de FastPlanner'},
    'planner:operate':       {'label': 'Operar FastPlanner', 'description': 'Puede mover planes entre etapas del Kanban (en progreso, empacado, despachado)'},
    'planner:manage':        {'label': 'Gestionar FastPlanner', 'description': 'Acceso completo de gestión al Kanban de FastPlanner'},
    'planner:approve':       {'label': 'Aprobar planes FastPlanner', 'description': 'Puede aprobar planes de distribución en FastPlanner'},
    'planner:assign_picker': {'label': 'Asignar pickers', 'description': 'Puede asignar operadores a olas de picking en FastPlanner'},
    'wms:view':              {'label': 'Ver WMS', 'description': 'Acceso de solo lectura al inventario por ubicación del WMS'},
    'wms:moves':             {'label': 'Movimientos de WMS', 'description': 'Puede registrar movimientos manuales de inventario entre ubicaciones'},
    'wms:pick':              {'label': 'Hacer picking', 'description': 'Puede ejecutar picking móvil de olas asignadas'},
    'wms:kpis':              {'label': 'Ver KPIs de WMS', 'description': 'Acceso al panel de indicadores del WMS'},
    'wms:count_manage':      {'label': 'Gestionar conteos cíclicos', 'description': 'Puede crear y revisar conteos cíclicos en el WMS'},
    'wms:count_execute':     {'label': 'Ejecutar conteos cíclicos', 'description': 'Puede registrar el conteo físico de un conteo cíclico asignado'},
    'wms:replen_manage':     {'label': 'Gestionar reposición interna', 'description': 'Puede crear y administrar corridas de reposición interna'},
    'wms:replen_execute':    {'label': 'Ejecutar reposición interna', 'description': 'Puede confirmar tareas de reposición interna BULK→PICK asignadas'},
    'wms:receive_manage':    {'label': 'Gestionar recepción', 'description': 'Puede gestionar la recepción de mercadería en el WMS'},
    'wms:pack_manage':       {'label': 'Gestionar packing', 'description': 'Puede gestionar el proceso de empaque (Packing) del WMS'},
    'admin:users':           {'label': 'Gestionar usuarios', 'description': 'Crear, editar rol y activar/desactivar usuarios del sistema'},
    'admin:reset':           {'label': 'Reset de datos', 'description': 'Puede resetear/eliminar predicciones y datos cargados desde Administración'},
    'audit:view':            {'label': 'Ver auditoría', 'description': 'Acceso al registro de auditoría (Audit Trail) de acciones del sistema'},
    'users:manage':          {'label': 'Gestionar usuarios (reservado)', 'description': 'No usado actualmente por ninguna ruta — reservado para uso futuro'},
    'roles:manage':          {'label': 'Gestionar perfiles y permisos', 'description': 'Puede crear perfiles y configurar qué permisos tiene cada uno'},
}


# ---------------------------------------------------------------------------
# Constantes de dominio expuestas junto a sus modelos
# ---------------------------------------------------------------------------
RUN_WORKFLOW_STATUSES = ['DRAFT', 'PENDING_APPROVAL', 'APPROVED', 'REJECTED', 'CANCELED', 'completed']

PLAN_STATUSES   = ['APPROVED', 'IN_PROGRESS', 'PACKED', 'DISPATCHED', 'CLOSED', 'BLOCKED']
PLAN_URGENCIES  = ['LOW', 'MEDIUM', 'URGENT']

PLANNER_WMS_EVENT_TYPES = [
    'WAVE_CREATED', 'WAVE_CREATION_FAILED', 'PICKER_ASSIGNED', 'PICKER_REASSIGNED',
    'PICKING_STARTED', 'PICKING_COMPLETED', 'PICKING_SHORTAGE_REPORTED',
    'WAVE_CLOSED', 'WMS_STATUS_SYNCED'
]

INVENTORY_EVENT_TYPES = [
    'CD_RECEIPT', 'CD_ADJUSTMENT',
    'STORE_SALE', 'STORE_RECEIPT',
    'PLANNER_INCIDENT_TO_HOLD', 'HOLD_RELEASE_TO_CD',
    'STORE_INBOUND_FROM_FOLIO',
]

WMS_STOCK_BUCKETS       = ('MAIN', 'WEB')
WMS_WAVE_SOURCES        = ['PLANNER', 'MANUAL_WEB', 'MANUAL_OTHER']
WMS_WAVE_ACTIVE_STATUSES = ('READY_TO_ASSIGN', 'ASSIGNED', 'IN_PROGRESS')
WMS_WAVE_TERMINAL       = ('PICKED', 'CLOSED', 'DONE')
WMS_URGENCY_RANK        = {'URGENT': 1, 'MEDIUM': 2, 'LOW': 3}

PICK_WAVE_STATUSES  = ['RELEASED', 'IN_PROGRESS', 'DONE', 'NEEDS_REVIEW', 'CANCELLED']
PICK_WAVE_PRIORITIES = ['LOW', 'MEDIUM', 'URGENT']
PICK_TASK_STATUSES  = ['OPEN', 'PICKING', 'DONE', 'CANCELLED']

WMS_PICK_ISSUE_REASONS = [
    'NO_STOCK', 'DAMAGED', 'NOT_FOUND', 'LOCATION_BLOCKED',
    'MIXED_SKU', 'COUNT_MISMATCH', 'QUALITY_HOLD', 'OTHER'
]
WMS_SCAN_TYPES = ['LOCATION', 'PRODUCT']

WMS_CC_RUN_STATUSES   = ['DRAFT', 'ASSIGNED', 'IN_PROGRESS', 'COMPLETED', 'REVIEW_PENDING', 'CLOSED']
WMS_CC_TASK_STATUSES  = ['OPEN', 'COUNTED', 'REVIEWED', 'ADJUSTED', 'REJECTED']
WMS_CC_VARIANCE_TYPES = ['MATCH', 'SHORT', 'OVER', 'NOT_COUNTED']

WMS_REPLEN_RUN_STATUSES  = ['DRAFT', 'ASSIGNED', 'IN_PROGRESS', 'COMPLETED', 'CLOSED']
WMS_REPLEN_TASK_STATUSES = ['OPEN', 'IN_PROGRESS', 'DONE', 'CANCELLED']

WMS_RECV_RUN_STATUSES  = ['DRAFT', 'IN_PROGRESS', 'COMPLETED', 'CANCELLED']
WMS_RECV_LINE_STATUSES = ['OPEN', 'RECEIVED', 'CANCELLED']
WMS_RECV_SOURCE_TYPES  = ['PURCHASE', 'RETURN', 'TRANSFER', 'ADJUSTMENT', 'OTHER']

WMS_PACK_RUN_STATUSES     = ['DRAFT', 'IN_PROGRESS', 'PACKED', 'READY_TO_DISPATCH', 'DISPATCHED', 'CLOSED']
WMS_PACK_LINE_STATUSES    = ['OPEN', 'PARTIAL', 'PACKED']
WMS_PACK_PACKAGE_STATUSES = ['OPEN', 'CLOSED', 'DISPATCHED']
WMS_PACK_TYPES            = ['STORE_TRANSFER', 'WEB_ORDER', 'MANUAL']


# ===========================================================================
# Auth / RBAC models
# ===========================================================================

class User(db.Model, UserMixin):
    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role          = db.Column(db.String(50), nullable=False, default='Viewer')
    role_id       = db.Column(db.Integer, db.ForeignKey('role.id'), nullable=True, index=True)
    is_active     = db.Column(db.Boolean, nullable=False, default=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def has_permission(self, permission):
        if self.role == 'Admin':
            return True
        if self.role_id:
            role_obj = db.session.get(Role, self.role_id)
            if role_obj:
                if role_obj.name == 'Admin':
                    return True
                exists_q = db.session.query(
                    db.exists()
                    .where(RolePermission.role_id == self.role_id)
                    .where(RolePermission.permission_id == Permission.id)
                    .where(Permission.code == permission)
                ).scalar()
                return bool(exists_q)
        return permission in ROLE_PERMISSIONS.get(self.role, [])

    def get_permissions(self):
        if self.role == 'Admin':
            return list(set(p for perms in ROLE_PERMISSIONS.values() for p in perms))
        if self.role_id:
            role_obj = db.session.get(Role, self.role_id)
            if role_obj:
                if role_obj.name == 'Admin':
                    return list(set(p for perms in ROLE_PERMISSIONS.values() for p in perms))
                return [
                    rp.permission.code
                    for rp in RolePermission.query.filter_by(role_id=self.role_id)
                    .join(Permission).all()
                ]
        return ROLE_PERMISSIONS.get(self.role, [])

    @property
    def role_display(self):
        if self.role_id:
            role_obj = db.session.get(Role, self.role_id)
            if role_obj:
                return role_obj.name
        return self.role


class Role(db.Model):
    __tablename__ = 'role'
    id          = db.Column(db.Integer, primary_key=True)
    name        = db.Column(db.String(80), unique=True, nullable=False)
    description = db.Column(db.String(255), nullable=True)
    is_active   = db.Column(db.Boolean, nullable=False, default=True)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)

    role_permissions = db.relationship('RolePermission', backref='role_obj',
                                       lazy='select', cascade='all, delete-orphan')
    users = db.relationship('User', foreign_keys='User.role_id',
                            backref='role_obj', lazy='dynamic')

    def get_permission_codes(self):
        return {rp.permission.code for rp in self.role_permissions if rp.permission}

    def user_count(self):
        return self.users.count()


class Permission(db.Model):
    __tablename__ = 'permission'
    id          = db.Column(db.Integer, primary_key=True)
    code        = db.Column(db.String(100), unique=True, nullable=False)
    module      = db.Column(db.String(80), nullable=True)
    description = db.Column(db.String(255), nullable=True)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)

    role_permissions = db.relationship('RolePermission', backref='permission', lazy='select')


class RolePermission(db.Model):
    __tablename__ = 'role_permission'
    id            = db.Column(db.Integer, primary_key=True)
    role_id       = db.Column(db.Integer, db.ForeignKey('role.id'), nullable=False, index=True)
    permission_id = db.Column(db.Integer, db.ForeignKey('permission.id'), nullable=False, index=True)

    __table_args__ = (db.UniqueConstraint('role_id', 'permission_id', name='uq_role_permission'),)


# ===========================================================================
# Producto / Tienda / Distribución core
# ===========================================================================

class Product(db.Model):
    id                       = db.Column(db.Integer, primary_key=True)
    sku                      = db.Column(db.String(64), unique=True, nullable=False)
    name                     = db.Column(db.String(255), nullable=False)
    category                 = db.Column(db.String(100), nullable=True, index=True)
    eligible_for_distribution = db.Column(db.Boolean, default=True, nullable=False)
    risk_score               = db.Column(db.Integer, nullable=True)
    risk_reason              = db.Column(db.Text, nullable=True)
    lifecycle_status         = db.Column(db.String(20), nullable=True, index=True)
    is_on_hold               = db.Column(db.Boolean, default=False, nullable=False, index=True)
    hold_reason              = db.Column(db.Text, nullable=True)
    hold_source              = db.Column(db.String(50), nullable=True)
    hold_created_at          = db.Column(db.DateTime, nullable=True)


class Store(db.Model):
    id   = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(255), unique=True, nullable=False)


class DistributionRecord(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    product_id = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    store_id   = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    quantity   = db.Column(db.Integer, nullable=False)
    event_date = db.Column(db.Date, nullable=False)
    run_id     = db.Column(db.String(36), nullable=True, index=True)

    product = db.relationship('Product')
    store   = db.relationship('Store')


class SalesWeeklyAgg(db.Model):
    """Capa macro: ventas semanales agregadas. Fuente principal del motor."""
    __tablename__ = 'sales_weekly_agg'
    id         = db.Column(db.Integer, primary_key=True)
    product_id = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False, index=True)
    store_id   = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False, index=True)
    week_start = db.Column(db.Date, nullable=False, index=True)
    units      = db.Column(db.Integer, nullable=False, default=0)
    category   = db.Column(db.String(100), nullable=True, index=True)

    __table_args__ = (
        db.Index('ix_sales_weekly_agg_prod_store_week', 'product_id', 'store_id', 'week_start', unique=True),
        db.Index('ix_sales_weekly_agg_store_week', 'store_id', 'week_start'),
        db.Index('ix_sales_weekly_agg_cat_store_week', 'category', 'store_id', 'week_start'),
    )

    product = db.relationship('Product')
    store   = db.relationship('Store')


class StockCD(db.Model):
    __tablename__  = 'stock_cd'
    id             = db.Column(db.Integer, primary_key=True)
    as_of_date     = db.Column(db.Date, nullable=False)
    product_id     = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    quantity       = db.Column(db.Integer, nullable=False)
    quality_status = db.Column(db.String(20), nullable=False, default='OK')
    problem_reason = db.Column(db.Text, nullable=True)

    product = db.relationship('Product')


class StockSnapshot(db.Model):
    __tablename__ = 'stock_snapshot'
    id         = db.Column(db.Integer, primary_key=True)
    as_of_date = db.Column(db.Date, nullable=False)
    product_id = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    store_id   = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    quantity   = db.Column(db.Integer, nullable=False)

    product = db.relationship('Product')
    store   = db.relationship('Store')


# ===========================================================================
# Runs / Predictions / Forecast
# ===========================================================================

class Run(db.Model):
    __tablename__ = 'run'
    id                    = db.Column(db.Integer, primary_key=True)
    run_id                = db.Column(db.String(36), unique=True, nullable=False, index=True)
    created_at            = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    run_type              = db.Column(db.String(50), nullable=False, index=True)
    user_id               = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    folio                 = db.Column(db.String(100), nullable=True)
    responsable           = db.Column(db.String(100), nullable=True)
    categoria             = db.Column(db.String(100), nullable=True)
    store_filter          = db.Column(db.String(255), nullable=True)
    notes                 = db.Column(db.Text, nullable=True)
    status                = db.Column(db.String(20), default='DRAFT', nullable=False, index=True)
    mode                  = db.Column(db.String(50), nullable=True)
    rows_count            = db.Column(db.Integer, nullable=True)
    predictions_count     = db.Column(db.Integer, nullable=True)
    is_active             = db.Column(db.Boolean, default=False, nullable=False, index=True)
    urgency               = db.Column(db.String(10), nullable=True)
    submit_note           = db.Column(db.Text, nullable=True)
    submitted_by_user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    submitted_at          = db.Column(db.DateTime, nullable=True)
    approved_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    approved_at           = db.Column(db.DateTime, nullable=True)
    rejected_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    rejected_at           = db.Column(db.DateTime, nullable=True)
    reject_comment        = db.Column(db.Text, nullable=True)
    planner_plan_id       = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=True)
    exhaust_cd_stock      = db.Column(db.Boolean, nullable=False, default=False)

    user         = db.relationship('User', foreign_keys=[user_id], backref='runs')
    submitted_by = db.relationship('User', foreign_keys=[submitted_by_user_id])
    approved_by  = db.relationship('User', foreign_keys=[approved_by_user_id])
    rejected_by  = db.relationship('User', foreign_keys=[rejected_by_user_id])
    planner_plan = db.relationship('DistributionPlan', foreign_keys=[planner_plan_id])

    def label(self):
        parts = []
        if self.folio:
            parts.append(f"Folio {self.folio}")
        if self.responsable:
            parts.append(f"Resp {self.responsable}")
        date_str = self.created_at.strftime('%Y-%m-%d %H:%M') if self.created_at else ''
        if parts:
            return f"{' | '.join(parts)} — {date_str}"
        return date_str or f"Run {self.run_id[:8]}"


# Alias histórico — mantener para no romper referencias en app.py
PredictionRun = Run


class Prediction(db.Model):
    id                  = db.Column(db.Integer, primary_key=True)
    product_id          = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    store_id            = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    target_period_start = db.Column(db.Date, nullable=False)
    quantity            = db.Column(db.Integer, nullable=False)
    model_name          = db.Column(db.String(255), default='SMA_3w')
    run_id              = db.Column(db.String(36), nullable=False, index=True)
    created_at          = db.Column(db.DateTime, default=datetime.utcnow)
    debug_json          = db.Column(db.Text, nullable=True)

    product = db.relationship('Product')
    store   = db.relationship('Store')

    def get_debug(self):
        if self.debug_json:
            try:
                return json.loads(self.debug_json)
            except Exception:
                return {}
        return {}


class ForecastResult(db.Model):
    __tablename__     = 'forecast_result'
    id                = db.Column(db.Integer, primary_key=True)
    run_id            = db.Column(db.String(36), nullable=False, index=True)
    product_id        = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku               = db.Column(db.String(64), nullable=False)
    name              = db.Column(db.String(255), nullable=True)
    demand_per_week   = db.Column(db.Float, nullable=False)
    available_cd      = db.Column(db.Integer, nullable=False)
    required_units    = db.Column(db.Float, nullable=False)
    suggested         = db.Column(db.Integer, nullable=False)
    campaign_tag      = db.Column(db.String(100), nullable=True)
    buy_now           = db.Column(db.Boolean, default=False, nullable=True)
    risk_level        = db.Column(db.String(20), nullable=True)
    reason_code       = db.Column(db.String(100), nullable=True)
    model_used        = db.Column(db.String(50), nullable=True)
    lifecycle_status  = db.Column(db.String(20), nullable=True)
    stock_store_total = db.Column(db.Integer, nullable=True)

    product = db.relationship('Product')


class ForecastBatchRun(db.Model):
    """Metadata de un batch de forecast de compra."""
    __tablename__        = 'forecast_batch_run'
    id                   = db.Column(db.Integer, primary_key=True)
    batch_id             = db.Column(db.String(36), unique=True, nullable=False, index=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    params_json          = db.Column(db.Text, nullable=True)
    total_skus           = db.Column(db.Integer, default=0)
    buy_now_count        = db.Column(db.Integer, default=0)
    review_count         = db.Column(db.Integer, default=0)
    do_not_buy_count     = db.Column(db.Integer, default=0)

    user = db.relationship('User', backref='forecast_batch_runs')

    def get_params(self):
        if self.params_json:
            try:
                return json.loads(self.params_json)
            except Exception:
                return {}
        return {}


class ForecastBatchItem(db.Model):
    """Resultado individual de SKU en un batch de forecast."""
    __tablename__      = 'forecast_batch_item'
    id                 = db.Column(db.Integer, primary_key=True)
    batch_id           = db.Column(db.String(36), nullable=False, index=True)
    product_id         = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku                = db.Column(db.String(64), nullable=False)
    product_name       = db.Column(db.String(255), nullable=True)
    category           = db.Column(db.String(100), nullable=True)
    lifecycle_status   = db.Column(db.String(20), nullable=True)
    model_used         = db.Column(db.String(50), nullable=True)
    weekly_demand      = db.Column(db.Float, default=0)
    total_stock        = db.Column(db.Integer, default=0)
    suggested_purchase = db.Column(db.Integer, default=0)
    decision           = db.Column(db.String(20), nullable=True)
    risk_level         = db.Column(db.String(20), nullable=True)
    reason_summary     = db.Column(db.String(255), nullable=True)
    explain_json       = db.Column(db.Text, nullable=True)

    product = db.relationship('Product')

    def get_explain(self):
        if self.explain_json:
            try:
                return json.loads(self.explain_json)
            except Exception:
                return []
        return []


# ===========================================================================
# Audit
# ===========================================================================

class AuditLog(db.Model):
    """Audit trail de todas las acciones significativas del sistema."""
    __tablename__     = 'audit_log'
    id                = db.Column(db.Integer, primary_key=True)
    created_at        = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
    user_id           = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    username_snapshot = db.Column(db.String(80), nullable=True)
    role_snapshot     = db.Column(db.String(50), nullable=True)
    action            = db.Column(db.String(100), nullable=False, index=True)
    entity_type       = db.Column(db.String(100), nullable=True)
    entity_id         = db.Column(db.String(100), nullable=True)
    run_id            = db.Column(db.String(36), nullable=True, index=True)
    status            = db.Column(db.String(20), nullable=False, default='success')
    message           = db.Column(db.String(500), nullable=True)
    metadata_json     = db.Column(db.Text, nullable=True)
    ip_address        = db.Column(db.String(45), nullable=True)
    user_agent        = db.Column(db.String(500), nullable=True)

    user = db.relationship('User', backref='audit_logs')


# ===========================================================================
# Rebalanceo / Transferencias manuales
# ===========================================================================

class RebalanceRun(db.Model):
    """Metadata de una corrida de rebalanceo store-to-store."""
    __tablename__        = 'rebalance_run'
    id                   = db.Column(db.Integer, primary_key=True)
    run_id               = db.Column(db.String(36), unique=True, nullable=False, index=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    params_json          = db.Column(db.Text, nullable=True)
    is_simulation        = db.Column(db.Boolean, default=False, nullable=False)
    trace_json           = db.Column(db.Text, nullable=True)

    user = db.relationship('User', backref='rebalance_runs')

    def get_params(self):
        if self.params_json:
            try:
                return json.loads(self.params_json)
            except Exception:
                return {}
        return {}


class RebalanceSuggestion(db.Model):
    """Sugerencia individual de rebalanceo (transferencia entre tiendas)."""
    __tablename__ = 'rebalance_suggestion'
    id            = db.Column(db.Integer, primary_key=True)
    run_id        = db.Column(db.String(36), db.ForeignKey('rebalance_run.run_id'), nullable=False, index=True)
    product_id    = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    from_store_id = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    to_store_id   = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    qty           = db.Column(db.Integer, nullable=False)
    sales_rate_to = db.Column(db.Float, nullable=True)
    woc_from      = db.Column(db.Float, nullable=True)
    woc_to        = db.Column(db.Float, nullable=True)
    score         = db.Column(db.Float, nullable=True)
    reason        = db.Column(db.String(255), nullable=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    product    = db.relationship('Product')
    from_store = db.relationship('Store', foreign_keys=[from_store_id])
    to_store   = db.relationship('Store', foreign_keys=[to_store_id])
    run        = db.relationship('RebalanceRun', backref='suggestions')


class ManualTransferRun(db.Model):
    """Metadata de un plan de transferencia manual."""
    __tablename__      = 'manual_transfer_run'
    id                 = db.Column(db.Integer, primary_key=True)
    run_id             = db.Column(db.String(36), unique=True, nullable=False, index=True)
    created_at         = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    status             = db.Column(db.String(20), nullable=False, default='draft')

    user = db.relationship('User', backref='manual_transfer_runs')


class ManualTransferItem(db.Model):
    """Ítem individual de un plan de transferencia manual."""
    __tablename__ = 'manual_transfer_item'
    id            = db.Column(db.Integer, primary_key=True)
    run_id        = db.Column(db.String(36), db.ForeignKey('manual_transfer_run.run_id'), nullable=False, index=True)
    product_id    = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    from_store_id = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    to_store_id   = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    qty           = db.Column(db.Integer, nullable=False)
    status        = db.Column(db.String(30), nullable=False, default='pending')
    notes         = db.Column(db.String(255), nullable=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    product    = db.relationship('Product')
    from_store = db.relationship('Store', foreign_keys=[from_store_id])
    to_store   = db.relationship('Store', foreign_keys=[to_store_id])
    run        = db.relationship('ManualTransferRun', backref='items')


# ===========================================================================
# Background Jobs
# ===========================================================================

class Job(db.Model):
    """Seguimiento de jobs asíncronos de larga duración."""
    __tablename__ = 'job'
    id            = db.Column(db.String(36), primary_key=True)
    job_type      = db.Column(db.String(50), nullable=False, index=True)
    status        = db.Column(db.String(20), nullable=False, default='queued', index=True)
    progress      = db.Column(db.Integer, nullable=False, default=0)
    message       = db.Column(db.String(500), nullable=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at    = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    user_id       = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    payload_json  = db.Column(db.Text, nullable=True)
    result_json   = db.Column(db.Text, nullable=True)

    user = db.relationship('User', backref='jobs')

    def set_payload(self, data):
        self.payload_json = json.dumps(data)

    def get_payload(self):
        if self.payload_json:
            try:
                return json.loads(self.payload_json)
            except Exception:
                return {}
        return {}

    def set_result(self, data):
        self.result_json = json.dumps(data)

    def get_result(self):
        if self.result_json:
            try:
                return json.loads(self.result_json)
            except Exception:
                return {}
        return {}


# ===========================================================================
# Slow Stock / Inventario lento
# ===========================================================================

class SkuLifecycle(db.Model):
    """Lifecycle global de SKU: última compra, última venta global."""
    __tablename__                    = 'sku_lifecycle'
    id                               = db.Column(db.Integer, primary_key=True)
    product_id                       = db.Column(db.Integer, db.ForeignKey('product.id'), unique=True, nullable=False)
    last_purchase_date               = db.Column(db.Date, nullable=True)
    last_sale_date_global            = db.Column(db.Date, nullable=True)
    days_since_last_sale_global      = db.Column(db.Integer, nullable=True)
    days_since_last_purchase_global  = db.Column(db.Integer, nullable=True)
    updated_at                       = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    product = db.relationship('Product', backref='lifecycle')


class SkuStoreLifecycle(db.Model):
    """Lifecycle por SKU-tienda: última venta a nivel de tienda."""
    __tablename__       = 'sku_store_lifecycle'
    id                  = db.Column(db.Integer, primary_key=True)
    product_id          = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    store_id            = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    last_sale_date_store = db.Column(db.Date, nullable=True)
    updated_at          = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    product = db.relationship('Product')
    store   = db.relationship('Store')

    __table_args__ = (
        db.UniqueConstraint('product_id', 'store_id', name='uq_sku_store_lifecycle'),
    )


class SlowStockRun(db.Model):
    """Metadata de una corrida de análisis de stock lento."""
    __tablename__      = 'slow_stock_run'
    id                 = db.Column(db.Integer, primary_key=True)
    run_id             = db.Column(db.String(36), unique=True, nullable=False, index=True)
    created_at         = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    params_json        = db.Column(db.Text, nullable=True)
    dead_store_count   = db.Column(db.Integer, default=0)
    slow_store_count   = db.Column(db.Integer, default=0)
    transfer_count     = db.Column(db.Integer, default=0)
    dead_cd_count      = db.Column(db.Integer, default=0)

    user = db.relationship('User', backref='slow_stock_runs')

    def get_params(self):
        if self.params_json:
            try:
                return json.loads(self.params_json)
            except Exception:
                return {}
        return {}


class SlowStockSuggestion(db.Model):
    """Sugerencia individual de transferencia de stock lento."""
    __tablename__        = 'slow_stock_suggestion'
    id                   = db.Column(db.Integer, primary_key=True)
    run_id               = db.Column(db.String(36), db.ForeignKey('slow_stock_run.run_id'), nullable=False, index=True)
    product_id           = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    from_store_id        = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    to_store_id          = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    qty                  = db.Column(db.Integer, nullable=False)
    donor_status         = db.Column(db.String(20), nullable=True)
    receiver_sales_rate  = db.Column(db.Float, nullable=True)
    receiver_woc         = db.Column(db.Float, nullable=True)
    reason               = db.Column(db.String(255), nullable=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    product    = db.relationship('Product')
    from_store = db.relationship('Store', foreign_keys=[from_store_id])
    to_store   = db.relationship('Store', foreign_keys=[to_store_id])
    run        = db.relationship('SlowStockRun', backref='suggestions')


# ===========================================================================
# FastPlanner
# ===========================================================================

class DistributionPlan(db.Model):
    """Plan de distribución para ejecución en bodega."""
    __tablename__        = 'distribution_plan'
    id                   = db.Column(db.Integer, primary_key=True)
    folio                = db.Column(db.String(50), unique=True, nullable=False, index=True)
    source_run_id        = db.Column(db.String(36), nullable=True, index=True)
    source               = db.Column(db.String(10), nullable=False, default='AUTO')
    status               = db.Column(db.String(20), nullable=False, default='APPROVED', index=True)
    urgency              = db.Column(db.String(10), nullable=False, default='MEDIUM')
    notes_commercial     = db.Column(db.Text, nullable=True)
    notes_warehouse      = db.Column(db.Text, nullable=True)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    approved_by_user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    assigned_to_user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    approved_at          = db.Column(db.DateTime, nullable=True)
    started_at           = db.Column(db.DateTime, nullable=True)
    closed_at            = db.Column(db.DateTime, nullable=True)
    closed_by_user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    exceptions_file_name = db.Column(db.Text, nullable=True)
    exceptions_count     = db.Column(db.Integer, nullable=False, default=0)
    wms_wave_id          = db.Column(db.Integer, nullable=True)
    wms_status           = db.Column(db.String(30), nullable=True)
    store_transfer_run_id = db.Column(db.Integer, nullable=True)
    exhaust_cd_stock     = db.Column(db.Boolean, nullable=False, default=False)

    created_by  = db.relationship('User', foreign_keys=[created_by_user_id])
    closed_by   = db.relationship('User', foreign_keys=[closed_by_user_id])
    approved_by = db.relationship('User', foreign_keys=[approved_by_user_id])
    assigned_to = db.relationship('User', foreign_keys=[assigned_to_user_id])
    lines        = db.relationship('DistributionPlanLine', backref='plan',
                                   lazy='dynamic', cascade='all, delete-orphan')
    activity_logs = db.relationship('PlanActivityLog', backref='plan',
                                    lazy='dynamic', cascade='all, delete-orphan',
                                    order_by='desc(PlanActivityLog.timestamp)')

    def total_skus(self):
        return db.session.query(
            db.func.count(db.func.distinct(DistributionPlanLine.product_id))
        ).filter(DistributionPlanLine.plan_id == self.id).scalar() or 0

    def total_units(self):
        val = db.session.query(
            sa_func.sum(sa_func.coalesce(DistributionPlanLine.qty_final, DistributionPlanLine.qty_planned))
        ).filter(DistributionPlanLine.plan_id == self.id).scalar()
        return val or 0

    def total_stores(self):
        return db.session.query(
            db.func.count(db.func.distinct(DistributionPlanLine.store_id))
        ).filter(DistributionPlanLine.plan_id == self.id).scalar() or 0


class DistributionPlanLine(db.Model):
    """Línea de un plan de distribución."""
    __tablename__       = 'distribution_plan_line'
    id                  = db.Column(db.Integer, primary_key=True)
    plan_id             = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=False, index=True)
    product_id          = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    store_id            = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=True)
    qty_planned         = db.Column(db.Integer, nullable=False, default=0)
    qty_suggested       = db.Column(db.Integer, nullable=True)
    qty_final           = db.Column(db.Integer, nullable=True)
    is_manually_adjusted = db.Column(db.Boolean, nullable=False, default=False)
    adjustment_note     = db.Column(db.Text, nullable=True)
    line_notes          = db.Column(db.Text, nullable=True)

    product = db.relationship('Product')
    store   = db.relationship('Store')

    def effective_qty(self):
        """Retorna qty_final si está seteado, de lo contrario qty_planned."""
        return self.qty_final if self.qty_final is not None else self.qty_planned


class DistributionAdjustmentLog(db.Model):
    """Audit log de ediciones manuales de qty_final en líneas de plan."""
    __tablename__        = 'distribution_adjustment_log'
    id                   = db.Column(db.Integer, primary_key=True)
    plan_id              = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=False, index=True)
    line_id              = db.Column(db.Integer, db.ForeignKey('distribution_plan_line.id'), nullable=False)
    old_qty_final        = db.Column(db.Integer, nullable=True)
    new_qty_final        = db.Column(db.Integer, nullable=False)
    changed_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    changed_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    changed_by = db.relationship('User')


class PlanActivityLog(db.Model):
    """Log de acciones sobre un plan de distribución."""
    __tablename__ = 'plan_activity_log'
    id       = db.Column(db.Integer, primary_key=True)
    plan_id  = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=False, index=True)
    action   = db.Column(db.String(50), nullable=False)
    user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    comment  = db.Column(db.Text, nullable=True)

    user = db.relationship('User')


class PlannerWmsEventLog(db.Model):
    """Log de eventos de la orquestación Planner <-> WMS."""
    __tablename__        = 'planner_wms_event_log'
    id                   = db.Column(db.Integer, primary_key=True)
    plan_id              = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=False, index=True)
    wave_id              = db.Column(db.Integer, nullable=True)
    event_type           = db.Column(db.String(50), nullable=False)
    old_status           = db.Column(db.String(30), nullable=True)
    new_status           = db.Column(db.String(30), nullable=True)
    assigned_user_id     = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    note                 = db.Column(db.Text, nullable=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    plan         = db.relationship('DistributionPlan', foreign_keys=[plan_id])
    assigned_user = db.relationship('User', foreign_keys=[assigned_user_id])
    created_by   = db.relationship('User', foreign_keys=[created_by_user_id])


class StoreTransferRun(db.Model):
    """Batch de transferencia de stock a tiendas destino al cerrar un folio."""
    __tablename__      = 'store_transfer_run'
    id                 = db.Column(db.Integer, primary_key=True)
    plan_id            = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=False, index=True)
    created_at         = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    status             = db.Column(db.String(20), nullable=False, default='POSTED')
    total_lines        = db.Column(db.Integer, nullable=False, default=0)
    total_units        = db.Column(db.Integer, nullable=False, default=0)
    note               = db.Column(db.Text, nullable=True)

    plan       = db.relationship('DistributionPlan', foreign_keys=[plan_id])
    created_by = db.relationship('User', foreign_keys=[created_by_user_id])
    lines      = db.relationship('StoreTransferLine', backref='transfer_run',
                                 lazy='dynamic', cascade='all, delete-orphan')


class StoreTransferLine(db.Model):
    """Línea individual de un StoreTransferRun."""
    __tablename__    = 'store_transfer_line'
    id               = db.Column(db.Integer, primary_key=True)
    transfer_run_id  = db.Column(db.Integer, db.ForeignKey('store_transfer_run.id'), nullable=False, index=True)
    store_id         = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=False)
    product_id       = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku              = db.Column(db.String(64), nullable=False)
    product_name     = db.Column(db.String(255), nullable=True)
    qty_sent         = db.Column(db.Integer, nullable=False, default=0)
    note             = db.Column(db.Text, nullable=True)

    store   = db.relationship('Store')
    product = db.relationship('Product')


# ===========================================================================
# Inventory Ledger
# ===========================================================================

class InventoryBaseline(db.Model):
    __tablename__ = 'inventory_baseline'
    id            = db.Column(db.Integer, primary_key=True)
    scope         = db.Column(db.String(10), nullable=False)
    baseline_date = db.Column(db.Date, nullable=False)
    snapshot_id   = db.Column(db.Integer, nullable=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


class InventoryEvent(db.Model):
    __tablename__        = 'inventory_event'
    id                   = db.Column(db.Integer, primary_key=True)
    event_type           = db.Column(db.String(40), nullable=False, index=True)
    event_date           = db.Column(db.Date, nullable=False)
    product_id           = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    store_id             = db.Column(db.Integer, db.ForeignKey('store.id'), nullable=True)
    qty_delta            = db.Column(db.Integer, nullable=False)
    ref_type             = db.Column(db.String(50), nullable=True)
    ref_id               = db.Column(db.String(100), nullable=True)
    note                 = db.Column(db.Text, nullable=True)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    product = db.relationship('Product')
    store   = db.relationship('Store')

    __table_args__ = (
        db.Index('ix_inv_event_prod_store_date', 'product_id', 'store_id', 'event_date'),
        db.Index('ix_inv_event_ref', 'ref_type', 'ref_id'),
        db.Index('ix_inv_event_type_date', 'event_type', 'event_date'),
    )


class ProductHold(db.Model):
    __tablename__        = 'product_hold'
    id                   = db.Column(db.Integer, primary_key=True)
    product_id           = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False, index=True)
    is_active            = db.Column(db.Boolean, default=True, nullable=False)
    reason               = db.Column(db.Text, nullable=True)
    observation          = db.Column(db.Text, nullable=True)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    resolved_by_user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    resolved_at          = db.Column(db.DateTime, nullable=True)

    product     = db.relationship('Product')
    created_by  = db.relationship('User', foreign_keys=[created_by_user_id])
    resolved_by = db.relationship('User', foreign_keys=[resolved_by_user_id])


class AiRunInsight(db.Model):
    __tablename__          = 'ai_run_insight'
    id                     = db.Column(db.Integer, primary_key=True)
    run_id                 = db.Column(db.String(36), nullable=False, unique=True, index=True)
    created_at             = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    model_version          = db.Column(db.String(50), default='gpt-v1-cross')
    insights_md            = db.Column(db.Text, nullable=True)
    anomalies_json         = db.Column(db.Text, nullable=True)
    suggested_params_json  = db.Column(db.Text, nullable=True)
    tokens_used            = db.Column(db.Integer, nullable=True)
    status                 = db.Column(db.String(20), default='ok', nullable=False)
    error_msg              = db.Column(db.Text, nullable=True)


# ===========================================================================
# WMS — Inventario y movimientos
# ===========================================================================

class WmsWarehouse(db.Model):
    __tablename__ = 'wms_warehouse'
    id   = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(50), unique=True, nullable=False)
    name = db.Column(db.String(200), nullable=False)


class WmsLocation(db.Model):
    __tablename__  = 'wms_location'
    id             = db.Column(db.Integer, primary_key=True)
    warehouse_id   = db.Column(db.Integer, db.ForeignKey('wms_warehouse.id'), nullable=False)
    location_code  = db.Column(db.String(100), nullable=False, index=True)
    location_type  = db.Column(db.String(50), nullable=True)
    max_pallets    = db.Column(db.Integer, nullable=True)
    is_active      = db.Column(db.Boolean, default=True, nullable=False)
    location       = db.Column(db.String(100), nullable=True)
    box_number     = db.Column(db.String(50), nullable=True)
    rack           = db.Column(db.String(50), nullable=True)
    level          = db.Column(db.String(50), nullable=True)
    pallet_position = db.Column(db.String(50), nullable=True)
    min_units      = db.Column(db.Integer, nullable=True)
    target_units   = db.Column(db.Integer, nullable=True)

    warehouse = db.relationship('WmsWarehouse', backref='locations')

    __table_args__ = (
        db.UniqueConstraint('warehouse_id', 'location_code', name='uq_wms_location_wh_code'),
    )


class WmsInventory(db.Model):
    __tablename__   = 'wms_inventory'
    id              = db.Column(db.Integer, primary_key=True)
    warehouse_id    = db.Column(db.Integer, db.ForeignKey('wms_warehouse.id'), nullable=False)
    location_id     = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    product_id      = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False, index=True)
    stock_bucket    = db.Column(db.String(10), nullable=False, default='MAIN', index=True)
    on_hand_units   = db.Column(db.Integer, nullable=False, default=0)
    allocated_units = db.Column(db.Integer, nullable=False, default=0)
    on_hand_pallets = db.Column(db.Float, nullable=True)
    updated_at      = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    warehouse = db.relationship('WmsWarehouse')
    location  = db.relationship('WmsLocation', backref='inventory_items')
    product   = db.relationship('Product')

    __table_args__ = (
        db.UniqueConstraint('location_id', 'product_id', 'stock_bucket', name='uq_wms_inv_loc_prod_bucket'),
        db.Index('ix_wms_inventory_location', 'location_id'),
    )


class WmsMovement(db.Model):
    __tablename__        = 'wms_movement'
    id                   = db.Column(db.Integer, primary_key=True)
    movement_type        = db.Column(db.String(50), nullable=False)
    product_id           = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    from_location_id     = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=True)
    to_location_id       = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=True)
    units                = db.Column(db.Integer, nullable=False)
    pallets              = db.Column(db.Float, nullable=True)
    note                 = db.Column(db.Text, nullable=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)

    product       = db.relationship('Product')
    from_location = db.relationship('WmsLocation', foreign_keys=[from_location_id])
    to_location   = db.relationship('WmsLocation', foreign_keys=[to_location_id])
    created_by    = db.relationship('User')


class WmsMoveRun(db.Model):
    __tablename__      = 'wms_move_run'
    id                 = db.Column(db.Integer, primary_key=True)
    created_at         = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    note               = db.Column(db.Text, nullable=True)
    status             = db.Column(db.String(20), nullable=False, default='POSTED')
    total_lines        = db.Column(db.Integer, nullable=False, default=0)
    total_units        = db.Column(db.Integer, nullable=False, default=0)

    created_by = db.relationship('User')
    lines      = db.relationship('WmsMoveLine', backref='move_run', lazy='dynamic')


class WmsMoveLine(db.Model):
    __tablename__    = 'wms_move_line'
    id               = db.Column(db.Integer, primary_key=True)
    move_run_id      = db.Column(db.Integer, db.ForeignKey('wms_move_run.id'), nullable=False)
    from_location_id = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    to_location_id   = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    product_id       = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    units            = db.Column(db.Integer, nullable=False)
    pallets          = db.Column(db.Float, nullable=True, default=0)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    reason           = db.Column(db.Text, nullable=True)

    from_location = db.relationship('WmsLocation', foreign_keys=[from_location_id])
    to_location   = db.relationship('WmsLocation', foreign_keys=[to_location_id])
    product       = db.relationship('Product')


class WmsInventoryEvent(db.Model):
    __tablename__ = 'wms_inventory_event'
    id            = db.Column(db.Integer, primary_key=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    event_type    = db.Column(db.String(30), nullable=False)
    ref_type      = db.Column(db.String(50), nullable=True)
    ref_id        = db.Column(db.String(100), nullable=True)
    warehouse_id  = db.Column(db.Integer, db.ForeignKey('wms_warehouse.id'), nullable=False)
    location_id   = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    product_id    = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    delta_units   = db.Column(db.Integer, nullable=False)
    delta_pallets = db.Column(db.Float, nullable=True, default=0)
    note          = db.Column(db.Text, nullable=True)

    warehouse = db.relationship('WmsWarehouse')
    location  = db.relationship('WmsLocation')
    product   = db.relationship('Product')


# ===========================================================================
# WMS — Pick Waves
# ===========================================================================

class WmsPickWave(db.Model):
    __tablename__          = 'wms_pick_wave'
    id                     = db.Column(db.Integer, primary_key=True)
    warehouse_code         = db.Column(db.String(20), nullable=False, default='MAIN')
    plan_id                = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=True, index=True)
    wave_source            = db.Column(db.String(20), nullable=False, default='PLANNER')
    source_warehouse_code  = db.Column(db.String(20), nullable=False, default='MAIN')
    source_stock_bucket    = db.Column(db.String(10), nullable=False, default='MAIN')
    external_reference     = db.Column(db.String(200), nullable=True)
    customer_name          = db.Column(db.String(200), nullable=True)
    channel                = db.Column(db.String(50), nullable=True)
    status                 = db.Column(db.String(20), nullable=False, default='RELEASED')
    priority               = db.Column(db.String(10), nullable=False, default='MEDIUM')
    urgency_level          = db.Column(db.String(10), nullable=False, default='MEDIUM')
    priority_rank          = db.Column(db.Integer, nullable=False, default=2)
    created_by_user_id     = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    assigned_to            = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    assigned_at            = db.Column(db.DateTime, nullable=True)
    pick_started_at        = db.Column(db.DateTime, nullable=True)
    pick_finished_at       = db.Column(db.DateTime, nullable=True)
    closed_at              = db.Column(db.DateTime, nullable=True)
    created_at             = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    total_lines            = db.Column(db.Integer, nullable=False, default=0)
    total_units            = db.Column(db.Integer, nullable=False, default=0)
    picked_lines           = db.Column(db.Integer, nullable=False, default=0)
    picked_units           = db.Column(db.Integer, nullable=False, default=0)
    short_lines            = db.Column(db.Integer, nullable=False, default=0)
    short_units            = db.Column(db.Integer, nullable=False, default=0)

    plan              = db.relationship('DistributionPlan', backref=db.backref('pick_waves', lazy='dynamic'))
    created_by        = db.relationship('User', foreign_keys=[created_by_user_id])
    assigned_operator = db.relationship('User', foreign_keys=[assigned_to])
    tasks             = db.relationship('WmsPickTask', backref='wave',
                                        lazy='dynamic', cascade='all, delete-orphan')
    reservations      = db.relationship('WmsPickReservation', backref='wave',
                                        lazy='dynamic', cascade='all, delete-orphan')


class WmsPickTask(db.Model):
    __tablename__  = 'wms_pick_task'
    id             = db.Column(db.Integer, primary_key=True)
    wave_id        = db.Column(db.Integer, db.ForeignKey('wms_pick_wave.id'), nullable=False, index=True)
    product_id     = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku            = db.Column(db.String(64), nullable=False)
    product_name   = db.Column(db.String(200), nullable=True)
    category       = db.Column(db.String(100), nullable=True)
    qty_requested  = db.Column(db.Integer, nullable=False, default=0)
    qty_picked     = db.Column(db.Integer, nullable=False, default=0)
    short_qty      = db.Column(db.Integer, nullable=False, default=0)
    status         = db.Column(db.String(20), nullable=False, default='PENDING')
    location_hint  = db.Column(db.String(100), nullable=True)
    note           = db.Column(db.Text, nullable=True)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at     = db.Column(db.DateTime, nullable=True)

    product = db.relationship('Product')


class WmsOperatorKpiDaily(db.Model):
    __tablename__    = 'wms_operator_kpi_daily'
    id               = db.Column(db.Integer, primary_key=True)
    user_id          = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False, index=True)
    work_date        = db.Column(db.Date, nullable=False)
    waves_completed  = db.Column(db.Integer, nullable=False, default=0)
    total_pick_seconds = db.Column(db.Integer, nullable=False, default=0)
    total_units      = db.Column(db.Integer, nullable=False, default=0)
    total_lines      = db.Column(db.Integer, nullable=False, default=0)
    short_units      = db.Column(db.Integer, nullable=False, default=0)
    short_lines      = db.Column(db.Integer, nullable=False, default=0)
    units_per_hour   = db.Column(db.Float, nullable=False, default=0.0)
    lines_per_hour   = db.Column(db.Float, nullable=False, default=0.0)
    accuracy_rate    = db.Column(db.Float, nullable=False, default=1.0)

    user = db.relationship('User')

    __table_args__ = (
        db.UniqueConstraint('user_id', 'work_date', name='uq_operator_kpi_daily'),
    )


class WmsPickReservation(db.Model):
    __tablename__                    = 'wms_pick_reservation'
    id                               = db.Column(db.Integer, primary_key=True)
    wave_id                          = db.Column(db.Integer, db.ForeignKey('wms_pick_wave.id'), nullable=False, index=True)
    task_id                          = db.Column(db.Integer, db.ForeignKey('wms_pick_task.id'), nullable=True, index=True)
    product_id                       = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    location_id                      = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    location_code                    = db.Column(db.String(100), nullable=True)
    stock_bucket                     = db.Column(db.String(10), nullable=False, default='MAIN')
    qty_reserved                     = db.Column(db.Integer, nullable=False, default=0)
    qty_picked                       = db.Column(db.Integer, nullable=False, default=0)
    status                           = db.Column(db.String(20), nullable=False, default='OPEN')
    sequence_order                   = db.Column(db.Integer, nullable=False, default=0)
    is_reallocation                  = db.Column(db.Boolean, nullable=False, default=False)
    reallocated_from_reservation_id  = db.Column(db.Integer, db.ForeignKey('wms_pick_reservation.id'), nullable=True)
    created_at                       = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at                       = db.Column(db.DateTime, nullable=True)

    product  = db.relationship('Product')
    location = db.relationship('WmsLocation')


class WmsPickScanLog(db.Model):
    __tablename__         = 'wms_pick_scan_log'
    id                    = db.Column(db.Integer, primary_key=True)
    wave_id               = db.Column(db.Integer, db.ForeignKey('wms_pick_wave.id'), nullable=False, index=True)
    task_id               = db.Column(db.Integer, db.ForeignKey('wms_pick_task.id'), nullable=True)
    reservation_id        = db.Column(db.Integer, db.ForeignKey('wms_pick_reservation.id'), nullable=True)
    scan_type             = db.Column(db.String(20), nullable=False)
    scanned_value         = db.Column(db.String(200), nullable=False)
    expected_value        = db.Column(db.String(200), nullable=True)
    is_match              = db.Column(db.Boolean, nullable=False, default=False)
    scanned_by_user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at            = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)


class WmsPickIssue(db.Model):
    __tablename__         = 'wms_pick_issue'
    id                    = db.Column(db.Integer, primary_key=True)
    wave_id               = db.Column(db.Integer, db.ForeignKey('wms_pick_wave.id'), nullable=False, index=True)
    task_id               = db.Column(db.Integer, db.ForeignKey('wms_pick_task.id'), nullable=False, index=True)
    reservation_id        = db.Column(db.Integer, db.ForeignKey('wms_pick_reservation.id'), nullable=True)
    product_id            = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku                   = db.Column(db.String(64), nullable=False)
    location_id           = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=True)
    location_code         = db.Column(db.String(100), nullable=True)
    missing_qty           = db.Column(db.Integer, nullable=False, default=0)
    reason_code           = db.Column(db.String(30), nullable=False)
    operator_note         = db.Column(db.Text, nullable=True)
    reported_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at            = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    product     = db.relationship('Product')
    location    = db.relationship('WmsLocation')
    reported_by = db.relationship('User')


# ===========================================================================
# WMS — Conteo cíclico
# ===========================================================================

class WmsCycleCountRun(db.Model):
    __tablename__    = 'wms_cycle_count_run'
    id               = db.Column(db.Integer, primary_key=True)
    code             = db.Column(db.String(40), unique=True, nullable=False, index=True)
    note             = db.Column(db.Text, nullable=True)
    warehouse_code   = db.Column(db.String(20), nullable=False, default='MAIN')
    stock_bucket     = db.Column(db.String(10), nullable=True)
    status           = db.Column(db.String(20), nullable=False, default='DRAFT')
    assigned_to      = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    assigned_at      = db.Column(db.DateTime, nullable=True)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    completed_at     = db.Column(db.DateTime, nullable=True)
    closed_at        = db.Column(db.DateTime, nullable=True)
    closed_by_user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    total_tasks      = db.Column(db.Integer, nullable=False, default=0)
    counted_tasks    = db.Column(db.Integer, nullable=False, default=0)
    variance_tasks   = db.Column(db.Integer, nullable=False, default=0)

    created_by        = db.relationship('User', foreign_keys=[created_by_user_id])
    assigned_operator = db.relationship('User', foreign_keys=[assigned_to])
    closed_by         = db.relationship('User', foreign_keys=[closed_by_user_id])
    tasks             = db.relationship('WmsCycleCountTask', backref='run',
                                        lazy='dynamic', cascade='all, delete-orphan')


class WmsCycleCountTask(db.Model):
    __tablename__         = 'wms_cycle_count_task'
    id                    = db.Column(db.Integer, primary_key=True)
    run_id                = db.Column(db.Integer, db.ForeignKey('wms_cycle_count_run.id'), nullable=False, index=True)
    location_id           = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False, index=True)
    location              = db.Column(db.String(100), nullable=True)
    box_number            = db.Column(db.String(50), nullable=True)
    location_code         = db.Column(db.String(100), nullable=True)
    product_id            = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=True, index=True)
    sku                   = db.Column(db.String(64), nullable=True)
    product_name          = db.Column(db.String(200), nullable=True)
    stock_bucket          = db.Column(db.String(10), nullable=True)
    expected_qty          = db.Column(db.Integer, nullable=False, default=0)
    counted_qty           = db.Column(db.Integer, nullable=True)
    variance_qty          = db.Column(db.Integer, nullable=True)
    variance_type         = db.Column(db.String(20), nullable=True)
    counted_by_user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    counted_at            = db.Column(db.DateTime, nullable=True)
    reviewed_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    reviewed_at           = db.Column(db.DateTime, nullable=True)
    rejection_reason      = db.Column(db.Text, nullable=True)
    status                = db.Column(db.String(20), nullable=False, default='OPEN')
    note                  = db.Column(db.Text, nullable=True)

    location_ref = db.relationship('WmsLocation')
    product      = db.relationship('Product')
    counted_by   = db.relationship('User', foreign_keys=[counted_by_user_id])
    reviewed_by  = db.relationship('User', foreign_keys=[reviewed_by_user_id])


class WmsInventoryAdjustmentLog(db.Model):
    __tablename__        = 'wms_inventory_adjustment_log'
    id                   = db.Column(db.Integer, primary_key=True)
    task_id              = db.Column(db.Integer, db.ForeignKey('wms_cycle_count_task.id'), nullable=True, index=True)
    product_id           = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku                  = db.Column(db.String(64), nullable=False)
    location_id          = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    location_code        = db.Column(db.String(100), nullable=True)
    stock_bucket         = db.Column(db.String(10), nullable=False, default='MAIN')
    old_qty              = db.Column(db.Integer, nullable=False, default=0)
    new_qty              = db.Column(db.Integer, nullable=False, default=0)
    variance_qty         = db.Column(db.Integer, nullable=False, default=0)
    approved_by_user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    note                 = db.Column(db.Text, nullable=True)

    product     = db.relationship('Product')
    location    = db.relationship('WmsLocation')
    approved_by = db.relationship('User')


# ===========================================================================
# WMS — Reabastecimiento interno
# ===========================================================================

class WmsReplenishmentRun(db.Model):
    __tablename__        = 'wms_replenishment_run'
    id                   = db.Column(db.Integer, primary_key=True)
    code                 = db.Column(db.String(40), nullable=False, index=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    assigned_to_user_id  = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    status               = db.Column(db.String(20), nullable=False, default='DRAFT')
    stock_bucket         = db.Column(db.String(10), nullable=False, default='MAIN')
    note                 = db.Column(db.Text, nullable=True)
    closed_at            = db.Column(db.DateTime, nullable=True)

    created_by  = db.relationship('User', foreign_keys=[created_by_user_id])
    assigned_to = db.relationship('User', foreign_keys=[assigned_to_user_id])
    tasks       = db.relationship('WmsReplenishmentTask', backref='run',
                                  lazy='dynamic', cascade='all, delete-orphan')


class WmsReplenishmentTask(db.Model):
    __tablename__           = 'wms_replenishment_task'
    id                      = db.Column(db.Integer, primary_key=True)
    run_id                  = db.Column(db.Integer, db.ForeignKey('wms_replenishment_run.id'), nullable=False, index=True)
    product_id              = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=False)
    sku                     = db.Column(db.String(64), nullable=False, index=True)
    product_name            = db.Column(db.String(255), nullable=True)
    stock_bucket            = db.Column(db.String(10), nullable=False, default='MAIN')
    source_location_id      = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    source_location         = db.Column(db.String(100), nullable=True)
    source_box_number       = db.Column(db.String(50), nullable=True)
    source_location_code    = db.Column(db.String(100), nullable=True)
    dest_location_id        = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=False)
    dest_location           = db.Column(db.String(100), nullable=True)
    dest_box_number         = db.Column(db.String(50), nullable=True)
    dest_location_code      = db.Column(db.String(100), nullable=True)
    qty_suggested           = db.Column(db.Integer, nullable=False, default=0)
    qty_confirmed           = db.Column(db.Integer, nullable=True)
    status                  = db.Column(db.String(20), nullable=False, default='OPEN')
    is_urgent               = db.Column(db.Boolean, nullable=False, default=False)
    created_at              = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    completed_at            = db.Column(db.DateTime, nullable=True)
    completed_by_user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    note                    = db.Column(db.Text, nullable=True)

    product     = db.relationship('Product')
    source_loc  = db.relationship('WmsLocation', foreign_keys=[source_location_id])
    dest_loc    = db.relationship('WmsLocation', foreign_keys=[dest_location_id])
    completed_by = db.relationship('User', foreign_keys=[completed_by_user_id])


# ===========================================================================
# WMS — Recepción
# ===========================================================================

class WmsReceivingRun(db.Model):
    __tablename__          = 'wms_receiving_run'
    id                     = db.Column(db.Integer, primary_key=True)
    code                   = db.Column(db.String(40), nullable=False, index=True)
    created_at             = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id     = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    status                 = db.Column(db.String(20), nullable=False, default='DRAFT')
    source_type            = db.Column(db.String(20), nullable=False, default='PURCHASE')
    external_reference     = db.Column(db.String(200), nullable=True)
    note                   = db.Column(db.Text, nullable=True)
    completed_at           = db.Column(db.DateTime, nullable=True)
    completed_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)

    created_by   = db.relationship('User', foreign_keys=[created_by_user_id])
    completed_by = db.relationship('User', foreign_keys=[completed_by_user_id])
    lines        = db.relationship('WmsReceivingLine', backref='run',
                                   lazy='dynamic', cascade='all, delete-orphan')


class WmsReceivingLine(db.Model):
    __tablename__         = 'wms_receiving_line'
    id                    = db.Column(db.Integer, primary_key=True)
    run_id                = db.Column(db.Integer, db.ForeignKey('wms_receiving_run.id'), nullable=False, index=True)
    product_id            = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=True)
    sku                   = db.Column(db.String(64), nullable=False, index=True)
    product_name          = db.Column(db.String(255), nullable=True)
    category              = db.Column(db.String(100), nullable=True)
    qty_expected          = db.Column(db.Integer, nullable=True)
    qty_received          = db.Column(db.Integer, nullable=False, default=0)
    warehouse_code        = db.Column(db.String(20), nullable=False, default='MAIN')
    location_id           = db.Column(db.Integer, db.ForeignKey('wms_location.id'), nullable=True)
    location              = db.Column(db.String(100), nullable=True)
    box_number            = db.Column(db.String(50), nullable=True)
    location_code         = db.Column(db.String(100), nullable=True)
    stock_bucket          = db.Column(db.String(10), nullable=False, default='MAIN')
    status                = db.Column(db.String(20), nullable=False, default='OPEN')
    received_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    received_at           = db.Column(db.DateTime, nullable=True)
    note                  = db.Column(db.Text, nullable=True)

    product     = db.relationship('Product')
    loc         = db.relationship('WmsLocation')
    received_by = db.relationship('User')


# ===========================================================================
# WMS — Packing / Despacho
# ===========================================================================

class WmsPackingRun(db.Model):
    __tablename__        = 'wms_packing_run'
    id                   = db.Column(db.Integer, primary_key=True)
    code                 = db.Column(db.String(40), nullable=False, index=True)
    wave_id              = db.Column(db.Integer, db.ForeignKey('wms_pick_wave.id'), nullable=True, index=True)
    plan_id              = db.Column(db.Integer, db.ForeignKey('distribution_plan.id'), nullable=True, index=True)
    created_at           = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    created_by_user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=True)
    packing_type         = db.Column(db.String(20), nullable=False, default='MANUAL')
    external_reference   = db.Column(db.String(200), nullable=True)
    status               = db.Column(db.String(30), nullable=False, default='DRAFT')
    note                 = db.Column(db.Text, nullable=True)
    ready_at             = db.Column(db.DateTime, nullable=True)
    dispatched_at        = db.Column(db.DateTime, nullable=True)
    closed_at            = db.Column(db.DateTime, nullable=True)

    created_by = db.relationship('User')
    wave       = db.relationship('WmsPickWave')
    plan       = db.relationship('DistributionPlan')
    lines      = db.relationship('WmsPackingLine', backref='run',
                                 lazy='dynamic', cascade='all, delete-orphan')
    packages   = db.relationship('WmsPackage', backref='run',
                                 lazy='dynamic', cascade='all, delete-orphan')


class WmsPackingLine(db.Model):
    __tablename__    = 'wms_packing_line'
    id               = db.Column(db.Integer, primary_key=True)
    packing_run_id   = db.Column(db.Integer, db.ForeignKey('wms_packing_run.id'), nullable=False, index=True)
    product_id       = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=True)
    sku              = db.Column(db.String(64), nullable=False, index=True)
    product_name     = db.Column(db.String(255), nullable=True)
    stock_bucket     = db.Column(db.String(10), nullable=False, default='MAIN')
    qty_picked       = db.Column(db.Integer, nullable=False, default=0)
    qty_packed       = db.Column(db.Integer, nullable=False, default=0)
    qty_pending      = db.Column(db.Integer, nullable=False, default=0)
    status           = db.Column(db.String(20), nullable=False, default='OPEN')
    note             = db.Column(db.Text, nullable=True)

    product = db.relationship('Product')


class WmsPackage(db.Model):
    __tablename__  = 'wms_package'
    id             = db.Column(db.Integer, primary_key=True)
    packing_run_id = db.Column(db.Integer, db.ForeignKey('wms_packing_run.id'), nullable=False, index=True)
    package_code   = db.Column(db.String(40), nullable=False)
    package_number = db.Column(db.Integer, nullable=False, default=1)
    status         = db.Column(db.String(20), nullable=False, default='OPEN')
    weight         = db.Column(db.Float, nullable=True)
    volume         = db.Column(db.Float, nullable=True)
    note           = db.Column(db.Text, nullable=True)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    closed_at      = db.Column(db.DateTime, nullable=True)

    package_lines = db.relationship('WmsPackageLine', backref='package',
                                    lazy='dynamic', cascade='all, delete-orphan')


class WmsPackageLine(db.Model):
    __tablename__    = 'wms_package_line'
    id               = db.Column(db.Integer, primary_key=True)
    package_id       = db.Column(db.Integer, db.ForeignKey('wms_package.id'), nullable=False, index=True)
    packing_line_id  = db.Column(db.Integer, db.ForeignKey('wms_packing_line.id'), nullable=False, index=True)
    product_id       = db.Column(db.Integer, db.ForeignKey('product.id'), nullable=True)
    sku              = db.Column(db.String(64), nullable=False)
    qty_packed       = db.Column(db.Integer, nullable=False, default=0)
    note             = db.Column(db.Text, nullable=True)
    created_at       = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    packing_line = db.relationship('WmsPackingLine')
    product      = db.relationship('Product')
