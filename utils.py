"""
Utilidades compartidas de FastDSO.

Agrupa helpers que son usados por múltiples módulos:
- SKU normalization (pura, sin DB)
- Paginación (pura)
- Helpers de stock operacional (ledger)
- Helpers de fecha/análisis
- Infraestructura de background jobs
- Audit trail
- Decoradores de acceso (Flask)
- Helpers WMS mobile

Regla de imports:
- db  → desde extensions (nunca desde app)
- app → nunca a nivel de módulo; usar current_app en funciones/closures
"""
import json
import logging
import math
import os
import re as _re_module
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from functools import wraps
from uuid import uuid4

from flask import abort, flash, redirect, request, session, url_for
from flask_login import current_user as _current_user
from sqlalchemy import func
from sqlalchemy.orm import scoped_session, sessionmaker

from extensions import db
from models import (
    AuditLog,
    InventoryBaseline, InventoryEvent,
    Job,
    Product, SkuLifecycle,
    SalesWeeklyAgg,
    StockCD, StockSnapshot,
    WmsInventory,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Background job executor (instancia única)
# ---------------------------------------------------------------------------
job_executor = ThreadPoolExecutor(max_workers=4)

# En Vercel (funciones serverless efímeras, sin garantía de que un hilo
# lanzado sobreviva después de responder) los jobs corren síncronos dentro
# del propio request. VERCEL=1 lo setea la plataforma automáticamente.
IS_SERVERLESS = os.environ.get('VERCEL') == '1'


# ===========================================================================
# 1. SKU Normalization
# ===========================================================================

def normalize_sku(value):
    """Normaliza un SKU a string canónico. Preserva ceros a la izquierda."""
    if value is None:
        return ""
    s = str(value).strip()
    if s in ('', 'nan', 'None', 'NaN', '<NA>', 'NA'):
        return ""
    # Notación científica (ej. "1.23E+10" desde Excel)
    if _re_module.search(r'[eE][+\-]?\d+', s):
        try:
            d = Decimal(s)
            s = format(d, 'f')
        except InvalidOperation:
            pass
    # Float-like de Excel (ej. "12345.0") — eliminar ".0" solo si parte fraccionaria es cero
    if '.' in s:
        integer_part, frac_part = s.rsplit('.', 1)
        if frac_part and all(c == '0' for c in frac_part):
            s = integer_part
    return s


# ===========================================================================
# 2. Paginación
# ===========================================================================

class Pagination:
    """Objeto de paginación compatible con las macros Jinja de paginación."""

    def __init__(self, page, per_page, total, items):
        self.page     = page
        self.per_page = per_page
        self.total    = total
        self.items    = items
        self.pages    = max(1, (total + per_page - 1) // per_page)

    @property
    def has_prev(self):
        return self.page > 1

    @property
    def has_next(self):
        return self.page < self.pages

    @property
    def prev_num(self):
        return self.page - 1 if self.has_prev else None

    @property
    def next_num(self):
        return self.page + 1 if self.has_next else None

    def iter_pages(self, left_edge=1, left_current=2, right_current=2, right_edge=1):
        last = 0
        for num in range(1, self.pages + 1):
            if (num <= left_edge
                    or (self.page - left_current <= num <= self.page + right_current)
                    or num > self.pages - right_edge):
                if last + 1 != num:
                    yield None
                yield num
                last = num


def paginate_list(items, page, per_page=10):
    """Pagina una lista Python. Devuelve un objeto Pagination listo para templates."""
    total  = len(items)
    pages  = max((total + per_page - 1) // per_page, 1)
    page   = max(1, min(page, pages))
    start  = (page - 1) * per_page
    sliced = items[start:start + per_page]
    return Pagination(page, per_page, total, sliced)


# ===========================================================================
# 3. Helpers de fecha y análisis
# ===========================================================================

def next_monday(ref: datetime | None = None) -> date:
    """Devuelve la fecha del próximo lunes respecto a ref (default: utcnow)."""
    ref = ref or datetime.utcnow()
    days_ahead = (7 - ref.weekday()) % 7
    days_ahead = 7 if days_ahead == 0 else days_ahead
    return (ref + timedelta(days=days_ahead)).date()


def get_analysis_end_date() -> date:
    """
    Fecha canónica de fin para el análisis de ventas.
    Usa max(SalesWeeklyAgg.week_start) + 6 días si hay datos macro,
    de lo contrario date.today(). Garantiza que las ventanas de análisis
    se alineen con los datos realmente cargados.
    """
    macro_max = db.session.query(db.func.max(SalesWeeklyAgg.week_start)).scalar()
    if macro_max:
        return macro_max + timedelta(days=6)
    return date.today()


def get_weekly_sales(product_id=None, store_id=None, weeks=4,
                     end_date=None, category=None):
    """
    Recupera ventas semanales desde SalesWeeklyAgg (capa macro).

    Returns:
        Lista de dicts {product_id, store_id, total_units, weeks_count, weekly_rate}.
    """
    if end_date is None:
        end_date = get_analysis_end_date()

    window_start = end_date - timedelta(weeks=weeks)
    window_start = window_start - timedelta(days=window_start.weekday())

    query = db.session.query(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id,
        db.func.sum(SalesWeeklyAgg.units).label('total_units'),
        db.func.count(db.func.distinct(SalesWeeklyAgg.week_start)).label('weeks_count'),
    ).filter(
        SalesWeeklyAgg.week_start >= window_start,
        SalesWeeklyAgg.week_start <= end_date,
    )

    if product_id is not None:
        query = query.filter(SalesWeeklyAgg.product_id == product_id)
    if store_id is not None:
        query = query.filter(SalesWeeklyAgg.store_id == store_id)
    if category:
        query = query.filter(SalesWeeklyAgg.category == category)

    query = query.group_by(SalesWeeklyAgg.product_id, SalesWeeklyAgg.store_id)

    results = []
    for row in query.all():
        weekly_rate = row.total_units / max(row.weeks_count, 1) if row.weeks_count else 0
        results.append({
            'product_id':  row.product_id,
            'store_id':    row.store_id,
            'total_units': row.total_units,
            'weeks_count': row.weeks_count,
            'weekly_rate': weekly_rate,
        })
    return results


# ===========================================================================
# 4. Stock operacional (ledger = baseline + eventos)
# ===========================================================================

def _get_baseline_date(scope, session=None):
    s  = session or db.session
    bl = (s.query(InventoryBaseline)
           .filter_by(scope=scope)
           .order_by(InventoryBaseline.id.desc())
           .first())
    return bl.baseline_date if bl else None


def get_cd_operational_stock(product_id, as_of_date=None, session=None):
    """Stock operacional CD para un producto. Ledger = snapshot + eventos."""
    s = session or db.session
    if as_of_date is None:
        as_of_date = date.today()

    bl_date = _get_baseline_date('cd', session=s)

    snap_qty = 0
    if bl_date:
        snap_qty = (s.query(func.sum(StockCD.quantity))
                     .filter(StockCD.product_id == product_id,
                             StockCD.as_of_date == bl_date,
                             StockCD.quality_status != 'PROBLEM')
                     .scalar()) or 0
    else:
        latest_date = (s.query(func.max(StockCD.as_of_date))
                        .filter_by(product_id=product_id).scalar())
        if latest_date:
            snap_qty = (s.query(func.sum(StockCD.quantity))
                         .filter(StockCD.product_id == product_id,
                                 StockCD.as_of_date == latest_date,
                                 StockCD.quality_status != 'PROBLEM')
                         .scalar()) or 0

    event_delta = (s.query(func.coalesce(func.sum(InventoryEvent.qty_delta), 0))
                    .filter(InventoryEvent.product_id == product_id,
                            InventoryEvent.store_id.is_(None),
                            InventoryEvent.event_date >= (bl_date or date.min),
                            InventoryEvent.event_date <= as_of_date)
                    .scalar()) or 0

    return max(snap_qty + event_delta, 0)


def get_store_operational_stock(store_id, product_id, as_of_date=None, session=None):
    """Stock operacional de tienda para un SKU. Ledger = snapshot + eventos."""
    s = session or db.session
    if as_of_date is None:
        as_of_date = date.today()

    bl_date = _get_baseline_date('store', session=s)

    snap_qty = 0
    if bl_date:
        snap_row = (s.query(StockSnapshot.quantity)
                     .filter(StockSnapshot.product_id == product_id,
                             StockSnapshot.store_id == store_id,
                             StockSnapshot.as_of_date == bl_date)
                     .first())
    else:
        snap_row = (s.query(StockSnapshot.quantity)
                     .filter(StockSnapshot.product_id == product_id,
                             StockSnapshot.store_id == store_id)
                     .order_by(StockSnapshot.as_of_date.desc())
                     .first())
    snap_qty = snap_row[0] if snap_row else 0

    event_delta = (s.query(func.coalesce(func.sum(InventoryEvent.qty_delta), 0))
                    .filter(InventoryEvent.product_id == product_id,
                            InventoryEvent.store_id == store_id,
                            InventoryEvent.event_date >= (bl_date or date.min),
                            InventoryEvent.event_date <= as_of_date)
                    .scalar()) or 0

    return max(snap_qty + event_delta, 0)


def get_cd_operational_stock_bulk(product_ids=None, as_of_date=None, session=None):
    """Stock operacional CD masivo → {product_id: qty}."""
    s = session or db.session
    if as_of_date is None:
        as_of_date = date.today()

    bl_date = _get_baseline_date('cd', session=s)
    result  = {}

    snap_q = (s.query(StockCD.product_id, func.sum(StockCD.quantity))
               .filter(StockCD.quality_status != 'PROBLEM'))
    if bl_date:
        snap_q = snap_q.filter(StockCD.as_of_date == bl_date)
    else:
        latest_cd_date = s.query(func.max(StockCD.as_of_date)).scalar()
        if latest_cd_date:
            snap_q = snap_q.filter(StockCD.as_of_date == latest_cd_date)
        else:
            return result

    if product_ids is not None:
        snap_q = snap_q.filter(StockCD.product_id.in_(product_ids))

    for pid, qty in snap_q.group_by(StockCD.product_id).all():
        result[pid] = qty or 0

    event_q = (s.query(InventoryEvent.product_id, func.sum(InventoryEvent.qty_delta))
                .filter(InventoryEvent.store_id.is_(None),
                        InventoryEvent.event_date >= (bl_date or date.min),
                        InventoryEvent.event_date <= as_of_date))
    if product_ids is not None:
        event_q = event_q.filter(InventoryEvent.product_id.in_(product_ids))

    for pid, delta in event_q.group_by(InventoryEvent.product_id).all():
        result[pid] = max(result.get(pid, 0) + (delta or 0), 0)

    if product_ids is not None:
        for pid in product_ids:
            result.setdefault(pid, 0)

    return result


def get_cd_stock_map(as_of_date=None, session=None):
    """
    Mapa de stock CD: {product_id: qty}. Fuente única de verdad para el motor.
    Usa ledger operacional; si no hay baseline, cae al último snapshot por producto.
    """
    result = get_cd_operational_stock_bulk(as_of_date=as_of_date, session=session)
    if result:
        return result

    s = session or db.session
    latest_per_product = (
        s.query(StockCD.product_id, func.max(StockCD.as_of_date).label('max_date'))
         .group_by(StockCD.product_id)
         .subquery()
    )
    rows = (
        s.query(StockCD.product_id, func.sum(StockCD.quantity))
         .join(latest_per_product, db.and_(
             StockCD.product_id == latest_per_product.c.product_id,
             db.or_(
                 StockCD.as_of_date == latest_per_product.c.max_date,
                 db.and_(StockCD.as_of_date.is_(None),
                         latest_per_product.c.max_date.is_(None)),
             ),
         ))
         .filter(StockCD.quality_status != 'PROBLEM')
         .group_by(StockCD.product_id)
         .all()
    )
    for pid, qty in rows:
        result[pid] = qty or 0
    return result


def get_cd_total_stock_units(session=None):
    """Total de unidades en CD. Prioriza WmsInventory si existe, cae a get_cd_stock_map."""
    s = session or db.session
    try:
        wms_count = s.query(func.count(WmsInventory.id)).scalar() or 0
        if wms_count > 0:
            total = s.query(func.coalesce(func.sum(WmsInventory.on_hand_units), 0)).scalar()
            return int(total)
    except Exception:
        pass
    cd_map = get_cd_stock_map(session=s)
    return sum(cd_map.values()) if cd_map else 0


def get_store_operational_stock_bulk(store_ids=None, product_ids=None,
                                     as_of_date=None, session=None):
    """Stock operacional de tiendas masivo → {(store_id, product_id): qty}."""
    s = session or db.session
    if as_of_date is None:
        as_of_date = date.today()

    bl_date = _get_baseline_date('store', session=s)
    result  = {}

    snap_q = s.query(StockSnapshot.product_id, StockSnapshot.store_id,
                     StockSnapshot.quantity)
    if bl_date:
        snap_q = snap_q.filter(StockSnapshot.as_of_date == bl_date)
    else:
        latest_store_date = s.query(func.max(StockSnapshot.as_of_date)).scalar()
        if latest_store_date:
            snap_q = snap_q.filter(StockSnapshot.as_of_date == latest_store_date)
        else:
            return result

    if product_ids is not None:
        snap_q = snap_q.filter(StockSnapshot.product_id.in_(product_ids))
    if store_ids is not None:
        snap_q = snap_q.filter(StockSnapshot.store_id.in_(store_ids))

    for pid, sid, qty in snap_q.all():
        result[(sid, pid)] = qty or 0

    event_q = (s.query(InventoryEvent.product_id, InventoryEvent.store_id,
                        func.sum(InventoryEvent.qty_delta))
                .filter(InventoryEvent.store_id.isnot(None),
                        InventoryEvent.event_date >= (bl_date or date.min),
                        InventoryEvent.event_date <= as_of_date))
    if product_ids is not None:
        event_q = event_q.filter(InventoryEvent.product_id.in_(product_ids))
    if store_ids is not None:
        event_q = event_q.filter(InventoryEvent.store_id.in_(store_ids))

    for pid, sid, delta in event_q.group_by(InventoryEvent.product_id,
                                             InventoryEvent.store_id).all():
        key = (sid, pid)
        result[key] = max(result.get(key, 0) + (delta or 0), 0)

    return result


def has_any_stock_loaded() -> bool:
    """True si existe al menos un snapshot de stock de tienda."""
    return db.session.query(StockSnapshot.id).first() is not None


# ===========================================================================
# 5. Helpers de ubicación WMS
# ===========================================================================

def build_location_code(location, box_number):
    """Genera location_code desde rack+nivel y número de caja.
    Ej: ('A-02', '01') → 'A-02-01'. Retorna None si falta algún componente."""
    loc = str(location   or '').strip().upper()
    box = str(box_number or '').strip()
    return f"{loc}-{box}" if loc and box else None


def parse_location_code(code):
    """Parsea location_code en (location, box_number).
    Ej: 'A-02-01' → ('A-02', '01'). Retorna (None, None) si falla."""
    if not code:
        return None, None
    parts = str(code).strip().split('-')
    if len(parts) < 2:
        return str(code).strip() or None, None
    return '-'.join(parts[:-1]), parts[-1]


def _parse_location_code(code):
    """Legacy: parsea 'A-02-03' → (rack, nivel, pallet). Usado en migración de esquema."""
    if not code:
        return None, None, None
    parts = str(code).strip().split('-')
    return tuple(parts[:3]) if len(parts) == 3 else (None, None, None)


# ===========================================================================
# 6. Background jobs
# ===========================================================================

def get_isolated_session():
    """Crea una sesión SQLAlchemy aislada para operaciones en threads."""
    Session = scoped_session(sessionmaker(bind=db.engine))
    return Session()


def update_job_status(job_id, status=None, progress=None, message=None, result=None):
    """Actualiza el estado de un job desde un thread. Thread-safe via sesión aislada."""
    session = None
    try:
        session = get_isolated_session()
        job = session.get(Job, job_id)
        if job:
            if status   is not None: job.status   = status
            if progress is not None: job.progress = progress
            if message  is not None: job.message  = message
            if result   is not None:
                job.result_json = json.dumps(result, default=str, ensure_ascii=False)
            job.updated_at = datetime.utcnow()
            session.commit()
    except Exception as e:
        if session:
            session.rollback()
        logger.error(f"Failed to update job status {job_id}: {e}")
    finally:
        if session:
            session.close()


def create_and_run_job(job_type, task_func, payload=None, user_id=None):
    """
    Crea un registro Job y ejecuta task_func en un thread del pool.
    Retorna job_id inmediatamente (el caller redirige a la página de estado).

    task_func(job_id, payload) se ejecuta en background con app_context activo.
    """
    from flask import current_app  # import local para evitar ciclo en nivel de módulo

    job_id = str(uuid4())
    job    = Job(id=job_id, job_type=job_type, status='queued',
                 progress=0, user_id=user_id, message='En cola...')
    if payload:
        job.set_payload(payload)
    db.session.add(job)
    db.session.commit()
    db.session.expire_all()

    # Capturar el app real antes de entrar al thread (current_app no es thread-safe)
    flask_app = current_app._get_current_object()

    def wrapped_task():
        with flask_app.app_context():
            try:
                update_job_status(job_id, status='running', progress=5,
                                  message='Iniciando...')
                task_func(job_id, payload or {})
            except Exception as e:
                import traceback
                tb = traceback.format_exc()
                update_job_status(job_id, status='error', progress=100,
                                  message=f'Error: {str(e)[:400]}')
                logger.error(f"Job {job_id} failed: {e}\n{tb}")

    if IS_SERVERLESS:
        wrapped_task()
    else:
        job_executor.submit(wrapped_task)
    return job_id


def upload_to_supabase_storage(file_obj, bucket, storage_path):
    """
    Sube un archivo a un bucket de Supabase Storage (reemplaza escrituras a
    disco local, que no persisten entre invocaciones serverless en Vercel).
    Requiere SUPABASE_URL y SUPABASE_SERVICE_ROLE_KEY en el entorno.
    Retorna storage_path si la subida fue exitosa.
    """
    from supabase import create_client

    supabase_url = os.environ.get('SUPABASE_URL')
    service_key = os.environ.get('SUPABASE_SERVICE_ROLE_KEY')
    if not supabase_url or not service_key:
        raise RuntimeError(
            'SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY no configuradas en el entorno.'
        )

    client = create_client(supabase_url, service_key)
    file_obj.seek(0)
    file_bytes = file_obj.read()
    client.storage.from_(bucket).upload(
        storage_path, file_bytes,
        file_options={'content-type': 'application/octet-stream', 'upsert': 'true'}
    )
    return storage_path


# ===========================================================================
# 7. Audit trail
# ===========================================================================

def log_audit(action, status="success", message="", entity_type=None,
              entity_id=None, run_id=None, metadata=None):
    """
    Escribe una entrada de audit trail. No lanza excepciones.

    Args:
        action: Identificador de acción (ej. "sales.upload")
        status: "success" | "fail"
        message: Descripción legible
        entity_type: Tipo de entidad afectada (opcional)
        entity_id: ID de la entidad (opcional)
        run_id: UUID de la corrida relacionada (opcional)
        metadata: Dict con contexto adicional (se serializa a JSON)
    """
    try:
        user_id = username_snapshot = role_snapshot = None
        ip_address = user_agent = None

        try:
            if _current_user and _current_user.is_authenticated:
                user_id           = _current_user.id
                username_snapshot = _current_user.username
                role_snapshot     = _current_user.role
        except Exception:
            pass

        try:
            if request:
                ip_address = request.remote_addr
                user_agent = (request.headers.get('User-Agent', '') or '')[:500]
        except Exception:
            pass

        metadata_json = None
        if metadata:
            try:
                metadata_json = json.dumps(metadata, default=str, ensure_ascii=False)
            except Exception:
                metadata_json = str(metadata)

        entry = AuditLog(
            user_id=user_id,
            username_snapshot=username_snapshot,
            role_snapshot=role_snapshot,
            action=action,
            entity_type=entity_type,
            entity_id=str(entity_id) if entity_id else None,
            run_id=run_id,
            status=status,
            message=message[:500] if message else None,
            metadata_json=metadata_json,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        db.session.add(entry)
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        logger.error(f"Failed to write audit log: {e}")


# ===========================================================================
# 8. Decoradores de acceso y helpers de mobile WMS
# ===========================================================================

WMS_MOBILE_ROLES = frozenset({
    'WarehouseOps', 'WarehouseManager', 'WarehouseOperator',
    'warehouse_op', 'warehouse_manager', 'warehouse_operator',
})
WMS_MOBILE_PERMS = (
    'wms:view', 'wms:pick', 'wms:moves',
    'wms:count_execute', 'wms:replen_execute', 'wms:replenishment_execute',
)


def is_wms_mobile_user(user):
    """True si el usuario pertenece a un rol operativo WMS o tiene permisos WMS core."""
    try:
        if not user or not getattr(user, 'is_authenticated', False):
            return False
        role = (getattr(user, 'role', '') or '').strip()
        if role in WMS_MOBILE_ROLES:
            return True
        for p in WMS_MOBILE_PERMS:
            try:
                if user.has_permission(p):
                    return True
            except Exception:
                continue
    except Exception:
        return False
    return False


def is_mobile_request(req):
    """Detección de dispositivo mobile basada en User-Agent."""
    try:
        ua = (req.headers.get('User-Agent', '') or '').lower()
    except Exception:
        return False
    return any(m in ua for m in
               ('iphone', 'ipod', 'android', 'mobile', 'blackberry', 'windows phone'))


def require_wms_mobile_access(f):
    """Decorator: solo usuarios WMS mobile (o Admin) pueden acceder."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if not _current_user.is_authenticated:
            return redirect(url_for('auth.login'))
        if (_current_user.role or '') == 'Admin' or is_wms_mobile_user(_current_user):
            return f(*args, **kwargs)
        flash('Acceso restringido al portal móvil WMS.', 'warning')
        return redirect(url_for('auth.home'))
    return decorated


def require_permission(permission):
    """Decorator: requiere un permiso específico para acceder a la ruta."""
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not _current_user.is_authenticated:
                return redirect(url_for('auth.login'))
            if not _current_user.has_permission(permission):
                flash('No tienes permiso para acceder a esta sección.', 'warning')
                return redirect(url_for('auth.home'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator


# ===========================================================================
# 9. Simulation session helpers
# ===========================================================================

SIMULATION_EXPIRY_MINUTES = 30


def store_simulation_results(sim_type, results, kpis=None, cd_remaining=None, meta=None):
    """
    Guarda resultados de simulación en la sesión Flask.
    sim_type: 'distribution', 'forecast', 'rebalancing'
    """
    if 'simulations' not in session:
        session['simulations'] = {}
    session['simulations'][sim_type] = {
        'results':      results,
        'kpis':         kpis or {},
        'cd_remaining': cd_remaining or [],
        'meta':         meta or {},
        'timestamp':    datetime.utcnow().isoformat(),
        'user_id':      _current_user.id if _current_user.is_authenticated else None,
    }
    session.modified = True


def get_simulation_results(sim_type):
    """Recupera resultados de simulación desde la sesión Flask. None si expiró."""
    if 'simulations' not in session:
        return None
    sim_data = session['simulations'].get(sim_type)
    if not sim_data:
        return None
    timestamp = datetime.fromisoformat(sim_data['timestamp'])
    if datetime.utcnow() - timestamp > timedelta(minutes=SIMULATION_EXPIRY_MINUTES):
        clear_simulation(sim_type)
        return None
    return sim_data


def clear_simulation(sim_type=None):
    """Borra datos de simulación de la sesión."""
    if 'simulations' not in session:
        return
    if sim_type:
        session['simulations'].pop(sim_type, None)
    else:
        session['simulations'] = {}
    session.modified = True


def has_active_simulation(sim_type=None):
    """Retorna True si hay una simulación activa (no expirada)."""
    if sim_type:
        return get_simulation_results(sim_type) is not None
    return bool(session.get('simulations', {}))


# ===========================================================================
# 10. Alerts summary (caché 45 s)
# ===========================================================================

ALERTS_CACHE_TTL = 45
_alerts_cache: dict = {'data': None, 'time': 0}


def get_alerts_summary(store_filter=None):
    """
    Resumen de alertas con caché de 45 s.
    Devuelve {high_count, medium_count, low_count, total_count}.
    """
    now = time.time()
    if _alerts_cache['data'] is None or (now - _alerts_cache['time']) >= ALERTS_CACHE_TTL:
        try:
            from app import compute_alerts  # lazy: compute_alerts vive en app.py por ahora
            _alerts_cache['data'] = compute_alerts()
            _alerts_cache['time'] = now
        except Exception:
            _alerts_cache['data'] = []
            _alerts_cache['time'] = now

    all_alerts = _alerts_cache['data']
    if store_filter:
        all_alerts = [a for a in all_alerts
                      if a.get('location') == store_filter and a.get('location_type') == 'store']

    high   = sum(1 for a in all_alerts if a['severity'] == 'HIGH')
    medium = sum(1 for a in all_alerts if a['severity'] == 'MEDIUM')
    low    = sum(1 for a in all_alerts if a['severity'] == 'LOW')
    return {'high_count': high, 'medium_count': medium, 'low_count': low,
            'total_count': high + medium + low}


# ===========================================================================
# 11. Risk score (slow stock)
# ===========================================================================

def compute_risk_score(product_id):
    """
    Calcula risk score (0-100) para un SKU basado en ciclo de vida y stock.
    Retorna: (risk_score, risk_reason)
    """
    today = date.today()
    product = db.session.get(Product, product_id)
    if not product:
        return 0, "Producto no encontrado"

    lifecycle = SkuLifecycle.query.filter_by(product_id=product_id).first()

    days_since_last_sale = None
    if lifecycle and lifecycle.last_sale_date_global:
        days_since_last_sale = (today - lifecycle.last_sale_date_global).days
    else:
        last_sale = db.session.query(func.max(SalesWeeklyAgg.week_start)).filter(
            SalesWeeklyAgg.product_id == product_id,
            SalesWeeklyAgg.units > 0
        ).scalar()
        if last_sale:
            days_since_last_sale = (today - last_sale).days

    days_since_last_purchase = 0
    if lifecycle and lifecycle.last_purchase_date:
        days_since_last_purchase = (today - lifecycle.last_purchase_date).days

    stock_cd = db.session.query(func.coalesce(func.sum(StockCD.quantity), 0)).filter(
        StockCD.product_id == product_id
    ).scalar() or 0
    stock_stores = db.session.query(func.coalesce(func.sum(StockSnapshot.quantity), 0)).filter(
        StockSnapshot.product_id == product_id
    ).scalar() or 0
    total_stock = int(stock_cd) + int(stock_stores)

    score_sale = min(100, (days_since_last_sale / 120) * 100) if days_since_last_sale is not None else 100
    score_stock = min(40, math.log10(total_stock + 1) * 10)
    score_purchase = min(30, (days_since_last_purchase / 180) * 30) if days_since_last_purchase > 0 else 0
    risk_score = max(0, min(100, int(score_sale + score_stock + score_purchase)))

    reasons = []
    if days_since_last_sale is not None:
        reasons.append(f"Sin ventas hace {days_since_last_sale} días")
    else:
        reasons.append("Sin registro de ventas")
    reasons.append(f"Stock total: {total_stock:,}")
    if days_since_last_purchase > 0:
        reasons.append(f"Última compra hace {days_since_last_purchase} días")

    return risk_score, ", ".join(reasons)
