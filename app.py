import os
import json
import secrets
import io
import uuid
import math
import datetime as dt
from datetime import datetime, timedelta, date
from io import BytesIO
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy import func, or_
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, jsonify, abort
import traceback as tb_module
from flask_login import login_required, current_user, UserMixin
from flask_wtf.csrf import CSRFProtect

# -- Fase 2: extensions y blueprints --
from extensions import db, login_manager
from blueprints.auth      import bp as auth_bp
from blueprints.admin     import bp as admin_bp
from blueprints.audit     import bp as audit_bp
from blueprints.uploads   import bp as uploads_bp
from blueprints.dashboard import bp as dashboard_bp
from blueprints.ai           import bp as ai_bp
from blueprints.forecast     import bp as forecast_bp
from blueprints.distribution import bp as distribution_bp
from blueprints.inventory    import bp as inventory_bp
from blueprints.rebalancing  import bp as rebalancing_bp
from blueprints.planner      import bp as planner_bp

import re as _re_module
from decimal import Decimal, InvalidOperation

# Fase 2: normalize_sku, Pagination y constantes importados desde utils/models
from utils import (
    normalize_sku, Pagination, paginate_list,
    next_monday, has_any_stock_loaded, get_analysis_end_date, get_weekly_sales,
    _get_baseline_date, get_cd_operational_stock, get_store_operational_stock,
    get_cd_operational_stock_bulk, get_cd_stock_map, get_cd_total_stock_units,
    get_store_operational_stock_bulk,
    build_location_code, parse_location_code, _parse_location_code,
    get_isolated_session, update_job_status, create_and_run_job, job_executor,
    log_audit,
    is_wms_mobile_user, is_mobile_request, require_wms_mobile_access, require_permission,
    WMS_MOBILE_ROLES, WMS_MOBILE_PERMS,
)

MIN_WEEKS = 3  # mínimo de semanas de historia requeridas por SKU–Tienda

# ------------------ Stock-out Replenishment Constants ------------------
STOCKOUT_RECENT_WEEKS = 1
STOCKOUT_HIST_WEEKS   = 8
STOCKOUT_TARGET_WOC   = 1.0
STOCKOUT_MAX_QTY      = 3
STOCKOUT_DEBUG        = False


# ------------------ Config ------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

app = Flask(__name__)  # ✅ primero se crea app
_flask_env = os.getenv('FLASK_ENV', 'production')
_secret_key = os.getenv('SECRET_KEY')
if not _secret_key:
    if _flask_env == 'development':
        _secret_key = secrets.token_hex(32)
        print(f"[WARN] SECRET_KEY no definida. Usando clave temporal: {_secret_key}")
    else:
        raise RuntimeError(
            "SECRET_KEY debe estar definida en el entorno. "
            "Configúrala en .env o como variable de entorno del sistema."
        )
app.config['SECRET_KEY'] = _secret_key

# ------------------ CSRF ------------------
CSRF_ENABLED = os.getenv('CSRF_ENABLED', '0') == '1'
app.config['WTF_CSRF_TIME_LIMIT'] = None
if CSRF_ENABLED:
    csrf = CSRFProtect(app)
    print("[CSRF] Protección activa")
else:
    csrf = None
    app.jinja_env.globals['csrf_token'] = lambda: ''
    print("[WARN] CSRF desactivado - SOLO para migración. Activar con CSRF_ENABLED=1")

db_path = os.path.join(BASE_DIR, 'app.db')  # ✅ app.db junto a app.py

app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv(
    'SQLALCHEMY_DATABASE_URI',
    f'sqlite:///{db_path}'
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Pool para el pooler Supavisor de Supabase (modo transacción, puerto 6543):
# Supavisor ya poolea por delante, así que un pool chico alcanza — pero no
# puede ser 1: hay código (bootstrap de esquema, algunas rutas) que
# mantiene una conexión abierta y anida otra (ej. inspect(db.engine)
# dentro de un `with db.engine.connect()`), y con pool_size=1 eso se
# bloquea hasta agotar el timeout. No aplica a SQLite (poolclass distinto).
if app.config['SQLALCHEMY_DATABASE_URI'].startswith('postgres'):
    app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
        'pool_pre_ping': True,
        'pool_size': 5,
        'max_overflow': 5,
        'pool_recycle': 300,
    }

db.init_app(app)
login_manager.init_app(app)
login_manager.login_view = 'auth.login'

app.register_blueprint(auth_bp)
app.register_blueprint(admin_bp)
app.register_blueprint(audit_bp)
app.register_blueprint(uploads_bp)
app.register_blueprint(dashboard_bp)
app.register_blueprint(ai_bp)
app.register_blueprint(forecast_bp)
app.register_blueprint(distribution_bp)
app.register_blueprint(inventory_bp)
app.register_blueprint(rebalancing_bp)
app.register_blueprint(planner_bp)

# ------------------ Jinja Filters ------------------
def format_number(value):
    try:
        return f"{int(value):,}".replace(",", ".")
    except Exception:
        try:
            return f"{float(value):,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        except Exception:
            return value

app.jinja_env.filters["format_number"] = format_number

# ------------------ Global AJAX Error Handler ------------------
from werkzeug.exceptions import HTTPException

@app.errorhandler(Exception)
def handle_exception(e):
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    
    if isinstance(e, HTTPException):
        code = e.code
        message = e.description
    else:
        code = 500
        message = str(e) if str(e) else 'Internal Server Error'
    
    if is_ajax:
        response = {
            'ok': False,
            'message': message,
            'category': 'danger'
        }
        if app.debug:
            response['traceback'] = tb_module.format_exc()
        return jsonify(response), code
    
    if isinstance(e, HTTPException):
        return e
    
    raise e


# ------------------ Modelos (extraídos a models.py — Fase 2) ------------------
from models import (
    # RBAC config
    ROLES, ROLE_PERMISSIONS, PERMISSION_MODULES, PERMISSION_LABELS,
    # Domain constants
    RUN_WORKFLOW_STATUSES, PLAN_STATUSES, PLAN_URGENCIES, PLANNER_WMS_EVENT_TYPES,
    INVENTORY_EVENT_TYPES,
    WMS_STOCK_BUCKETS, WMS_WAVE_SOURCES, WMS_WAVE_ACTIVE_STATUSES, WMS_WAVE_TERMINAL,
    WMS_URGENCY_RANK,
    PICK_WAVE_STATUSES, PICK_WAVE_PRIORITIES, PICK_TASK_STATUSES,
    WMS_PICK_ISSUE_REASONS, WMS_SCAN_TYPES,
    WMS_CC_RUN_STATUSES, WMS_CC_TASK_STATUSES, WMS_CC_VARIANCE_TYPES,
    WMS_REPLEN_RUN_STATUSES, WMS_REPLEN_TASK_STATUSES,
    WMS_RECV_RUN_STATUSES, WMS_RECV_LINE_STATUSES, WMS_RECV_SOURCE_TYPES,
    WMS_PACK_RUN_STATUSES, WMS_PACK_LINE_STATUSES, WMS_PACK_PACKAGE_STATUSES, WMS_PACK_TYPES,
    # Auth / RBAC models
    User, Role, Permission, RolePermission,
    # Core
    Product, Store, DistributionRecord, SalesWeeklyAgg, StockCD, StockSnapshot,
    # Runs / Forecast
    Run, PredictionRun, Prediction, ForecastResult, ForecastBatchRun, ForecastBatchItem,
    # Audit
    AuditLog,
    # Rebalancing
    RebalanceRun, RebalanceSuggestion, ManualTransferRun, ManualTransferItem,
    # Jobs
    Job,
    # Slow Stock
    SkuLifecycle, SkuStoreLifecycle, SlowStockRun, SlowStockSuggestion,
    # FastPlanner
    DistributionPlan, DistributionPlanLine, DistributionAdjustmentLog,
    PlanActivityLog, PlannerWmsEventLog,
    StoreTransferRun, StoreTransferLine,
    # Inventory Ledger
    InventoryBaseline, InventoryEvent, ProductHold, AiRunInsight,
    # WMS core
    WmsWarehouse, WmsLocation, WmsInventory, WmsMovement, WmsMoveRun, WmsMoveLine,
    WmsInventoryEvent,
    # WMS pick waves
    WmsPickWave, WmsPickTask, WmsOperatorKpiDaily, WmsPickReservation,
    WmsPickScanLog, WmsPickIssue,
    # WMS cycle counts
    WmsCycleCountRun, WmsCycleCountTask, WmsInventoryAdjustmentLog,
    # WMS replenishment
    WmsReplenishmentRun, WmsReplenishmentTask,
    # WMS receiving
    WmsReceivingRun, WmsReceivingLine,
    # WMS packing
    WmsPackingRun, WmsPackingLine, WmsPackage, WmsPackageLine,
)

def _ensure_wms_defaults(session=None):
    s = session or db.session
    from sqlalchemy import inspect, text
    if db.engine.dialect.name != 'sqlite':
        # Estas columnas/tablas ya existen vía db.create_all() en una BD nueva
        # (ej. Postgres/Supabase); este backfill es solo para instalaciones
        # SQLite antiguas y usa sintaxis SQLite-only (AUTOINCREMENT/DATETIME).
        return
    inspector = inspect(db.engine)
    if 'rebalance_run' in inspector.get_table_names():
        rebal_cols = [c['name'] for c in inspector.get_columns('rebalance_run')]
        if 'trace_json' not in rebal_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE rebalance_run ADD COLUMN trace_json TEXT"))
                conn.commit()
            print("[REBAL] Added column rebalance_run.trace_json")
    if 'wms_inventory' in inspector.get_table_names():
        inv_cols = [c['name'] for c in inspector.get_columns('wms_inventory')]
        if 'updated_at' not in inv_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE wms_inventory ADD COLUMN updated_at DATETIME"))
                conn.commit()
            print("[WMS] Added column wms_inventory.updated_at")
        if 'stock_bucket' not in inv_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE wms_inventory ADD COLUMN stock_bucket VARCHAR(10) NOT NULL DEFAULT 'MAIN'"))
                conn.execute(text("UPDATE wms_inventory SET stock_bucket='MAIN' WHERE stock_bucket IS NULL OR stock_bucket=''"))
                conn.commit()
            print("[WMS] Added column wms_inventory.stock_bucket (backfilled=MAIN)")
    if 'distribution_plan' in inspector.get_table_names():
        plan_cols = [c['name'] for c in inspector.get_columns('distribution_plan')]
        if 'source' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN source VARCHAR(10) NOT NULL DEFAULT 'AUTO'"))
                conn.commit()
            print("[WMS] Added column distribution_plan.source")
        if 'closed_by_user_id' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN closed_by_user_id INTEGER"))
                conn.commit()
            print("[WMS] Added column distribution_plan.closed_by_user_id")
        if 'closed_at' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN closed_at DATETIME"))
                conn.commit()
            print("[WMS] Added column distribution_plan.closed_at")
        if 'exceptions_file_name' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN exceptions_file_name TEXT"))
                conn.commit()
            print("[WMS] Added column distribution_plan.exceptions_file_name")
        if 'exceptions_count' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN exceptions_count INTEGER NOT NULL DEFAULT 0"))
                conn.commit()
            print("[WMS] Added column distribution_plan.exceptions_count")
        if 'wms_wave_id' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN wms_wave_id INTEGER"))
                conn.commit()
            print("[PLANNER-WMS] Added column distribution_plan.wms_wave_id")
        if 'wms_status' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN wms_status VARCHAR(30)"))
                conn.commit()
            print("[PLANNER-WMS] Added column distribution_plan.wms_status")
        if 'store_transfer_run_id' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN store_transfer_run_id INTEGER"))
                conn.commit()
            print("[PLANNER] Added column distribution_plan.store_transfer_run_id")
        if 'exhaust_cd_stock' not in plan_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE distribution_plan ADD COLUMN exhaust_cd_stock BOOLEAN NOT NULL DEFAULT 0"))
                conn.commit()
            print("[PLAN] Added column distribution_plan.exhaust_cd_stock")
    with db.engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS store_transfer_run (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id INTEGER NOT NULL REFERENCES distribution_plan(id),
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                created_by_user_id INTEGER REFERENCES user(id),
                status VARCHAR(20) NOT NULL DEFAULT 'POSTED',
                total_lines INTEGER NOT NULL DEFAULT 0,
                total_units INTEGER NOT NULL DEFAULT 0,
                note TEXT
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS store_transfer_line (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transfer_run_id INTEGER NOT NULL REFERENCES store_transfer_run(id),
                store_id INTEGER NOT NULL REFERENCES store(id),
                product_id INTEGER NOT NULL REFERENCES product(id),
                sku VARCHAR(64) NOT NULL,
                product_name VARCHAR(255),
                qty_sent INTEGER NOT NULL DEFAULT 0,
                note TEXT
            )
        """))
        conn.commit()
    print("[PLANNER] store_transfer_run / store_transfer_line tables ensured")
    if 'wms_pick_wave' in inspector.get_table_names():
        wave_cols = [c['name'] for c in inspector.get_columns('wms_pick_wave')]
        _wave_migrations = {
            'urgency_level': "ALTER TABLE wms_pick_wave ADD COLUMN urgency_level VARCHAR(10) NOT NULL DEFAULT 'MEDIUM'",
            'priority_rank': "ALTER TABLE wms_pick_wave ADD COLUMN priority_rank INTEGER NOT NULL DEFAULT 2",
            'assigned_to': "ALTER TABLE wms_pick_wave ADD COLUMN assigned_to INTEGER",
            'assigned_at': "ALTER TABLE wms_pick_wave ADD COLUMN assigned_at DATETIME",
            'pick_started_at': "ALTER TABLE wms_pick_wave ADD COLUMN pick_started_at DATETIME",
            'pick_finished_at': "ALTER TABLE wms_pick_wave ADD COLUMN pick_finished_at DATETIME",
            'closed_at': "ALTER TABLE wms_pick_wave ADD COLUMN closed_at DATETIME",
            'total_lines': "ALTER TABLE wms_pick_wave ADD COLUMN total_lines INTEGER NOT NULL DEFAULT 0",
            'total_units': "ALTER TABLE wms_pick_wave ADD COLUMN total_units INTEGER NOT NULL DEFAULT 0",
            'picked_lines': "ALTER TABLE wms_pick_wave ADD COLUMN picked_lines INTEGER NOT NULL DEFAULT 0",
            'picked_units': "ALTER TABLE wms_pick_wave ADD COLUMN picked_units INTEGER NOT NULL DEFAULT 0",
            'short_lines': "ALTER TABLE wms_pick_wave ADD COLUMN short_lines INTEGER NOT NULL DEFAULT 0",
            'short_units': "ALTER TABLE wms_pick_wave ADD COLUMN short_units INTEGER NOT NULL DEFAULT 0",
            'wave_source': "ALTER TABLE wms_pick_wave ADD COLUMN wave_source VARCHAR(20) NOT NULL DEFAULT 'PLANNER'",
            'external_reference': "ALTER TABLE wms_pick_wave ADD COLUMN external_reference VARCHAR(200)",
            'customer_name': "ALTER TABLE wms_pick_wave ADD COLUMN customer_name VARCHAR(200)",
            'channel': "ALTER TABLE wms_pick_wave ADD COLUMN channel VARCHAR(50)",
            'source_warehouse_code': "ALTER TABLE wms_pick_wave ADD COLUMN source_warehouse_code VARCHAR(20) NOT NULL DEFAULT 'MAIN'",
            'source_stock_bucket': "ALTER TABLE wms_pick_wave ADD COLUMN source_stock_bucket VARCHAR(10) NOT NULL DEFAULT 'MAIN'",
        }
        for col_name, sql_stmt in _wave_migrations.items():
            if col_name not in wave_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(sql_stmt))
                    conn.commit()
                print(f"[WMS] Added column wms_pick_wave.{col_name}")
        if 'source_warehouse_code' not in wave_cols:
            try:
                with db.engine.connect() as conn:
                    conn.execute(text(
                        "UPDATE wms_pick_wave SET source_warehouse_code='MAIN'"
                        " WHERE source_warehouse_code IS NULL OR source_warehouse_code=''"
                    ))
                    conn.commit()
                print("[WMS] Backfilled source_warehouse_code=MAIN for existing waves")
            except Exception as _swce:
                print(f"[WMS] WARNING: source_warehouse_code backfill failed: {_swce}")
        if 'wave_source' not in wave_cols:
            try:
                with db.engine.connect() as conn:
                    conn.execute(text(
                        "UPDATE wms_pick_wave SET wave_source='PLANNER' WHERE wave_source IS NULL OR wave_source=''"
                    ))
                    conn.commit()
                print("[WMS] Backfilled wave_source=PLANNER for existing waves")
            except Exception as _wse:
                print(f"[WMS] WARNING: wave_source backfill failed: {_wse}")
        if 'source_stock_bucket' not in wave_cols:
            try:
                with db.engine.connect() as conn:
                    conn.execute(text(
                        "UPDATE wms_pick_wave SET source_stock_bucket='WEB'"
                        " WHERE wave_source='MANUAL_WEB'"
                    ))
                    conn.execute(text(
                        "UPDATE wms_pick_wave SET source_stock_bucket='MAIN'"
                        " WHERE source_stock_bucket IS NULL OR source_stock_bucket=''"
                    ))
                    conn.commit()
                print("[WMS] Backfilled source_stock_bucket from wave_source")
            except Exception as _sse:
                print(f"[WMS] WARNING: source_stock_bucket backfill failed: {_sse}")
    if 'wms_pick_task' in inspector.get_table_names():
        task_cols = [c['name'] for c in inspector.get_columns('wms_pick_task')]
        _task_migrations = {
            'product_name': "ALTER TABLE wms_pick_task ADD COLUMN product_name VARCHAR(200)",
            'category': "ALTER TABLE wms_pick_task ADD COLUMN category VARCHAR(100)",
            'short_qty': "ALTER TABLE wms_pick_task ADD COLUMN short_qty INTEGER NOT NULL DEFAULT 0",
            'location_hint': "ALTER TABLE wms_pick_task ADD COLUMN location_hint VARCHAR(100)",
            'updated_at': "ALTER TABLE wms_pick_task ADD COLUMN updated_at DATETIME",
        }
        for col_name, sql_stmt in _task_migrations.items():
            if col_name not in task_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(sql_stmt))
                    conn.commit()
                print(f"[WMS] Added column wms_pick_task.{col_name}")
    if 'wms_pick_reservation' in inspector.get_table_names():
        res_cols = [c['name'] for c in inspector.get_columns('wms_pick_reservation')]
        _res_migrations = {
            'task_id': "ALTER TABLE wms_pick_reservation ADD COLUMN task_id INTEGER",
            'location_code': "ALTER TABLE wms_pick_reservation ADD COLUMN location_code VARCHAR(100)",
            'qty_picked': "ALTER TABLE wms_pick_reservation ADD COLUMN qty_picked INTEGER NOT NULL DEFAULT 0",
            'status': "ALTER TABLE wms_pick_reservation ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'OPEN'",
            'created_at': "ALTER TABLE wms_pick_reservation ADD COLUMN created_at DATETIME",
            'updated_at': "ALTER TABLE wms_pick_reservation ADD COLUMN updated_at DATETIME",
            'sequence_order': "ALTER TABLE wms_pick_reservation ADD COLUMN sequence_order INTEGER NOT NULL DEFAULT 0",
            'is_reallocation': "ALTER TABLE wms_pick_reservation ADD COLUMN is_reallocation BOOLEAN NOT NULL DEFAULT 0",
            'reallocated_from_reservation_id': "ALTER TABLE wms_pick_reservation ADD COLUMN reallocated_from_reservation_id INTEGER",
            'stock_bucket': "ALTER TABLE wms_pick_reservation ADD COLUMN stock_bucket VARCHAR(10) NOT NULL DEFAULT 'MAIN'",
        }
        for col_name, sql_stmt in _res_migrations.items():
            if col_name not in res_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(sql_stmt))
                    conn.commit()
                print(f"[WMS] Added column wms_pick_reservation.{col_name}")
        if 'sequence_order' not in res_cols:
            try:
                with db.engine.connect() as conn:
                    conn.execute(text(
                        "UPDATE wms_pick_reservation SET sequence_order = id WHERE sequence_order = 0"
                    ))
                    conn.commit()
                print("[WMS] Populated sequence_order for existing reservations")
            except Exception as _se:
                print(f"[WMS] WARNING: sequence_order backfill failed: {_se}")
        if 'stock_bucket' not in res_cols:
            try:
                with db.engine.connect() as conn:
                    conn.execute(text("""
                        UPDATE wms_pick_reservation
                        SET stock_bucket = COALESCE(
                            (SELECT source_stock_bucket FROM wms_pick_wave WHERE wms_pick_wave.id = wms_pick_reservation.wave_id),
                            'MAIN'
                        )
                        WHERE stock_bucket IS NULL OR stock_bucket = ''
                    """))
                    conn.commit()
                print("[WMS] Backfilled stock_bucket for existing reservations from wave")
            except Exception as _rbe:
                print(f"[WMS] WARNING: reservation stock_bucket backfill failed: {_rbe}")
    if 'wms_location' in inspector.get_table_names():
        loc_cols = [c['name'] for c in inspector.get_columns('wms_location')]
        _loc_migrations = {
            'rack': "ALTER TABLE wms_location ADD COLUMN rack VARCHAR(50)",
            'level': "ALTER TABLE wms_location ADD COLUMN level VARCHAR(50)",
            'pallet_position': "ALTER TABLE wms_location ADD COLUMN pallet_position VARCHAR(50)",
        }
        newly_added = []
        for col_name, sql_stmt in _loc_migrations.items():
            if col_name not in loc_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(sql_stmt))
                    conn.commit()
                newly_added.append(col_name)
                print(f"[WMS] Added column wms_location.{col_name}")
        if newly_added:
            try:
                with db.engine.connect() as conn:
                    rows = conn.execute(text("SELECT id, location_code FROM wms_location WHERE rack IS NULL")).fetchall()
                    migrated = 0
                    for row in rows:
                        r, lv, pp = _parse_location_code(row[1])
                        if r:
                            conn.execute(
                                text("UPDATE wms_location SET rack=:r, level=:lv, pallet_position=:pp WHERE id=:id"),
                                {'r': r, 'lv': lv, 'pp': pp, 'id': row[0]}
                            )
                            migrated += 1
                    conn.commit()
                if migrated:
                    print(f"[WMS] Data migration: parsed location_code into rack/level/pallet for {migrated} rows")
            except Exception as e:
                print(f"[WMS] Data migration warning (non-fatal): {e}")
        _loc_new_migrations = {
            'location': "ALTER TABLE wms_location ADD COLUMN location VARCHAR(100)",
            'box_number': "ALTER TABLE wms_location ADD COLUMN box_number VARCHAR(50)",
            'min_units': "ALTER TABLE wms_location ADD COLUMN min_units INTEGER",
            'target_units': "ALTER TABLE wms_location ADD COLUMN target_units INTEGER",
        }
        loc_new_added = []
        for col_name, sql_stmt in _loc_new_migrations.items():
            if col_name not in loc_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(sql_stmt))
                    conn.commit()
                loc_new_added.append(col_name)
                print(f"[WMS] Added column wms_location.{col_name}")
        if loc_new_added:
            try:
                with db.engine.connect() as conn:
                    rows = conn.execute(text("SELECT id, location_code FROM wms_location WHERE location IS NULL")).fetchall()
                    migrated = 0
                    for row in rows:
                        parts = (row[1] or '').split('-')
                        if len(parts) >= 2:
                            loc_val = '-'.join(parts[:-1])
                            box_val = parts[-1]
                            conn.execute(
                                text("UPDATE wms_location SET location=:loc, box_number=:box WHERE id=:id"),
                                {'loc': loc_val, 'box': box_val, 'id': row[0]}
                            )
                            migrated += 1
                    conn.commit()
                if migrated:
                    print(f"[WMS] Data migration: parsed location_code into location/box_number for {migrated} rows")
            except Exception as e:
                print(f"[WMS] Data migration location/box warning (non-fatal): {e}")
    wh = s.query(WmsWarehouse).filter_by(code='MAIN').first()
    if not wh:
        wh = WmsWarehouse(code='MAIN', name='Main Warehouse')
        s.add(wh)
        s.flush()
        print("[WMS] Created default warehouse MAIN")
    loc = s.query(WmsLocation).filter_by(warehouse_id=wh.id, location_code='BULK-DEFAULT').first()
    if not loc:
        loc = WmsLocation(warehouse_id=wh.id, location_code='BULK-DEFAULT', location_type='BULK', is_active=True)
        s.add(loc)
        s.flush()
        print("[WMS] Created default location BULK-DEFAULT (MAIN)")
    # WEB warehouse: keep for backward compat but inventory now uses stock_bucket, not warehouse
    wh_web = s.query(WmsWarehouse).filter_by(code='WEB').first()
    if not wh_web:
        wh_web = WmsWarehouse(code='WEB', name='Bodega Web (legacy — stock en bucket WEB)')
        s.add(wh_web)
        s.flush()
        print("[WMS] Created WEB warehouse (legacy BC)")
    # Shared-location model: MAIN and WEB use the same physical locations.
    # Stock is separated ONLY by stock_bucket in WmsInventory.
    # WEB-FALLBACK is a legacy virtual location — do NOT create it for new installs.
    # If it exists in the DB (old data), leave it for backward compat but never add new reservations to it.
    return wh, loc


def _sync_wms_to_stockcd(warehouse_id, snapshot_date, session=None):
    s = session or db.session
    agg = (
        s.query(WmsInventory.product_id, func.sum(WmsInventory.on_hand_units).label('total'))
        .filter(WmsInventory.warehouse_id == warehouse_id)
        .group_by(WmsInventory.product_id)
        .all()
    )
    s.query(StockCD).filter_by(as_of_date=snapshot_date).delete()
    for pid, total in agg:
        if total and total > 0:
            s.add(StockCD(as_of_date=snapshot_date, product_id=pid, quantity=int(total)))
    bl = s.query(InventoryBaseline).filter_by(scope='cd').first()
    if bl:
        bl.baseline_date = snapshot_date
        bl.created_at = datetime.utcnow()
    else:
        s.add(InventoryBaseline(scope='cd', baseline_date=snapshot_date))
    s.flush()


def wms_create_pick_wave_for_plan(plan_id, priority='MEDIUM', warehouse_code='MAIN', user=None):
    app.logger.debug(f"[WMS] wave create start plan={plan_id} warehouse={warehouse_code}")
    wh = db.session.query(WmsWarehouse).filter_by(code=warehouse_code).first()
    if not wh:
        raise ValueError(f"Warehouse {warehouse_code} not found")

    demand_rows = (
        db.session.query(
            DistributionPlanLine.product_id,
            func.sum(
                func.coalesce(DistributionPlanLine.qty_final, DistributionPlanLine.qty_planned)
            ).label('total_qty')
        )
        .filter(DistributionPlanLine.plan_id == plan_id)
        .filter(
            func.coalesce(DistributionPlanLine.qty_final, DistributionPlanLine.qty_planned) > 0
        )
        .group_by(DistributionPlanLine.product_id)
        .all()
    )
    if not demand_rows:
        raise ValueError("No hay líneas con cantidad > 0 en este plan")

    product_ids_needed = [r.product_id for r in demand_rows]
    demand_map = {r.product_id: int(r.total_qty) for r in demand_rows}

    products_map = {
        p.id: p for p in db.session.query(Product).filter(Product.id.in_(product_ids_needed)).all()
    }

    all_locs = db.session.query(WmsLocation).filter_by(warehouse_id=wh.id).all()
    loc_type_map = {loc.id: loc.location_type or 'BULK' for loc in all_locs}
    loc_code_map = {loc.id: loc.location_code for loc in all_locs}
    loc_active_map = {loc.id: loc.is_active for loc in all_locs}
    loc_location_map = {loc.id: (loc.location or loc.rack or '') for loc in all_locs}
    loc_box_map = {loc.id: (loc.box_number or loc.pallet_position or '') for loc in all_locs}
    loc_rack_map = {loc.id: (loc.rack or '') for loc in all_locs}
    loc_level_map = {loc.id: (loc.level or '') for loc in all_locs}
    loc_pallet_map = {loc.id: (loc.pallet_position or '') for loc in all_locs}

    LOCATION_TYPE_PRIORITY = {'PICK': 1, 'BULK': 2}

    inv_rows = (
        db.session.query(WmsInventory)
        .filter(WmsInventory.stock_bucket == 'MAIN')
        .filter(WmsInventory.product_id.in_(product_ids_needed))
        .all()
    )
    app.logger.debug(f"[WMS] reserve bucket=MAIN product_ids={len(product_ids_needed)} inv_rows={len(inv_rows)}")

    inv_by_product = {}
    for inv in inv_rows:
        if not loc_active_map.get(inv.location_id, False):
            continue
        avail = max(0, (inv.on_hand_units or 0) - (inv.allocated_units or 0))
        if avail <= 0:
            continue
        inv_by_product.setdefault(inv.product_id, []).append(inv)

    for pid in inv_by_product:
        inv_by_product[pid].sort(key=lambda i: (
            LOCATION_TYPE_PRIORITY.get(loc_type_map.get(i.location_id, 'BULK'), 9),
            max(0, (i.on_hand_units or 0) - (i.allocated_units or 0)),
            loc_location_map.get(i.location_id, ''),
            loc_box_map.get(i.location_id, ''),
            loc_code_map.get(i.location_id, '')
        ))

    urgency = priority if priority in WMS_URGENCY_RANK else 'MEDIUM'
    wave = WmsPickWave(
        warehouse_code=warehouse_code,
        source_warehouse_code=warehouse_code,
        source_stock_bucket='MAIN',
        plan_id=plan_id,
        wave_source='PLANNER',
        priority=priority,
        urgency_level=urgency,
        priority_rank=WMS_URGENCY_RANK.get(urgency, 2),
        status='READY_TO_ASSIGN',
        total_lines=len(demand_map),
        total_units=sum(demand_map.values()),
        created_by_user_id=user.id if user else None
    )
    db.session.add(wave)
    db.session.flush()

    total_requested = 0
    total_reserved = 0
    has_shortage = False

    for pid, qty_needed in demand_map.items():
        product = products_map.get(pid)
        sku = product.sku if product else f"PID-{pid}"
        total_requested += qty_needed
        qty_remaining = qty_needed
        task_reserved = 0
        reservations_for_task = []

        for inv in inv_by_product.get(pid, []):
            if qty_remaining <= 0:
                break
            avail = max(0, (inv.on_hand_units or 0) - (inv.allocated_units or 0))
            if avail <= 0:
                continue
            to_reserve = min(avail, qty_remaining)
            inv.allocated_units = min(
                inv.on_hand_units or 0,
                (inv.allocated_units or 0) + to_reserve
            )
            inv.updated_at = datetime.utcnow()
            qty_remaining -= to_reserve
            task_reserved += to_reserve

            loc_code = loc_code_map.get(inv.location_id, '')
            _loc_str = loc_location_map.get(inv.location_id, '')
            _box_str = loc_box_map.get(inv.location_id, '')
            app.logger.debug(f"[WMS] reserve sku={sku} bucket=MAIN "
                             f"location={_loc_str} box={_box_str} code={loc_code} qty={to_reserve}")
            reservations_for_task.append({
                'location_id': inv.location_id,
                'location_code': loc_code,
                'qty_reserved': to_reserve,
            })

            db.session.add(WmsInventoryEvent(
                event_type='PICK_RESERVE',
                ref_type='pick_wave',
                ref_id=str(wave.id),
                warehouse_id=wh.id,
                location_id=inv.location_id,
                product_id=pid,
                delta_units=0,
                delta_pallets=0,
                note=f"Reserva picking: {to_reserve} uds en {loc_code} para wave #{wave.id}"
            ))

        total_reserved += task_reserved
        task_short = qty_remaining
        if task_short > 0:
            has_shortage = True

        task_status = 'OPEN' if task_short == 0 else 'SHORT'
        task_note = None if task_short == 0 else f'PARTIAL: reservado {task_reserved}/{qty_needed}'
        if task_reserved == 0:
            task_note = 'NO_STOCK_AVAILABLE'

        best_loc = reservations_for_task[0]['location_code'] if reservations_for_task else None

        task = WmsPickTask(
            wave_id=wave.id,
            product_id=pid,
            sku=sku,
            product_name=product.name if product else sku,
            category=product.category if product else None,
            qty_requested=qty_needed,
            qty_picked=0,
            short_qty=task_short,
            status=task_status,
            location_hint=best_loc,
            note=task_note
        )
        db.session.add(task)
        db.session.flush()

        for r in reservations_for_task:
            db.session.add(WmsPickReservation(
                wave_id=wave.id,
                task_id=task.id,
                product_id=pid,
                location_id=r['location_id'],
                location_code=r['location_code'],
                stock_bucket='MAIN',
                qty_reserved=r['qty_reserved'],
                qty_picked=0,
                status='OPEN',
            ))

        app.logger.debug(f"[WMS] reserve sku={sku} bucket=MAIN required={qty_needed} reserved={task_reserved} remaining={task_short}")

    wave.status = 'NEEDS_REVIEW' if has_shortage else 'READY_TO_ASSIGN'
    db.session.flush()

    app.logger.info(f"[WMS] wave created: wave_id={wave.id} plan_id={plan_id} "
          f"requested={total_requested} reserved={total_reserved} status={wave.status}")

    try:
        log_audit(
            action='wms.wave.created',
            entity_type='wms_pick_wave',
            entity_id=wave.id,
            status='success',
            message=f'Pick Wave #{wave.id} creada para plan {plan_id}',
            metadata={
                'wave_id': wave.id,
                'plan_id': plan_id,
                'total_skus': len(demand_map),
                'total_units_requested': total_requested,
                'total_units_reserved': total_reserved,
                'wave_status': wave.status,
                'warehouse_code': warehouse_code
            }
        )
    except Exception:
        pass

    return wave, total_requested, total_reserved


def create_manual_pick_wave(wave_source, lines, priority='MEDIUM',
                            external_reference=None, customer_name=None,
                            channel=None, note=None, warehouse_code='MAIN',
                            source_warehouse_code=None, source_stock_bucket=None,
                            user=None):
    """
    Create a manual WMS pick wave (MANUAL_WEB or MANUAL_OTHER) without a Distribution Plan.

    lines: list of {'product_id': int, 'qty': int, 'sku': str, 'product_name': str}
           (already aggregated by the caller)

    source_stock_bucket: logical stock pool to pick from ('MAIN' or 'WEB').
      Defaults to 'WEB' for MANUAL_WEB, 'MAIN' otherwise.

    Physical locations are shared (MAIN warehouse). The bucket distinguishes which
    logical pool of inventory to consume.

    Returns (wave, total_requested, total_reserved)
    """
    if source_stock_bucket is None:
        source_stock_bucket = 'WEB' if wave_source == 'MANUAL_WEB' else 'MAIN'
    source_stock_bucket = source_stock_bucket.upper()
    if source_stock_bucket not in WMS_STOCK_BUCKETS:
        source_stock_bucket = 'MAIN'

    # Backward-compat: keep source_warehouse_code aligned
    if source_warehouse_code is None:
        source_warehouse_code = source_stock_bucket

    wh = db.session.query(WmsWarehouse).filter_by(code='MAIN').first()
    if not wh:
        raise ValueError("MAIN warehouse not found — run _ensure_wms_defaults first")

    demand_map = {line['product_id']: line['qty'] for line in lines}
    product_meta = {line['product_id']: line for line in lines}
    product_ids_needed = list(demand_map.keys())

    app.logger.debug(f"[WMS] manual wave create source={wave_source} bucket={source_stock_bucket} "
          f"lines={len(lines)}")

    all_locs = db.session.query(WmsLocation).filter_by(warehouse_id=wh.id).all()
    loc_type_map = {loc.id: loc.location_type or 'BULK' for loc in all_locs}
    loc_code_map = {loc.id: loc.location_code for loc in all_locs}
    loc_active_map = {loc.id: loc.is_active for loc in all_locs}
    loc_location_map = {loc.id: (loc.location or loc.rack or '') for loc in all_locs}
    loc_box_map = {loc.id: (loc.box_number or loc.pallet_position or '') for loc in all_locs}

    LOCATION_TYPE_PRIORITY = {'PICK': 1, 'BULK': 2}

    inv_rows = (
        db.session.query(WmsInventory)
        .filter(WmsInventory.stock_bucket == source_stock_bucket)
        .filter(WmsInventory.product_id.in_(product_ids_needed))
        .all()
    )
    app.logger.debug(f"[WMS] reserve bucket={source_stock_bucket} product_ids={len(product_ids_needed)} "
          f"inv_rows={len(inv_rows)}")

    inv_by_product = {}
    for inv in inv_rows:
        if not loc_active_map.get(inv.location_id, False):
            continue
        avail = max(0, (inv.on_hand_units or 0) - (inv.allocated_units or 0))
        if avail <= 0:
            continue
        inv_by_product.setdefault(inv.product_id, []).append(inv)

    for pid in inv_by_product:
        inv_by_product[pid].sort(key=lambda i: (
            LOCATION_TYPE_PRIORITY.get(loc_type_map.get(i.location_id, 'BULK'), 9),
            max(0, (i.on_hand_units or 0) - (i.allocated_units or 0)),
            loc_location_map.get(i.location_id, ''),
            loc_box_map.get(i.location_id, ''),
            loc_code_map.get(i.location_id, '')
        ))

    urgency = priority if priority in WMS_URGENCY_RANK else 'MEDIUM'
    wave = WmsPickWave(
        warehouse_code='MAIN',
        source_warehouse_code=source_warehouse_code,
        source_stock_bucket=source_stock_bucket,
        plan_id=None,
        wave_source=wave_source,
        external_reference=external_reference or None,
        customer_name=customer_name or None,
        channel=channel or None,
        priority=priority,
        urgency_level=urgency,
        priority_rank=WMS_URGENCY_RANK.get(urgency, 2),
        status='READY_TO_ASSIGN',
        total_lines=len(demand_map),
        total_units=sum(demand_map.values()),
        created_by_user_id=user.id if user else None
    )
    db.session.add(wave)
    db.session.flush()

    total_requested = 0
    total_reserved = 0
    has_shortage = False

    for pid, qty_needed in demand_map.items():
        meta = product_meta.get(pid, {})
        sku = meta.get('sku', f"PID-{pid}")
        product_name = meta.get('product_name', sku)
        total_requested += qty_needed
        qty_remaining = qty_needed
        task_reserved = 0
        reservations_for_task = []

        for inv in inv_by_product.get(pid, []):
            if qty_remaining <= 0:
                break
            avail = max(0, (inv.on_hand_units or 0) - (inv.allocated_units or 0))
            if avail <= 0:
                continue
            to_reserve = min(avail, qty_remaining)
            inv.allocated_units = min(inv.on_hand_units or 0, (inv.allocated_units or 0) + to_reserve)
            inv.updated_at = datetime.utcnow()
            qty_remaining -= to_reserve
            task_reserved += to_reserve
            loc_code = loc_code_map.get(inv.location_id, '')
            _loc_str = loc_location_map.get(inv.location_id, '')
            _box_str = loc_box_map.get(inv.location_id, '')
            app.logger.debug(f"[WMS] reserve sku={sku} bucket={source_stock_bucket} "
                             f"location={_loc_str} box={_box_str} code={loc_code} qty={to_reserve}")
            reservations_for_task.append({
                'location_id': inv.location_id,
                'location_code': loc_code,
                'qty_reserved': to_reserve,
                'stock_bucket': source_stock_bucket,
            })
            db.session.add(WmsInventoryEvent(
                event_type='PICK_RESERVE',
                ref_type='pick_wave',
                ref_id=str(wave.id),
                warehouse_id=wh.id,
                location_id=inv.location_id,
                product_id=pid,
                delta_units=0,
                delta_pallets=0,
                note=f"Reserva manual wave #{wave.id} ({wave_source}) bucket={source_stock_bucket}: {to_reserve} uds en {loc_code}"
            ))

        if task_reserved == 0 and qty_remaining > 0:
            print(f"[WMS] reserve WARNING: no WmsInventory rows found for sku={sku} bucket={source_stock_bucket} — check stock upload")

        total_reserved += task_reserved
        task_short = qty_remaining
        if task_short > 0:
            has_shortage = True

        task_status = 'OPEN' if task_short == 0 else 'SHORT'
        if task_short > 0 and task_reserved > 0:
            task_note = f'PARTIAL: reservado {task_reserved}/{qty_needed}'
        elif task_reserved == 0:
            task_note = 'NO_STOCK_AVAILABLE'
        else:
            task_note = None

        best_loc = reservations_for_task[0]['location_code'] if reservations_for_task else None
        task = WmsPickTask(
            wave_id=wave.id,
            product_id=pid,
            sku=sku,
            product_name=product_name,
            qty_requested=qty_needed,
            qty_picked=0,
            short_qty=task_short,
            status=task_status,
            location_hint=best_loc,
            note=task_note
        )
        db.session.add(task)
        db.session.flush()

        for r in reservations_for_task:
            db.session.add(WmsPickReservation(
                wave_id=wave.id,
                task_id=task.id,
                product_id=pid,
                location_id=r['location_id'],
                location_code=r['location_code'],
                stock_bucket=r.get('stock_bucket', source_stock_bucket),
                qty_reserved=r['qty_reserved'],
                qty_picked=0,
                status='OPEN',
                sequence_order=task.id,
            ))

        app.logger.debug(f"[WMS] reserve sku={sku} bucket={source_stock_bucket} "
                         f"required={qty_needed} reserved={task_reserved} short={task_short}")

    wave.status = 'NEEDS_REVIEW' if has_shortage else 'READY_TO_ASSIGN'
    db.session.flush()

    db.session.add(WmsInventoryEvent(
        event_type='WAVE_CREATED',
        ref_type='pick_wave',
        ref_id=str(wave.id),
        warehouse_id=wh.id,
        location_id=wh.id,
        product_id=product_ids_needed[0] if product_ids_needed else 0,
        delta_units=0,
        delta_pallets=0,
        note=f"Ola manual creada: {wave_source} bucket={source_stock_bucket} "
             f"ref={external_reference or ''} wave=#{wave.id} "
             f"requested={total_requested} reserved={total_reserved}"
    ))

    app.logger.info(f"[WMS] manual wave created: wave_id={wave.id} source={wave_source} "
          f"bucket={source_stock_bucket} requested={total_requested} "
          f"reserved={total_reserved} status={wave.status}")
    return wave, total_requested, total_reserved


def get_store_operational_stock_bulk(store_ids=None, product_ids=None, as_of_date=None, session=None):
    s = session or db.session
    if as_of_date is None:
        as_of_date = date.today()
    
    bl_date = _get_baseline_date('store', session=s)
    
    result = {}
    
    snap_q = s.query(StockSnapshot.product_id, StockSnapshot.store_id, StockSnapshot.quantity)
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
    
    event_q = (
        s.query(InventoryEvent.product_id, InventoryEvent.store_id, func.sum(InventoryEvent.qty_delta))
        .filter(InventoryEvent.store_id.isnot(None))
        .filter(InventoryEvent.event_date >= (bl_date or date.min))
        .filter(InventoryEvent.event_date <= as_of_date)
    )
    if product_ids is not None:
        event_q = event_q.filter(InventoryEvent.product_id.in_(product_ids))
    if store_ids is not None:
        event_q = event_q.filter(InventoryEvent.store_id.in_(store_ids))
    
    for pid, sid, delta in event_q.group_by(InventoryEvent.product_id, InventoryEvent.store_id).all():
        key = (sid, pid)
        result[key] = max(result.get(key, 0) + (delta or 0), 0)
    
    return result


# load_user, inject_globals, inject_sidebar_counts → blueprints/auth.py

# ------------------ Job Status Routes ------------------

@app.route('/jobs/<job_id>')
@login_required
def job_status_json(job_id):
    """Return job status as JSON for polling."""
    from flask import jsonify
    job = db.session.get(Job, job_id)
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    
    result_data = job.get_result() if job.status in ('done', 'error') else None
    
    result_title = None
    result_message = None
    traceback = None
    
    if job.status == 'done':
        job_titles = {
            'upload_stock_cd': 'Stock CD cargado',
            'upload_macro_sales': 'Ventas macro cargadas',
            'generate_distribution': 'Distribución generada',
            'upload_stock_store': 'Stock tiendas cargado'
        }
        result_title = job_titles.get(job.job_type, 'Proceso completado')
        
        if result_data:
            if job.job_type == 'upload_stock_cd':
                created = result_data.get('created', 0)
                updated = result_data.get('updated', 0)
                total_rows = result_data.get('total_rows', 0)
                result_message = f'{total_rows:,} filas leídas. {created:,} nuevos, {updated:,} actualizados.'
            elif job.job_type == 'upload_macro_sales':
                records = result_data.get('records_created', 0)
                total_rows = result_data.get('total_rows', 0)
                weeks = result_data.get('weeks', 0)
                result_message = f'{total_rows:,} filas procesadas en {weeks} semanas. {records:,} registros creados.'
            elif job.job_type == 'generate_distribution':
                run_id = result_data.get('run_id')
                result_message = f'Corrida #{run_id} creada con {result_data.get("total_predictions", 0):,} predicciones.'
            elif job.job_type == 'upload_stock_store':
                created = result_data.get('created', 0)
                updated = result_data.get('updated', 0)
                total_rows = result_data.get('total_rows', 0)
                result_message = f'{total_rows:,} filas procesadas. {created:,} nuevos, {updated:,} actualizados.'
            elif job.job_type == 'upload_sales':
                records = result_data.get('records_created', 0)
                total_rows = result_data.get('total_rows', 0)
                result_message = f'{total_rows:,} filas leídas. {records:,} registros de venta creados.'
            else:
                result_message = job.message or 'El proceso finalizó correctamente.'
        else:
            result_message = job.message or 'El proceso finalizó correctamente.'
    elif job.status == 'error':
        result_title = 'Error en el proceso'
        result_message = job.message or 'Ocurrió un error durante el procesamiento.'
        if result_data and isinstance(result_data, dict):
            traceback = result_data.get('traceback') or result_data.get('error_details')
    
    return jsonify({
        'id': job.id,
        'job_type': job.job_type,
        'status': job.status,
        'progress': job.progress,
        'message': job.message,
        'created_at': job.created_at.isoformat() if job.created_at else None,
        'updated_at': job.updated_at.isoformat() if job.updated_at else None,
        'result': result_data,
        'result_title': result_title,
        'result_message': result_message,
        'traceback': traceback
    })


@app.route('/jobs/<job_id>/view')
@login_required
def job_status_view(job_id):
    """Render job status page with auto-polling."""
    job = db.session.get(Job, job_id)
    if not job:
        flash('Trabajo no encontrado.', 'warning')
        return redirect(url_for('dashboard.dashboard'))
    
    job_type_labels = {
        'upload_stock_cd': 'Carga de Stock CD',
        'upload_sales': 'Carga de Ventas',
        'redistribution': 'Redistribución entre Tiendas'
    }
    
    redirect_urls = {
        'upload_stock_cd': url_for('uploads.upload_stock_cd'),
        'upload_sales': url_for('dashboard.dashboard'),
        'redistribution': url_for('rebalancing')
    }
    
    return render_template('job_status.html',
                           job=job,
                           job_label=job_type_labels.get(job.job_type, job.job_type),
                           redirect_url=redirect_urls.get(job.job_type, url_for('dashboard.dashboard')))


# ------------------ Simulation Mode Helpers ------------------
from flask import session

SIMULATION_EXPIRY_MINUTES = 30

def store_simulation_results(sim_type, results, kpis=None, cd_remaining=None, meta=None):
    """
    Store simulation results in Flask session.
    sim_type: 'distribution', 'forecast', 'rebalancing'
    """
    if 'simulations' not in session:
        session['simulations'] = {}
    
    session['simulations'][sim_type] = {
        'results': results,
        'kpis': kpis or {},
        'cd_remaining': cd_remaining or [],
        'meta': meta or {},
        'timestamp': datetime.utcnow().isoformat(),
        'user_id': current_user.id if current_user.is_authenticated else None
    }
    session.modified = True


def get_simulation_results(sim_type):
    """
    Retrieve simulation results from Flask session.
    Returns None if expired or not found.
    """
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
    """Clear simulation data from session."""
    if 'simulations' not in session:
        return
    
    if sim_type:
        session['simulations'].pop(sim_type, None)
    else:
        session['simulations'] = {}
    session.modified = True


def has_active_simulation(sim_type=None):
    """Check if there's an active simulation."""
    if sim_type:
        return get_simulation_results(sim_type) is not None
    return bool(session.get('simulations', {}))


# Predicción: promedio móvil 3 semanas por SKU-Tienda


def generate_predictions(
    mode: str = "sma3_min3",
    meta: dict | None = None,
    df: pd.DataFrame | None = None,
    sales_run_id: str | None = None,
    simulate: bool = False,
    include_held: bool = False
):
    from uuid import uuid4
    run_id = str(uuid4())
    
    meta = meta or {}
    
    if not simulate:
        prediction_run = Run(
            run_id=run_id,
            run_type='distribution',
            folio=meta.get("folio"),
            responsable=meta.get("responsable"),
            categoria=meta.get("categoria"),
            notes=meta.get("fecha_doc"),
            mode=mode,
            status='DRAFT'
        )
        db.session.add(prediction_run)
        db.session.flush()

    # 1) Origen de datos: df pasado o histórico completo
    # Try SalesWeeklyAgg (macro layer) first when no df is passed
    use_macro_layer = False
    held_skus_excluded = []
    if df is None:
        macro_count = db.session.query(func.count(SalesWeeklyAgg.id)).scalar() or 0
        if macro_count > 0:
            use_macro_layer = True
            product_map = {}
            for p in Product.query.all():
                if p.is_on_hold and not include_held:
                    held_skus_excluded.append(p.sku)
                    continue
                product_map[p.id] = p.sku
            store_map = {s.id: s.name for s in Store.query.all()}
            
            agg_rows = SalesWeeklyAgg.query.all()
            data = [{
                'sku': product_map.get(r.product_id, ''),
                'store': store_map.get(r.store_id, ''),
                'quantity': r.units,
                'week_start': pd.to_datetime(r.week_start)
            } for r in agg_rows if product_map.get(r.product_id) and store_map.get(r.store_id)]
            if data:
                df = pd.DataFrame(data)
                df['date'] = df['week_start']
            else:
                use_macro_layer = False
        
        if not use_macro_layer:
            rows = DistributionRecord.query.all()
            if not rows:
                db.session.commit()
                return run_id, 0, 0, 0, 0
            held_skus_set = set(p.sku for p in Product.query.filter_by(is_on_hold=True).all()) if not include_held else set()
            data = [{
                'sku': r.product.sku,
                'store': r.store.name,
                'quantity': r.quantity,
                'date': pd.to_datetime(r.event_date)
            } for r in rows if r.product.sku not in held_skus_set]
            held_skus_excluded.extend(list(held_skus_set))
            df = pd.DataFrame(data)
    else:
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])
        if not include_held:
            held_skus_set = set(p.sku for p in Product.query.filter_by(is_on_hold=True).all())
            if held_skus_set:
                df_original_len = len(df)
                df = df[~df['sku'].astype(str).str.strip().isin(held_skus_set)]
                if len(df) < df_original_len:
                    held_skus_excluded.extend(list(held_skus_set))

    if held_skus_excluded:
        log_audit(
            action='distribution.held_skus_excluded',
            status='success',
            message=f'Excluded {len(held_skus_excluded)} held SKUs from distribution',
            run_id=run_id,
            metadata={'excluded_skus': held_skus_excluded[:50], 'count': len(held_skus_excluded)}
        )

    # Normalizar columnas clave (alineado con /upload)
    df['sku'] = df['sku'].astype(str).str.strip()
    df['store'] = df['store'].astype(str).str.strip()
    df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(0).astype(int)

    # Normalizar semana (lunes como inicio)
    df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.weekday, unit='D')

    # 2) Parámetros según modo seleccionado
    if mode == "sma3_min3":
        win = 3
        min_weeks = 3
        use_stock = True
        model_tag = "Promedio móvil 3 semanas (ajustado por stock)"
    elif mode == "sma2_min2":
        win = 2
        min_weeks = 2
        use_stock = True
        model_tag = "Promedio móvil 2 semanas (ajustado por stock)"
    elif mode == "sma1_no_min":
        win = 1
        min_weeks = 1   # mínimo 1 semana
        use_stock = True
        model_tag = "Última semana (mínimo 1 semana)"
    elif mode == "sma3_ignore_stock":
        win = 3
        min_weeks = 3
        use_stock = False
        model_tag = "Promedio móvil 3 semanas (sin ajuste de stock)"
    else:
        win = 3
        min_weeks = 3
        use_stock = True
        model_tag = "Promedio móvil 3 semanas (ajustado por stock)"

    # 2.b) Aplicar metadata al nombre del modelo
    if meta:
        extra_bits = []
        if meta.get("folio"):
            extra_bits.append(f"Folio: {meta['folio']}")
        if meta.get("responsable"):
            extra_bits.append(f"Resp: {meta['responsable']}")
        if meta.get("categoria"):
            extra_bits.append(f"Cat: {meta['categoria']}")
        if meta.get("fecha_doc"):
            extra_bits.append(f"Fecha doc: {meta['fecha_doc']}")
        if extra_bits:
            model_tag = f"{model_tag} — " + " | ".join(extra_bits)

    # 3) Load operational stock (snapshot + event deltas)
    active_store_stock_date = db.session.query(db.func.max(StockSnapshot.as_of_date)).scalar()
    active_cd_stock_date = db.session.query(db.func.max(StockCD.as_of_date)).scalar()
    
    store_stock_bulk = get_store_operational_stock_bulk()
    store_stock_lookup = {(pid, sid): qty for (sid, pid), qty in store_stock_bulk.items()}
    
    cd_stock_lookup = get_cd_stock_map()
    SKU_NORM_DEBUG = os.environ.get('SKU_NORM_DEBUG', '').lower() in ('1', 'true', 'yes')
    if SKU_NORM_DEBUG:
        app.logger.info(f"[SKU_NORM_DEBUG] CD stock map size: {len(cd_stock_lookup)} products")
        for pid, qty in list(cd_stock_lookup.items())[:5]:
            p = Product.query.get(pid)
            app.logger.info(f"[SKU_NORM_DEBUG] Sample CD: sku={p.sku if p else '?'} pid={pid} qty={qty}")
    
    # Pre-compute category sales rates per store (for BACKOFF_STOCKOUT tie-breaking)
    cat_store_sales_rate = {}
    product_category_map_legacy = {}
    all_products = Product.query.all()
    for p in all_products:
        product_category_map_legacy[p.id] = p.category
    categories_in_scope = set(c for c in product_category_map_legacy.values() if c)
    
    if categories_in_scope:
        from datetime import timedelta
        cutoff_date = get_analysis_end_date() - timedelta(weeks=12)
        cat_agg = (
            db.session.query(
                SalesWeeklyAgg.category,
                SalesWeeklyAgg.store_id,
                func.sum(SalesWeeklyAgg.units).label('total_units'),
                func.count(func.distinct(SalesWeeklyAgg.week_start)).label('weeks_count')
            )
            .filter(
                SalesWeeklyAgg.category.in_(categories_in_scope),
                SalesWeeklyAgg.week_start >= cutoff_date
            )
            .group_by(SalesWeeklyAgg.category, SalesWeeklyAgg.store_id)
            .all()
        )
        for cat, store_id, total_units, weeks_count in cat_agg:
            if weeks_count > 0:
                cat_store_sales_rate[(cat, store_id)] = total_units / max(weeks_count, 1)
    
    # 3b) Generar sugerencias base por SKU–Tienda
    raw_preds = []

    for (sku, store), gdf in df.groupby(['sku', 'store']):
        weekly = (
            gdf.groupby('week_start', as_index=False)['quantity']
             .sum()
             .sort_values('week_start')
        )

        # Exigir mínimo de semanas (blindado a >=1)
        effective_min_weeks = max(min_weeks, 1)
        if weekly.shape[0] < effective_min_weeks:
            continue

        # Get last N weeks for SMA calculation (primary window)
        last_weeks = weekly.tail(win)
        primary_units_sum = float(last_weeks['quantity'].sum())
        primary_weekly_rate = float(last_weeks['quantity'].mean())
        
        # Debug: capture individual week values (w0 = most recent, w1 = previous)
        week_values = last_weeks['quantity'].tolist()
        w0_units = week_values[-1] if len(week_values) >= 1 else 0
        w1_units = week_values[-2] if len(week_values) >= 2 else 0

        # Normalizar claves para buscar en BD
        sku_key = str(sku).strip()
        store_key = str(store).strip()

        # Buscar producto y tienda; si no existen, saltar
        product = Product.query.filter_by(sku=sku_key).first()
        if not product:
            continue

        store_ent = Store.query.filter_by(name=store_key).first()
        if not store_ent:
            continue

        # Ajuste por stock tienda using pre-loaded lookup (consistent date)
        if use_stock:
            stock_qty = store_stock_lookup.get((product.id, store_ent.id), 0)
        else:
            stock_qty = 0
        
        # Get CD stock for this product
        cd_qty = cd_stock_lookup.get(product.id, 0)

        # --- Stockout-aware backoff logic ---
        # If primary window has 0 sales, store is stocked out, but has proven demand in fallback window
        FALLBACK_WINDOW_WEEKS = 12
        fallback_weekly_rate = 0.0
        fallback_units_sum = 0.0
        weekly_rate_used = primary_weekly_rate
        backoff_applied = False
        
        if primary_units_sum == 0 and stock_qty == 0:
            # Compute fallback window rate (last 12 weeks)
            fallback_weeks = weekly.tail(FALLBACK_WINDOW_WEEKS)
            fallback_units_sum = float(fallback_weeks['quantity'].sum())
            if fallback_units_sum > 0:
                fallback_weekly_rate = fallback_units_sum / min(len(fallback_weeks), FALLBACK_WINDOW_WEEKS)
                weekly_rate_used = fallback_weekly_rate
                backoff_applied = True
        
        base_mean = weekly_rate_used

        suggested_before_caps = max(int(round(base_mean)) - stock_qty, 0)
        
        # Determine reason code
        if backoff_applied:
            reason_code = "BACKOFF_STOCKOUT"
        elif cd_qty == 0:
            reason_code = "CD_ZERO"
        elif stock_qty >= base_mean and suggested_before_caps == 0:
            reason_code = "STOCK_COVERS"
        elif base_mean == 0:
            reason_code = "NO_SALES_IN_WINDOW"
        elif suggested_before_caps == 0:
            reason_code = "STOCK_COVERS"
        else:
            reason_code = "OK"

        # Prioritization metrics for deterministic allocation order
        need_units = suggested_before_caps  # Primary: cover stockouts first
        sku_sales_rate_store = round(weekly_rate_used, 4)  # Secondary: higher SKU sellers first
        
        # Category rate for BACKOFF_STOCKOUT tie-breaking only
        product_category = product_category_map_legacy.get(product.id)
        cat_sales_rate_store = 0.0
        if product_category:
            cat_sales_rate_store = round(cat_store_sales_rate.get((product_category, store_ent.id), 0.0), 4)
        
        raw_preds.append({
            "sku": sku_key,
            "store": store_key,
            "product_id": product.id,
            "store_id": store_ent.id,
            "suggested": suggested_before_caps,
            "model_name": model_tag,
            "w0_units": int(w0_units),
            "w1_units": int(w1_units),
            "sma_mean": round(base_mean, 2),
            "stock_store_used": int(stock_qty),
            "cd_stock_used": int(cd_qty),
            "suggested_before_caps": suggested_before_caps,
            "reason_code": reason_code,
            "primary_units_sum": int(primary_units_sum),
            "weekly_rate_primary": round(primary_weekly_rate, 2),
            "weekly_rate_used": round(weekly_rate_used, 2),
            "fallback_units_sum": int(fallback_units_sum),
            "backoff_applied": backoff_applied,
            "need_units": need_units,
            "sku_sales_rate_store": sku_sales_rate_store,
            "cat_sales_rate_store": cat_sales_rate_store,
        })

    # 4) Aplicar límite por stock CD (priorizar tiendas con más demanda)
    # Reuse cd_stock_lookup and active_cd_stock_date from step 3
    cd_stock = cd_stock_lookup
    as_of_date = active_cd_stock_date
    app.logger.debug(f"[DISTRIBUTION] as_of_date={as_of_date}")

    per_product = defaultdict(list)
    for r in raw_preds:
        per_product[r["product_id"]].append(r)

    final_preds = []

    # Deterministic prioritization sort key function
    def prioritization_sort_key(x):
        """
        Sorting policy (must be exact):
        1) need_units DESC (primary - cover stockouts first)
        2) sku_sales_rate_store DESC (secondary - higher SKU sellers first)
        3) cat_sales_rate_store DESC (tertiary, only when reason_code == BACKOFF_STOCKOUT)
        4) store_name ASC (final stable tie-break)
        """
        need = x.get("need_units", 0)
        sku_rate = x.get("sku_sales_rate_store", 0)
        # Category rate only used as tie-breaker when BACKOFF_STOCKOUT
        cat_rate = x.get("cat_sales_rate_store", 0) if x.get("reason_code") == "BACKOFF_STOCKOUT" else 0
        store_name = x.get("store", "")
        # Return tuple: negative for DESC, positive for ASC
        return (-need, -sku_rate, -cat_rate, store_name)

    for product_id, items in per_product.items():
        # Apply deterministic prioritization sort
        items.sort(key=prioritization_sort_key)
        
        # Assign allocation rank after sorting
        for rank, it in enumerate(items, start=1):
            it["alloc_rank"] = rank

        available = cd_stock.get(product_id, None)
        if available is None:
            # Sin stock CD cargado → dejar lo sugerido tal cual (unknown CD)
            for it in items:
                if it["reason_code"] == "OK" and it["suggested"] > 0:
                    it["reason_code"] = "CD_UNKNOWN"
                it["suggested_final"] = it["suggested"]
            final_preds.extend(items)
            continue
        
        # Track original CD for this product
        original_cd = available

        for idx, it in enumerate(items):
            want = it["suggested"]
            give = min(want, max(available, 0))
            it["suggested_final"] = give
            it["suggested"] = give
            available -= give
            
            # Update reason_code based on CD allocation
            if want > 0 and give == 0 and original_cd == 0:
                it["reason_code"] = "CD_ZERO"
            elif want > 0 and give == 0:
                it["reason_code"] = "CD_EXHAUSTED"
            elif want > 0 and give < want:
                it["reason_code"] = "CD_PARTIAL"
            
            final_preds.append(it)

            if available <= 0:
                # Lo que queda en la lista se queda en 0
                for it2 in items[idx+1:]:
                    it2["suggested_final"] = 0
                    it2["suggested"] = 0
                    if it2.get("suggested_before_caps", 0) > 0:
                        it2["reason_code"] = "CD_EXHAUSTED"
                    final_preds.append(it2)
                break

    # 4b) Stock-out Replenishment Layer (BREAK_REPLENISH)
    existing_predicted_keys = {
        (it["product_id"], it["store_id"])
        for it in final_preds
        if it["suggested"] > 0
    }
    
    base_assigned_by_product = defaultdict(int)
    for it in final_preds:
        base_assigned_by_product[it["product_id"]] += int(it["suggested"])
    
    cd_remaining_after_base = {}
    for product_id in cd_stock:
        original = cd_stock[product_id]
        assigned = base_assigned_by_product.get(product_id, 0)
        cd_remaining_after_base[product_id] = max(original - assigned, 0)
    
    today = date.today()
    recent_cutoff = today - timedelta(days=STOCKOUT_RECENT_WEEKS * 7)
    hist_cutoff = today - timedelta(days=STOCKOUT_HIST_WEEKS * 7)
    
    # Reuse active_store_stock_date from step 3
    latest_stock_date = active_store_stock_date
    
    stockout_candidates = []
    
    if latest_stock_date and as_of_date:
        # Reuse store_stock_lookup from step 3
        store_stock_map = store_stock_lookup
        
        recent_sales_map = defaultdict(int)
        recent_q = (
            db.session.query(
                DistributionRecord.product_id,
                DistributionRecord.store_id,
                db.func.sum(DistributionRecord.quantity)
            )
            .filter(DistributionRecord.event_date >= recent_cutoff)
            .group_by(DistributionRecord.product_id, DistributionRecord.store_id)
            .all()
        )
        for pid, sid, qty in recent_q:
            recent_sales_map[(pid, sid)] = qty or 0
        
        week_expr = db.func.strftime('%Y-%W', DistributionRecord.event_date)
        hist_sales_q = (
            db.session.query(
                DistributionRecord.product_id,
                DistributionRecord.store_id,
                week_expr.label('week'),
                db.func.sum(DistributionRecord.quantity).label('weekly_qty')
            )
            .filter(DistributionRecord.event_date >= hist_cutoff)
            .filter(DistributionRecord.event_date < recent_cutoff)
            .group_by(DistributionRecord.product_id, DistributionRecord.store_id, week_expr)
            .all()
        )
        
        hist_weekly = defaultdict(list)
        for pid, sid, week, qty in hist_sales_q:
            hist_weekly[(pid, sid)].append(qty or 0)
        
        all_sku_store_pairs = set(store_stock_map.keys()) | set(hist_weekly.keys())
        
        product_lookup = {p.id: (p.sku, p.name) for p in Product.query.all()}
        store_lookup = {s.id: s.name for s in Store.query.all()}
        
        for (pid, sid) in all_sku_store_pairs:
            if (pid, sid) in existing_predicted_keys:
                continue
            
            store_stock = store_stock_map.get((pid, sid), 0)
            if store_stock > 0:
                continue
            
            recent_sales = recent_sales_map.get((pid, sid), 0)
            if recent_sales > 0:
                continue
            
            hist_weeks_list = hist_weekly.get((pid, sid), [])
            hist_total = sum(hist_weeks_list)
            if hist_total <= 0:
                continue
            
            cd_avail_for_replen = cd_remaining_after_base.get(pid, 0)
            if cd_avail_for_replen <= 0:
                continue
            
            hist_avg = hist_total / max(len(hist_weeks_list), 1)
            replen_qty = max(1, min(int(round(hist_avg * STOCKOUT_TARGET_WOC)), STOCKOUT_MAX_QTY))
            
            sku_info = product_lookup.get(pid, ('', ''))
            store_name = store_lookup.get(sid, '')
            
            stockout_candidates.append({
                "sku": sku_info[0],
                "store": store_name,
                "product_id": pid,
                "store_id": sid,
                "suggested": replen_qty,
                "hist_avg": hist_avg,
                "model_name": model_tag + " | BREAK_REPLENISH",
            })
        
        stockout_candidates.sort(key=lambda x: x["hist_avg"], reverse=True)
        
        replenish_per_product = defaultdict(list)
        for cand in stockout_candidates:
            replenish_per_product[cand["product_id"]].append(cand)
        
        replenish_added = 0
        cd_constrained = 0
        
        for product_id, cands in replenish_per_product.items():
            remaining_cd = cd_remaining_after_base.get(product_id, 0)
            
            if remaining_cd <= 0:
                for c in cands:
                    c["suggested"] = 0
                    final_preds.append(c)
                cd_constrained += len(cands)
                continue
            
            for c in cands:
                want = c["suggested"]
                give = min(want, remaining_cd)
                c["suggested"] = give
                remaining_cd -= give
                final_preds.append(c)
                
                if give > 0:
                    replenish_added += 1
                if give < want:
                    cd_constrained += 1
            
            cd_remaining_after_base[product_id] = remaining_cd
        
        if STOCKOUT_DEBUG:
            print(f"[STOCKOUT] Candidates found: {len(stockout_candidates)}")
            print(f"[STOCKOUT] Replenishment predictions added: {replenish_added}")
            print(f"[STOCKOUT] CD constrained count: {cd_constrained}")

    # 4c) Category-based Cold Start for New SKUs
    cold_start_added = 0
    cold_start_cd_allocated = 0
    
    COLD_START_MIN_FILL = 2
    COLD_START_TARGET_WOC = 1.0
    COLD_START_TOP_STORES = 20
    COLD_START_WINDOW_WEEKS = 12
    
    macro_data_available = db.session.query(func.count(SalesWeeklyAgg.id)).scalar() or 0
    
    if macro_data_available > 0:
        skus_in_df = set(df['sku'].unique()) if df is not None and 'sku' in df.columns else set()
        existing_pred_skus = {it['sku'] for it in final_preds if it.get('suggested', 0) > 0}
        
        products_with_category = (
            Product.query
            .filter(Product.category.isnot(None))
            .filter(Product.category != '')
            .all()
        )
        
        cold_start_end_legacy = get_analysis_end_date()
        cold_start_window = cold_start_end_legacy - timedelta(weeks=COLD_START_WINDOW_WEEKS)
        
        category_store_rates = defaultdict(lambda: defaultdict(float))
        cat_agg_query = (
            db.session.query(
                SalesWeeklyAgg.category,
                SalesWeeklyAgg.store_id,
                func.sum(SalesWeeklyAgg.units).label('total_units'),
                func.count(func.distinct(SalesWeeklyAgg.week_start)).label('weeks')
            )
            .filter(SalesWeeklyAgg.week_start >= cold_start_window)
            .filter(SalesWeeklyAgg.category.isnot(None))
            .group_by(SalesWeeklyAgg.category, SalesWeeklyAgg.store_id)
            .all()
        )
        
        for cat, store_id, total_units, weeks in cat_agg_query:
            if weeks > 0:
                category_store_rates[cat][store_id] = (total_units or 0) / weeks
        
        store_lookup = {s.id: s.name for s in Store.query.all()}
        store_id_by_name = {s.name: s.id for s in Store.query.all()}
        
        # Reuse store_stock_lookup from step 3 for cold start
        cold_start_stock_map = store_stock_lookup
        
        cold_start_candidates = []
        
        for prod in products_with_category:
            if prod.sku in existing_pred_skus:
                continue
            
            if prod.sku in skus_in_df:
                continue
            
            category = prod.category
            if category not in category_store_rates:
                continue
            
            store_rates = category_store_rates[category]
            if not store_rates:
                continue
            
            sorted_stores = sorted(store_rates.items(), key=lambda x: x[1], reverse=True)
            eligible_stores = sorted_stores[:COLD_START_TOP_STORES]
            
            for store_id, cat_sales_rate in eligible_stores:
                if cat_sales_rate <= 0:
                    continue
                
                current_stock = cold_start_stock_map.get((prod.id, store_id), 0)
                
                need_units = max(int(math.ceil(COLD_START_TARGET_WOC * cat_sales_rate)), COLD_START_MIN_FILL)
                suggested = max(need_units - current_stock, 0)
                
                if suggested > 0:
                    cold_start_candidates.append({
                        "sku": prod.sku,
                        "store": store_lookup.get(store_id, ''),
                        "product_id": prod.id,
                        "store_id": store_id,
                        "suggested": suggested,
                        "model_name": f"COLD_START_CATEGORY ({category})",
                        "category": category,
                        "cat_sales_rate": cat_sales_rate
                    })
        
        cold_start_candidates.sort(key=lambda x: x['cat_sales_rate'], reverse=True)
        
        cold_start_per_product = defaultdict(list)
        for cand in cold_start_candidates:
            cold_start_per_product[cand["product_id"]].append(cand)
        
        for product_id, cands in cold_start_per_product.items():
            remaining_cd = cd_remaining_after_base.get(product_id, 0)
            
            if remaining_cd <= 0:
                continue
            
            for c in cands:
                want = c["suggested"]
                give = min(want, remaining_cd)
                if give > 0:
                    c["suggested"] = give
                    remaining_cd -= give
                    final_preds.append(c)
                    cold_start_added += 1
                    cold_start_cd_allocated += give
                
                if remaining_cd <= 0:
                    break
            
            cd_remaining_after_base[product_id] = remaining_cd

    # 5) Guardar predicciones y registrar asignaciones
    target_week = next_monday()
    preds_bulk = []
    assigned_by_product = defaultdict(int)

    for it in final_preds:
        assigned_qty = int(it["suggested"])
        assigned_by_product[it["product_id"]] += assigned_qty

    if simulate:
        sim_results = []
        product_cache = {p.id: p for p in Product.query.all()}
        store_cache = {s.id: s for s in Store.query.all()}
        
        for it in final_preds:
            prod = product_cache.get(it["product_id"])
            store_obj = store_cache.get(it["store_id"])
            sim_results.append({
                'sku': it['sku'],
                'product_name': prod.name if prod else '',
                'store': it['store'],
                'quantity': int(it['suggested']),
                'model_name': it.get('model_name', ''),
                'target_week': target_week.isoformat()
            })
        
        cd_remaining = []
        if as_of_date:
            for cd_row in cd_stock_rows:
                assigned = assigned_by_product.get(cd_row.product_id, 0)
                remaining = max(cd_row.quantity - assigned, 0)
                prod = product_cache.get(cd_row.product_id)
                cd_remaining.append({
                    'sku': prod.sku if prod else '',
                    'product_name': prod.name if prod else '',
                    'original': cd_row.quantity,
                    'assigned': assigned,
                    'remaining': remaining
                })
        
        kpis = {
            'total_units': sum(r['quantity'] for r in sim_results),
            'num_skus': len(set(r['sku'] for r in sim_results)),
            'num_stores': len(set(r['store'] for r in sim_results)),
            'num_predictions': len(sim_results)
        }
        
        return run_id, len(final_preds), sim_results, cd_remaining, kpis

    for it in final_preds:
        assigned_qty = int(it["suggested"])
        
        debug_data = {
            'w0_units': it.get('w0_units'),
            'w1_units': it.get('w1_units'),
            'sma_mean': it.get('sma_mean'),
            'stock_store_used': it.get('stock_store_used'),
            'cd_stock_used': it.get('cd_stock_used'),
            'suggested_before_caps': it.get('suggested_before_caps'),
            'suggested_final': it.get('suggested_final', assigned_qty),
            'reason_code': it.get('reason_code', 'OK'),
        }
        debug_json_str = json.dumps(debug_data)

        existing = Prediction.query.filter_by(
            product_id=it["product_id"],
            store_id=it["store_id"],
            target_period_start=target_week,
            run_id=run_id
        ).first()

        if existing:
            existing.quantity = assigned_qty
            existing.model_name = it["model_name"]
            existing.debug_json = debug_json_str
        else:
            preds_bulk.append(Prediction(
                product_id=it["product_id"],
                store_id=it["store_id"],
                target_period_start=target_week,
                quantity=assigned_qty,
                model_name=it["model_name"],
                run_id=run_id,
                debug_json=debug_json_str
            ))

    if preds_bulk:
        db.session.add_all(preds_bulk)

    # 6) Reserva de stock CD como evento de ledger (reversible) — ver nota en
    # generate_predictions_from_macro / distribution.reject_run.
    for product_id, assigned_total in assigned_by_product.items():
        if assigned_total <= 0:
            continue
        db.session.add(InventoryEvent(
            event_type='DISTRIBUTION_RESERVED',
            event_date=date.today(),
            product_id=product_id,
            store_id=None,
            qty_delta=-assigned_total,
            ref_type='prediction_run',
            ref_id=run_id,
            note=f'Reserva CD por corrida {run_id[:8]}',
            created_by_user_id=None,
        ))

    prediction_run.status = 'completed'
    prediction_run.predictions_count = len(final_preds)

    db.session.commit()

    try:
        g.latest_run_id = run_id
    except Exception:
        pass

    return run_id, len(final_preds), None, None, None


def generate_predictions_from_macro(
    scope_skus: list,
    mode: str = "sma3_min3",
    meta: dict | None = None,
    user_id: int | None = None,
    include_held: bool = False,
    included_store_ids: set | None = None,
    exhaust_cd_stock: bool = False,
):
    """
    Generate distribution predictions from SalesWeeklyAgg (macro layer)
    constrained to the specified scope_skus only.

    CRITICAL: This function NEVER uses macro sales as the SKU universe.
    It ONLY generates predictions for SKUs in scope_skus.

    `included_store_ids` (optional): when provided, only Prediction rows for
    those store ids are persisted. Category weights are still computed across
    all stores for math integrity.
    """
    from uuid import uuid4
    
    if not scope_skus:
        raise ValueError("scope_skus cannot be empty - no distribution will be generated")
    
    run_id = str(uuid4())
    meta = meta or {}
    
    prediction_run = Run(
        run_id=run_id,
        run_type='distribution',
        user_id=user_id,
        folio=meta.get("folio"),
        responsable=meta.get("responsable"),
        categoria=meta.get("categoria"),
        notes=meta.get("fecha_doc"),
        mode=mode,
        status='DRAFT',
        exhaust_cd_stock=exhaust_cd_stock,
    )
    db.session.add(prediction_run)
    db.session.flush()
    
    # weeks_target: horizon for target units calculation
    # SMA1 -> 1 week, SMA2 -> 2 weeks, SMA3 -> 2 weeks (conservative default)
    if mode == "sma3_min3":
        win = 3
        min_weeks = 3
        weeks_target = 2
        use_stock = True
        model_tag = "Promedio móvil 3 semanas (macro)"
    elif mode == "sma2_min2":
        win = 2
        min_weeks = 2
        weeks_target = 2
        use_stock = True
        model_tag = "Promedio móvil 2 semanas (macro)"
    elif mode == "sma1_no_min":
        win = 1
        min_weeks = 1
        weeks_target = 1
        use_stock = True
        model_tag = "Última semana (macro)"
    elif mode == "sma3_ignore_stock":
        win = 3
        min_weeks = 3
        weeks_target = 2
        use_stock = False
        model_tag = "Promedio móvil 3 semanas sin ajuste (macro)"
    else:
        win = 3
        min_weeks = 3
        weeks_target = 2
        use_stock = True
        model_tag = "Promedio móvil 3 semanas (macro)"
    
    if meta:
        extra_bits = []
        if meta.get("folio"):
            extra_bits.append(f"Folio: {meta['folio']}")
        if meta.get("responsable"):
            extra_bits.append(f"Resp: {meta['responsable']}")
        if meta.get("categoria"):
            extra_bits.append(f"Cat: {meta['categoria']}")
        if meta.get("fecha_doc"):
            extra_bits.append(f"Fecha doc: {meta['fecha_doc']}")
        if extra_bits:
            model_tag = f"{model_tag} — " + " | ".join(extra_bits)
    
    scope_skus_set = set(str(s).strip() for s in scope_skus)
    
    if not scope_skus_set:
        db.session.rollback()
        raise ValueError("ABORT: Distribution request file contains no SKUs. Scope cannot be empty.")
    
    MAX_WOC_CAP = 2.0
    # Con exhaust_cd_stock el objetivo es agotar el saldo: no aplicar límite por tienda
    MAX_UNITS_PER_STORE_EVENT = 999999 if exhaust_cd_stock else 10
    TOTAL_UNITS_KILL_SWITCH = 50000
    MIN_TOP10_ALLOC = 1
    TOP10_RANK_CUTOFF = 10
    
    # Targeted debug logging - only for specific SKU-store if env vars set
    DEBUG_SKU = os.environ.get('DEBUG_SKU', '').strip()
    DEBUG_STORE = os.environ.get('DEBUG_STORE', '').strip()
    debug_target_active = bool(DEBUG_SKU and DEBUG_STORE)
    if debug_target_active:
        print(f"[DISTRIBUTION DEBUG] Targeted debug active for SKU={DEBUG_SKU}, Store={DEBUG_STORE}")
    
    product_map = {}
    held_skus_excluded = []
    for sku in scope_skus_set:
        prod = Product.query.filter_by(sku=sku).first()
        if prod:
            if prod.is_on_hold and not include_held:
                held_skus_excluded.append(sku)
                continue
            product_map[sku] = prod
    
    if held_skus_excluded:
        log_audit(
            action='distribution.held_skus_excluded',
            status='success',
            message=f'Excluded {len(held_skus_excluded)} held SKUs from distribution: {", ".join(held_skus_excluded[:10])}{"..." if len(held_skus_excluded) > 10 else ""}',
            run_id=run_id,
            metadata={'excluded_skus': held_skus_excluded, 'count': len(held_skus_excluded)}
        )
    
    if not product_map:
        db.session.commit()
        return run_id, 0, 0
    
    product_ids = [p.id for p in product_map.values()]
    store_map = {s.id: s.name for s in Store.query.all()}
    store_id_map = {s.name: s.id for s in Store.query.all()}
    
    agg_rows = (
        SalesWeeklyAgg.query
        .filter(SalesWeeklyAgg.product_id.in_(product_ids))
        .all()
    )
    
    sku_by_pid = {p.id: p.sku for p in product_map.values()}
    
    data = []
    for r in agg_rows:
        sku_val = sku_by_pid.get(r.product_id)
        store_name = store_map.get(r.store_id)
        if sku_val and store_name:
            data.append({
                'sku': sku_val,
                'store': store_name,
                'product_id': r.product_id,
                'store_id': r.store_id,
                'quantity': r.units,
                'week_start': r.week_start
            })
    
    raw_preds = []
    skus_with_sales_estimation = set()
    
    from datetime import timedelta as _td
    analysis_end = get_analysis_end_date()
    macro_window_cutoff = analysis_end - _td(weeks=max(win, 3) * 2)
    skus_with_any_macro = set()
    for r in agg_rows:
        if r.week_start and r.week_start >= macro_window_cutoff:
            s = sku_by_pid.get(r.product_id)
            if s:
                skus_with_any_macro.add(s)
    
    product_category_map = {p.id: p.category for p in product_map.values()}
    categories_in_scope = set(c for c in product_category_map.values() if c)

    CAT_WEIGHT_WINDOW_WEEKS = 12
    CAT_WEIGHT_ALPHA = 1.0
    CAT_WEIGHT_MIN_EPSILON = 0.002
    COLD_START_LAUNCH_FACTOR = 0.20
    COLD_START_NEW_SKU_SHARE = 0.03
    COLD_START_ABSOLUTE_CAP = 50

    cat_store_sales_rate = {}
    cat_store_weights = {}
    cat_total_units = {}
    cat_weekly_mean = {}
    cat_store_units_raw = defaultdict(lambda: defaultdict(float))

    if categories_in_scope:
        from datetime import timedelta
        cutoff_date = get_analysis_end_date() - timedelta(weeks=CAT_WEIGHT_WINDOW_WEEKS)
        cat_agg = (
            db.session.query(
                SalesWeeklyAgg.category,
                SalesWeeklyAgg.store_id,
                func.sum(SalesWeeklyAgg.units).label('total_units'),
                func.count(func.distinct(SalesWeeklyAgg.week_start)).label('weeks_count')
            )
            .filter(
                SalesWeeklyAgg.category.in_(categories_in_scope),
                SalesWeeklyAgg.week_start >= cutoff_date
            )
            .group_by(SalesWeeklyAgg.category, SalesWeeklyAgg.store_id)
            .all()
        )

        for cat, store_id, total_units, weeks_count in cat_agg:
            units_val = total_units or 0
            cat_store_units_raw[cat][store_id] = units_val
            if weeks_count and weeks_count > 0:
                cat_store_sales_rate[(cat, store_id)] = units_val / max(weeks_count, 1)

        all_store_ids = list(store_map.keys())
        num_stores = len(all_store_ids)

        for cat, store_units in cat_store_units_raw.items():
            total = sum(store_units.values())
            cat_total_units[cat] = total
            total_weeks_for_cat = CAT_WEIGHT_WINDOW_WEEKS
            cat_weekly_mean[cat] = total / total_weeks_for_cat if total_weeks_for_cat > 0 else 0

            denominator = total + CAT_WEIGHT_ALPHA * num_stores
            weights = {}
            for sid in all_store_ids:
                raw_units = store_units.get(sid, 0)
                w = (raw_units + CAT_WEIGHT_ALPHA) / denominator if denominator > 0 else 0
                w = max(w, CAT_WEIGHT_MIN_EPSILON)
                weights[sid] = w
            w_sum = sum(weights.values())
            if w_sum > 0:
                weights = {sid: wv / w_sum for sid, wv in weights.items()}
            cat_store_weights[cat] = weights

    # Stock operacional de tienda (ledger: snapshot + InventoryEvent), calculado una
    # sola vez en bulk y reutilizado en el loop principal (antes: una query por fila).
    store_stock_bulk = get_store_operational_stock_bulk()
    store_stock_lookup = {(pid, sid): qty for (sid, pid), qty in store_stock_bulk.items()}

    if data:
        df = pd.DataFrame(data)
        df['week_start'] = pd.to_datetime(df['week_start'])
        
        for (sku, store), gdf in df.groupby(['sku', 'store']):
            weekly = (
                gdf.groupby('week_start', as_index=False)['quantity']
                .sum()
                .sort_values('week_start')
            )
            
            effective_min_weeks = max(min_weeks, 1)
            if weekly.shape[0] < effective_min_weeks:
                continue
            
            # Get last N weeks for SMA calculation (primary window)
            last_weeks = weekly.tail(win)
            primary_units_sum = float(last_weeks['quantity'].sum())
            primary_weekly_rate = float(last_weeks['quantity'].mean())
            
            sku_key = str(sku).strip()
            store_key = str(store).strip()
            
            product = product_map.get(sku_key)
            if not product:
                continue
            
            store_id = store_id_map.get(store_key)
            if not store_id:
                continue
            
            if use_stock:
                stock_qty = store_stock_lookup.get((product.id, store_id), 0)
            else:
                stock_qty = 0
            
            # --- Stockout-aware backoff logic ---
            # If primary window has 0 sales, store is stocked out, but has proven demand in fallback window
            FALLBACK_WINDOW_WEEKS = 12
            fallback_weekly_rate = 0.0
            fallback_units_sum = 0.0
            weekly_rate_used = primary_weekly_rate
            backoff_applied = False
            
            if primary_units_sum == 0 and stock_qty == 0:
                # Compute fallback window rate (last 12 weeks)
                fallback_weeks = weekly.tail(FALLBACK_WINDOW_WEEKS)
                fallback_units_sum = float(fallback_weeks['quantity'].sum())
                if fallback_units_sum > 0:
                    fallback_weekly_rate = fallback_units_sum / min(len(fallback_weeks), FALLBACK_WINDOW_WEEKS)
                    weekly_rate_used = fallback_weekly_rate
                    backoff_applied = True
            
            weekly_rate = weekly_rate_used
            
            import math
            target_units = math.ceil(weekly_rate * weeks_target) if weekly_rate > 0 else 0
            suggested_raw = max(target_units - stock_qty, 0)
            max_alloc_woc = math.ceil(MAX_WOC_CAP * weekly_rate)
            suggested = min(suggested_raw, max_alloc_woc, MAX_UNITS_PER_STORE_EVENT)

            cat_weight_factor = 1.0
            product_category = product_category_map.get(product.id)
            w_store_cat_val = 0.0
            if product_category and suggested_raw > 0:
                cat_w = cat_store_weights.get(product_category, {})
                if cat_w:
                    w_store_cat_val = cat_w.get(store_id, 0)
                    w_values = list(cat_w.values())
                    w_values.sort()
                    mid = len(w_values) // 2
                    median_w = w_values[mid] if w_values else 0
                    if median_w > 0:
                        cat_weight_factor = max(0.6, min(w_store_cat_val / median_w, 1.6))
                    adjusted_raw = round(suggested_raw * cat_weight_factor)
                    suggested = min(adjusted_raw, max_alloc_woc, MAX_UNITS_PER_STORE_EVENT)

            reason_code = "OK"
            if backoff_applied:
                reason_code = "BACKOFF_STOCKOUT"
            elif suggested_raw == 0 and weekly_rate > 0:
                reason_code = "STOCK_COVERS"
            elif weekly_rate == 0:
                reason_code = "NO_SALES_IN_WINDOW"
            elif suggested < suggested_raw:
                if suggested == MAX_UNITS_PER_STORE_EVENT and suggested_raw > MAX_UNITS_PER_STORE_EVENT:
                    reason_code = "CAPPED_EVENT"
                elif suggested == max_alloc_woc and suggested_raw > max_alloc_woc:
                    reason_code = "CAPPED_WOC"
            if cat_weight_factor != 1.0 and suggested > 0 and reason_code in ("OK", "BACKOFF_STOCKOUT"):
                reason_code = "BREAK_PROPORTIONAL_ADJUST"
            
            # Get week values for debug (last N weeks)
            week_values = last_weeks['quantity'].tolist()
            w0_units = int(week_values[-1]) if len(week_values) >= 1 else 0
            w1_units = int(week_values[-2]) if len(week_values) >= 2 else 0
            
            # Compute total sales in window for ranking
            total_sales_in_window = float(weekly.tail(win)['quantity'].sum())
            
            # Prioritization metrics for deterministic allocation order
            need_units = suggested_raw  # Primary: cover stockouts first
            sku_sales_rate_store = round(weekly_rate, 4)  # Secondary: higher SKU sellers first
            
            cat_sales_rate_store = 0.0
            if product_category:
                cat_sales_rate_store = round(cat_store_sales_rate.get((product_category, store_id), 0.0), 4)

            raw_preds.append({
                "sku": sku_key,
                "store": store_key,
                "product_id": product.id,
                "store_id": store_id,
                "suggested": suggested,
                "suggested_before_caps": suggested_raw,
                "weekly_rate": weekly_rate,
                "target_units": target_units,
                "weeks_target": weeks_target,
                "model_name": model_tag,
                "w0_units": w0_units,
                "w1_units": w1_units,
                "sma_mean": round(weekly_rate, 2),
                "stock_store_used": int(stock_qty),
                "reason_code": reason_code,
                "total_sales_in_window": total_sales_in_window,
                "primary_units_sum": int(primary_units_sum),
                "weekly_rate_primary": round(primary_weekly_rate, 2),
                "weekly_rate_used": round(weekly_rate_used, 2),
                "fallback_units_sum": int(fallback_units_sum),
                "backoff_applied": backoff_applied,
                "need_units": need_units,
                "sku_sales_rate_store": sku_sales_rate_store,
                "cat_sales_rate_store": cat_sales_rate_store,
                "w_store_cat": round(w_store_cat_val, 6),
                "cat_weight_factor": round(cat_weight_factor, 4),
            })
            skus_with_sales_estimation.add(sku_key)
    
    # --- Top-10 Minimum Guaranteed Allocation ---
    # Compute rank per SKU across stores by total sales in window
    preds_by_product = defaultdict(list)
    for pred in raw_preds:
        preds_by_product[pred["product_id"]].append(pred)
    
    for product_id, preds_list in preds_by_product.items():
        # Sort by total_sales_in_window descending to compute rank
        sorted_by_sales = sorted(preds_list, key=lambda x: x.get("total_sales_in_window", 0), reverse=True)
        for rank, pred in enumerate(sorted_by_sales, start=1):
            pred["store_rank"] = rank
            
            # Apply top-10 minimum guarantee rule
            if (rank <= TOP10_RANK_CUTOFF and
                pred.get("suggested", 0) == 0 and
                pred.get("reason_code") == "STOCK_COVERS" and
                pred.get("w0_units", 0) + pred.get("w1_units", 0) > 0 and  # recent sales
                pred.get("stock_store_used", 0) < pred.get("sma_mean", 0)):  # low stock
                
                # Apply minimum allocation (will be validated against CD later)
                pred["suggested"] = MIN_TOP10_ALLOC
                pred["reason_code"] = "TOP10_MIN_GUARANTEE"
    
    cd_stock = get_cd_stock_map()
    as_of_date = db.session.query(db.func.max(StockCD.as_of_date)).scalar()
    app.logger.debug(f"[DISTRIBUTION] as_of_date={as_of_date}")
    # store_stock_bulk / store_stock_lookup ya calculados antes del loop principal.

    per_product = defaultdict(list)
    for r in raw_preds:
        r["cd_stock_used"] = cd_stock.get(r["product_id"], 0)
        per_product[r["product_id"]].append(r)
    
    final_preds = []
    
    # Deterministic prioritization sort key function
    def prioritization_sort_key(x):
        """
        Sorting policy (must be exact):
        1) need_units DESC (primary - cover stockouts first)
        2) sku_sales_rate_store DESC (secondary - higher SKU sellers first)
        3) cat_sales_rate_store DESC (tertiary, only when reason_code == BACKOFF_STOCKOUT)
        4) store_name ASC (final stable tie-break)
        """
        need = x.get("need_units", 0)
        sku_rate = x.get("sku_sales_rate_store", 0)
        # Category rate only used as tie-breaker when BACKOFF_STOCKOUT
        cat_rate = x.get("cat_sales_rate_store", 0) if x.get("reason_code") == "BACKOFF_STOCKOUT" else 0
        store_name = x.get("store", "")
        # Return tuple: negative for DESC, positive for ASC
        return (-need, -sku_rate, -cat_rate, store_name)
    
    for product_id, items in per_product.items():
        items.sort(key=prioritization_sort_key)
        
        for rank, it in enumerate(items, start=1):
            it["alloc_rank"] = rank
        
        available = cd_stock.get(product_id, None)
        original_cd = available if available is not None else 0
        
        total_need = sum(it["suggested"] for it in items)
        total_alloc_cap = min(total_need, original_cd) if available is not None else total_need
        
        sku_label = items[0].get("sku", "?") if items else "?"
        avg_weekly = 0.0
        stores_with_demand = 0
        for it in items:
            wr = it.get("weekly_rate", 0)
            if wr > 0:
                avg_weekly += wr
                stores_with_demand += 1
        app.logger.debug(f"[ALLOC_CAP] sku={sku_label} mode=sales_based horizon_weeks={weeks_target} " f"weekly_demand_total={avg_weekly:.1f} stores_with_demand={stores_with_demand} " f"total_need={total_need} cd_stock={original_cd} total_alloc_cap={total_alloc_cap}")
        
        if available is None:
            for it in items:
                it["suggested_final"] = it["suggested"]
                if it["reason_code"] == "OK" and it["suggested"] > 0:
                    it["reason_code"] = "CD_UNKNOWN"
            final_preds.extend(items)
            continue
        
        alloc_budget = total_alloc_cap
        for idx, it in enumerate(items):
            want = it["suggested"]
            give = min(want, max(alloc_budget, 0))
            it["suggested_final"] = give
            it["suggested"] = give
            alloc_budget -= give
            
            if want > 0 and give == 0 and original_cd == 0:
                it["reason_code"] = "CD_ZERO"
            elif want > 0 and give == 0:
                it["reason_code"] = "CD_EXHAUSTED"
            elif want > 0 and give < want:
                it["reason_code"] = "CD_PARTIAL"
            
            final_preds.append(it)
            
            if alloc_budget <= 0:
                for it2 in items[idx+1:]:
                    it2["suggested_final"] = 0
                    it2["suggested"] = 0
                    if it2.get("suggested_before_caps", 0) > 0:
                        it2["reason_code"] = "CD_EXHAUSTED"
                    final_preds.append(it2)
                break
        
        final_alloc = sum(it.get("suggested_final", 0) for it in items)
        app.logger.debug(f"[ALLOC_CAP] sku={sku_label} final_alloc={final_alloc}")
    
    # --- Targeted per-row debug logging ---
    if debug_target_active:
        for it in final_preds:
            if it.get("sku") == DEBUG_SKU and it.get("store") == DEBUG_STORE:
                print(f"[DISTRIBUTION ROW DEBUG] sku={it.get('sku')} store={it.get('store')} "
                      f"store_id={it.get('store_id')} product_id={it.get('product_id')} "
                      f"w0_units={it.get('w0_units')} w1_units={it.get('w1_units')} "
                      f"sma_mean={it.get('sma_mean')} weeks_target={it.get('weeks_target')} target_units={it.get('target_units')} "
                      f"stock_store_used={it.get('stock_store_used')} cd_stock_used={it.get('cd_stock_used')} "
                      f"suggested_before_caps={it.get('suggested_before_caps')} suggested_final={it.get('suggested_final')} "
                      f"store_rank={it.get('store_rank')} reason={it.get('reason_code')}")
                break
        else:
            print(f"[DISTRIBUTION ROW DEBUG] No matching row found for sku={DEBUG_SKU} store={DEBUG_STORE}")
    
    skus_with_predictions = {it['sku'] for it in final_preds if it.get('suggested', 0) > 0}
    skus_without_macro_sales = scope_skus_set - skus_with_any_macro
    
    skus_eligible_for_cold_start = skus_without_macro_sales

    COLD_START_TOP_STORES = 20
    COLD_START_TOP_K_GUARANTEE = 5

    cold_start_candidates = []
    cold_start_no_category = []
    cold_start_store_skips = defaultdict(int)

    if skus_eligible_for_cold_start:
        import math

        store_stock_map = store_stock_lookup

        cd_remaining_after_base = {}
        base_assigned_by_product = defaultdict(int)
        for it in final_preds:
            base_assigned_by_product[it["product_id"]] += int(it["suggested"])
        for product_id in cd_stock:
            original = cd_stock[product_id]
            assigned = base_assigned_by_product.get(product_id, 0)
            cd_remaining_after_base[product_id] = max(original - assigned, 0)

        MAX_CAT_WOC = 6.0
        pid_to_product = {p.id: p for p in product_map.values()}
        category_store_stock_cache = defaultdict(lambda: defaultdict(float))
        for (pid_k, sid_k), qty_k in store_stock_lookup.items():
            prod_k = pid_to_product.get(pid_k)
            if prod_k and prod_k.category:
                category_store_stock_cache[prod_k.category][sid_k] += qty_k

        overall_store_sales = defaultdict(float)
        for (cat_key, sid_key), rate_val in cat_store_sales_rate.items():
            overall_store_sales[sid_key] += rate_val
        overall_store_ranking = sorted(overall_store_sales.items(), key=lambda x: x[1], reverse=True)
        overall_top_store_ids = [sid for sid, _ in overall_store_ranking[:COLD_START_TOP_STORES]]

        for sku in skus_eligible_for_cold_start:
            prod = product_map.get(sku)
            if not prod:
                continue

            category = prod.category
            if not category or category.strip() == '':
                cold_start_no_category.append({"sku": sku, "product_id": prod.id, "reason": "NO_CATEGORY"})
                app.logger.debug(f"[COLD_START] SKIP sku={sku} reason=NO_CATEGORY cd_stock={cd_stock.get(prod.id, 0)}")
                continue

            available_cd = cd_remaining_after_base.get(prod.id, cd_stock.get(prod.id))
            if available_cd is None or available_cd <= 0:
                cold_start_no_category.append({"sku": sku, "product_id": prod.id, "reason": "NO_CD_STOCK"})
                app.logger.debug(f"[COLD_START] SKIP sku={sku} (normalized={normalize_sku(sku)}) cat={category} reason=NO_CD_STOCK cd_lookup={cd_stock.get(prod.id, 'MISSING')}")
                continue

            weights = cat_store_weights.get(category)
            cwm = cat_weekly_mean.get(category, 0)

            fallback_used = None
            if weights and cwm > 0:
                sorted_stores = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:COLD_START_TOP_STORES]
                candidate_ids = [sid for sid, _ in sorted_stores]
                w_subset = {sid: weights[sid] for sid in candidate_ids}
            else:
                fallback_used = 'NO_CAT_SALES_FALLBACK_OVERALL'
                candidate_ids = overall_top_store_ids[:]
                if not candidate_ids:
                    candidate_ids = list(store_map.keys())[:COLD_START_TOP_STORES]
                    fallback_used = 'NO_CAT_SALES_FALLBACK_ALL_STORES'
                w_subset = {sid: 1.0 / len(candidate_ids) for sid in candidate_ids} if candidate_ids else {}
                cwm = max(cwm, 1.0)

            w_total = sum(w_subset.values())
            if w_total > 0:
                w_subset = {sid: wv / w_total for sid, wv in w_subset.items()}

            estimated_weekly_sku = max(1, round(cwm * COLD_START_NEW_SKU_SHARE))
            cold_start_total_need = estimated_weekly_sku * weeks_target
            total_units_to_allocate = min(cold_start_total_need, int(available_cd), COLD_START_ABSOLUTE_CAP)
            if total_units_to_allocate <= 0:
                total_units_to_allocate = min(1, int(available_cd))
                if total_units_to_allocate <= 0:
                    cold_start_no_category.append({"sku": sku, "product_id": prod.id, "reason": "ZERO_LAUNCH_DEMAND"})
                    app.logger.debug(f"[COLD_START] SKIP sku={sku} cat={category} reason=ZERO_LAUNCH_DEMAND cwm={cwm:.2f} est_weekly={estimated_weekly_sku}")
                    continue

            cat_stock_by_store = category_store_stock_cache.get(category, {})

            store_list = []
            excluded_weight = 0.0
            for sid in candidate_ids:
                current_stock = store_stock_map.get((prod.id, sid), 0)
                if current_stock >= MAX_UNITS_PER_STORE_EVENT:
                    cold_start_store_skips['STOCK_MAXED'] += 1
                    excluded_weight += w_subset.get(sid, 0)
                    continue
                cat_rate = cat_store_sales_rate.get((category, sid), 0)
                if cat_rate > 0:
                    cat_stock_val = cat_stock_by_store.get(sid, 0)
                    cat_woc = cat_stock_val / cat_rate
                    if cat_woc > MAX_CAT_WOC:
                        cold_start_store_skips['AT_CAT_TARGET'] += 1
                        excluded_weight += w_subset.get(sid, 0)
                        continue
                need_cap = max(MAX_UNITS_PER_STORE_EVENT - current_stock, 0)
                store_list.append({
                    'store_id': sid,
                    'w_store_cat': w_subset.get(sid, 0),
                    'need_cap': need_cap,
                    'current_stock': current_stock,
                    'allocated': 0,
                    'raw_alloc': 0.0,
                    'remainder': 0.0,
                    'reason': 'COLD_START_PROPORTIONAL' if not fallback_used else fallback_used,
                })

            if not store_list and fallback_used is None:
                fallback_used = 'COLD_START_FALLBACK_RELAXED'
                for sid in candidate_ids:
                    current_stock = store_stock_map.get((prod.id, sid), 0)
                    need_cap = max(MAX_UNITS_PER_STORE_EVENT - current_stock, 0)
                    if need_cap > 0:
                        store_list.append({
                            'store_id': sid,
                            'w_store_cat': w_subset.get(sid, 0),
                            'need_cap': need_cap,
                            'current_stock': current_stock,
                            'allocated': 0,
                            'raw_alloc': 0.0,
                            'remainder': 0.0,
                            'reason': fallback_used,
                        })

            if not store_list and fallback_used != 'NO_CAT_SALES_FALLBACK_ALL_STORES':
                fallback_used = 'COLD_START_FALLBACK_OVERALL'
                fallback_ids = overall_top_store_ids if overall_top_store_ids else list(store_map.keys())[:COLD_START_TOP_STORES]
                equal_w = 1.0 / len(fallback_ids) if fallback_ids else 0
                for sid in fallback_ids:
                    current_stock = store_stock_map.get((prod.id, sid), 0)
                    need_cap = max(MAX_UNITS_PER_STORE_EVENT - current_stock, 0)
                    if need_cap > 0:
                        store_list.append({
                            'store_id': sid,
                            'w_store_cat': equal_w,
                            'need_cap': need_cap,
                            'current_stock': current_stock,
                            'allocated': 0,
                            'raw_alloc': 0.0,
                            'remainder': 0.0,
                            'reason': fallback_used,
                        })

            if not store_list:
                cold_start_no_category.append({"sku": sku, "product_id": prod.id, "reason": "NO_ELIGIBLE_STORES_ALL_FALLBACKS_EXHAUSTED"})
                app.logger.debug(f"[COLD_START] SKIP sku={sku} cat={category} reason=NO_ELIGIBLE_STORES_ALL_FALLBACKS cd={int(available_cd)} stores_checked={len(candidate_ids)}")
                continue

            if fallback_used:
                app.logger.debug(f"[COLD_START] FALLBACK sku={sku} cat={category} fallback={fallback_used} eligible_stores={len(store_list)}")

            if excluded_weight > 0:
                sl_total = sum(s['w_store_cat'] for s in store_list)
                if sl_total > 0:
                    for s in store_list:
                        s['w_store_cat'] = s['w_store_cat'] / sl_total

            safety_buffer = 0.2
            for s in store_list:
                per_store_demand_cap = math.ceil(total_units_to_allocate * s['w_store_cat'] * (1 + safety_buffer))
                per_store_demand_cap = max(per_store_demand_cap, 1)
                effective_cap = min(s['need_cap'], per_store_demand_cap)
                s['effective_cap'] = effective_cap
                s['raw_alloc'] = total_units_to_allocate * s['w_store_cat']
                s['allocated'] = min(math.floor(s['raw_alloc']), effective_cap)
                s['remainder'] = s['raw_alloc'] - math.floor(s['raw_alloc'])

            remainder_budget = total_units_to_allocate - sum(s['allocated'] for s in store_list)
            by_remainder = sorted(store_list, key=lambda x: x['remainder'], reverse=True)
            for s in by_remainder:
                if remainder_budget <= 0:
                    break
                room = s['effective_cap'] - s['allocated']
                if room > 0:
                    s['allocated'] += 1
                    remainder_budget -= 1

            for rank_i, s in enumerate(store_list):
                if rank_i < COLD_START_TOP_K_GUARANTEE and s['allocated'] == 0 and s.get('effective_cap', s['need_cap']) > 0 and total_units_to_allocate >= COLD_START_TOP_K_GUARANTEE:
                    over_stores = [x for x in store_list if x['allocated'] > 1]
                    if over_stores:
                        donor = max(over_stores, key=lambda x: x['allocated'])
                        donor['allocated'] -= 1
                        s['allocated'] = 1
                        s['reason'] = 'TOP_K_GUARANTEE'

            force_min_applied = False
            total_allocated = sum(s['allocated'] for s in store_list)
            if total_allocated == 0 and total_units_to_allocate > 0:
                force_min_applied = True
                zero_stock = sorted([s for s in store_list if s['current_stock'] == 0], key=lambda x: -x['w_store_cat'])
                if not zero_stock:
                    zero_stock = sorted(store_list, key=lambda x: (x['current_stock'], -x['w_store_cat']))
                budget_left = total_units_to_allocate
                for s in zero_stock:
                    if budget_left <= 0:
                        break
                    s['allocated'] = 1
                    s['reason'] = 'FORCE_MIN_ALLOC'
                    budget_left -= 1

            total_allocated = sum(s['allocated'] for s in store_list)

            fb_tag = f" fallback={fallback_used}" if fallback_used else ""
            app.logger.debug(f"[COLD_START] OK sku={sku} cat={category} cd={int(available_cd)} eligible_stores={len(store_list)} allocated={total_allocated}{fb_tag}")
            app.logger.debug(f"[ALLOC_CAP] sku={sku} mode=cold_start horizon_weeks={weeks_target} est_weekly_sku={estimated_weekly_sku} total_need={cold_start_total_need} cd_stock={int(available_cd)} abs_cap={COLD_START_ABSOLUTE_CAP} total_alloc_cap={total_units_to_allocate} final_alloc={total_allocated}")

            if app.debug or os.environ.get('COLD_START_DEBUG'):
                print(f"[COLD_START DEBUG] SKU={sku} cat={category} cwm={cwm:.2f} est_weekly_sku={estimated_weekly_sku} total_need={cold_start_total_need} alloc_cap={total_units_to_allocate} cd={int(available_cd)} allocated={total_allocated}")
                print(f"  {'store':<20} {'rank':>4} {'weight':>8} {'raw':>6} {'stock':>5} {'alloc':>5} {'reason'}")
                for rank_i, s in enumerate(store_list, 1):
                    sname = store_map.get(s['store_id'], f"ID:{s['store_id']}")
                    print(f"  {sname:<20} {rank_i:>4} {s['w_store_cat']:>8.4f} {s['raw_alloc']:>6.1f} {s['current_stock']:>5} {s['allocated']:>5} {s['reason']}")

            for s in store_list:
                store_name = store_map.get(s['store_id'])
                if not store_name:
                    continue
                suggested = int(s['allocated'])
                if suggested > 0:
                    cold_start_candidates.append({
                        "sku": sku,
                        "store": store_name,
                        "product_id": prod.id,
                        "store_id": s['store_id'],
                        "suggested": suggested,
                        "model_name": f"COLD_START_CATEGORY ({category})",
                        "category": category,
                        "cat_sales_rate": cat_store_sales_rate.get((category, s['store_id']), 0),
                        "stock_store_used": s['current_stock'],
                        "reason_code": s['reason'],
                        "w_store_cat": s['w_store_cat'],
                    })

            cd_remaining_after_base[prod.id] = max(int(available_cd) - total_allocated, 0)

        for cand in cold_start_candidates:
            final_preds.append(cand)
    
    # ── Apply optional store-scope filter BEFORE safety checks ──
    # Filtering here ensures the kill-switch + per-store cap operate on
    # the *persisted* set (only selected stores), not on excluded items
    # that would have been dropped anyway.
    if included_store_ids is not None:
        before_filter = len(final_preds)
        pre_total = sum(int(it["suggested"]) for it in final_preds)
        final_preds = [it for it in final_preds if it.get("store_id") in included_store_ids]
        dropped = before_filter - len(final_preds)
        post_total = sum(int(it["suggested"]) for it in final_preds)
        print(f"[DISTRIBUTION] Store-scope filter: kept_stores={len(included_store_ids)}, "
              f"dropped_rows={dropped}, kept_rows={len(final_preds)}, "
              f"pre_filter_units={pre_total}, post_filter_units={post_total}")

    # ── "No dejar saldos en CD" redistribution (optional mode) ─────────────
    # When exhaust_cd_stock=True, any remaining MAIN CD stock (cd_available -
    # already_assigned) is redistributed to eligible stores sorted by lowest
    # current store stock first, then store name for a stable tie-break.
    # Runs AFTER scope filter so we never distribute to excluded stores, and
    # BEFORE safety checks so the kill-switch sees the real final numbers.
    exhaust_remainder_by_pid: dict = {}  # product_id -> summary dict
    if exhaust_cd_stock:
        _items_by_pid: dict = defaultdict(list)
        for _it in final_preds:
            _items_by_pid[_it["product_id"]].append(_it)

        for _pid, _pitems in _items_by_pid.items():
            _cd_avail = cd_stock.get(_pid, 0)
            _assigned = sum(int(_it.get("suggested", 0)) for _it in _pitems)
            _remainder = max(_cd_avail - _assigned, 0)
            _sku_label = _pitems[0].get("sku", str(_pid)) if _pitems else str(_pid)

            exhaust_remainder_by_pid[_pid] = {
                "sku": _sku_label,
                "cd_available": _cd_avail,
                "assigned": _assigned,
                "remainder": _remainder,
            }

            if _remainder <= 0:
                continue

            # Sort by current store stock ASC (lowest stock gets priority),
            # then store name ASC as a deterministic tie-breaker.
            _pitems_sorted = sorted(
                _pitems,
                key=lambda x: (
                    store_stock_lookup.get((x["product_id"], x["store_id"]), 0),
                    x.get("store", ""),
                )
            )
            n_stores = len(_pitems_sorted)
            _base_extra = _remainder // n_stores
            _leftover = _remainder % n_stores
            _distributed = 0
            for _i, _it in enumerate(_pitems_sorted):
                _extra = _base_extra + (1 if _i < _leftover else 0)
                if _extra > 0:
                    _it["suggested"] = int(_it.get("suggested", 0)) + _extra
                    _distributed += _extra
                    _rc = _it.get("reason_code") or "OK"
                    # Upgrade suppressed-by-CD reason codes since we now fill them
                    if _rc in ("CD_EXHAUSTED", "CD_ZERO", "CD_PARTIAL"):
                        _it["reason_code"] = "EXHAUST_FILL"
                    elif _rc == "OK":
                        _it["reason_code"] = "EXHAUST_FILL"
                    elif "EXHAUST" not in _rc:
                        _it["reason_code"] = _rc + "+EXHAUST"

            exhaust_remainder_by_pid[_pid]["assigned"] = _assigned + _distributed
            exhaust_remainder_by_pid[_pid]["remainder"] = max(_remainder - _distributed, 0)

        # Audit log
        _fully_cleared = sum(
            1 for v in exhaust_remainder_by_pid.values()
            if v["cd_available"] > 0 and v["remainder"] == 0
        )
        _residual = [
            (v["sku"], v["cd_available"], v["assigned"], v["remainder"])
            for v in exhaust_remainder_by_pid.values()
            if v["remainder"] > 0
        ]
        app.logger.debug(
            f"[PLAN] exhaust_cd_stock=True SKUs_processed={len(exhaust_remainder_by_pid)} "
            f"fully_cleared={_fully_cleared} with_remainder={len(_residual)}"
        )
        for _esku, _eavail, _eassigned, _erem in _residual[:20]:
            app.logger.debug(f"[PLAN] sku={_esku} available_main={_eavail} "
                             f"total_assigned={_eassigned} remainder={_erem}")

    total_units = sum(int(it["suggested"]) for it in final_preds)
    cold_start_used = len([p for p in final_preds if 'COLD_START' in p.get('model_name', '')])
    sales_based_used = len(final_preds) - cold_start_used
    capped_rows = len([p for p in final_preds if p.get('suggested', 0) == MAX_UNITS_PER_STORE_EVENT])
    max_single_row = max((p.get('suggested', 0) for p in final_preds), default=0)
    
    proportional_adjusted = len([p for p in final_preds if p.get('reason_code') == 'BREAK_PROPORTIONAL_ADJUST'])
    cold_start_proportional = len([p for p in final_preds if p.get('reason_code') == 'COLD_START_PROPORTIONAL'])
    force_min_count = len([p for p in final_preds if p.get('reason_code') == 'FORCE_MIN_ALLOC'])

    app.logger.debug(
        f"[DISTRIBUTION] safety_check scope={len(scope_skus_set)} macro_sales={len(skus_with_any_macro)} "
        f"sma_preds={len(skus_with_sales_estimation)} cold_start={len(skus_without_macro_sales)} "
        f"skipped={len(cold_start_no_category)} final={len(final_preds)} "
        f"total_units={total_units} capped={capped_rows} max_row={max_single_row}"
    )
    if cold_start_no_category:
        for skip in cold_start_no_category[:10]:
            app.logger.debug(f"[DISTRIBUTION] skip sku={skip['sku']} reason={skip['reason']}")
    
    if total_units > TOTAL_UNITS_KILL_SWITCH:
        db.session.rollback()
        app.logger.error(f"[DISTRIBUTION KILL-SWITCH] ABORT: total_units ({total_units}) > {TOTAL_UNITS_KILL_SWITCH}")
        raise ValueError(f"ABORT: Run exceeds safety limit. Total units ({total_units}) > {TOTAL_UNITS_KILL_SWITCH}. Distribution not saved.")
    
    # ── Per-store safety cap + redistribute (no abort) ───────────────────────
    # exhaust_cd_stock omite el cap: el objetivo es agotar el saldo CD completo.
    safety_warning_issued = False
    safety_remainder_skus: list = []

    if not exhaust_cd_stock and max_single_row > MAX_UNITS_PER_STORE_EVENT:
        app.logger.warning(f"[PLAN] safety limit exceeded — applying cap+redistribute (max={max_single_row} > limit={MAX_UNITS_PER_STORE_EVENT})")
        _cap_by_pid: dict = defaultdict(list)
        for _it in final_preds:
            _cap_by_pid[_it["product_id"]].append(_it)

        for _pid, _pitems in _cap_by_pid.items():
            # Pass 1: cap and collect overflow
            _overflow = 0
            for _it in _pitems:
                _qty = int(_it.get("suggested", 0))
                if _qty > MAX_UNITS_PER_STORE_EVENT:
                    _overflow += _qty - MAX_UNITS_PER_STORE_EVENT
                    app.logger.warning(f"[PLAN] safety cap hit sku={_it.get('sku', _pid)} store={_it.get('store', _it['store_id'])} capped_at={MAX_UNITS_PER_STORE_EVENT} (was {_qty})")
                    _it["suggested"] = MAX_UNITS_PER_STORE_EVENT
                    _rc = _it.get("reason_code") or "OK"
                    _it["reason_code"] = "SAFETY_CAP" if _rc == "OK" else f"{_rc}+SAFETY_CAP"

            if _overflow <= 0:
                continue

            # Pass 2: redistribute overflow to stores with remaining room
            _redistributed = 0
            _eligible = sorted(
                [_it for _it in _pitems if int(_it.get("suggested", 0)) < MAX_UNITS_PER_STORE_EVENT],
                key=lambda x: int(x.get("suggested", 0)),
            )
            for _it in _eligible:
                if _overflow <= 0:
                    break
                _room = MAX_UNITS_PER_STORE_EVENT - int(_it.get("suggested", 0))
                _give = min(_room, _overflow)
                if _give > 0:
                    _it["suggested"] = int(_it.get("suggested", 0)) + _give
                    _overflow -= _give
                    _redistributed += _give
                    app.logger.debug(f"[PLAN] redistributed overflow sku={_it.get('sku', _pid)} store={_it.get('store', _it['store_id'])} qty={_give}")

            if _overflow > 0:
                _sku_label = _pitems[0].get("sku", str(_pid)) if _pitems else str(_pid)
                app.logger.warning(f"[PLAN] remainder left due to safety limit sku={_sku_label} qty={_overflow}")
                safety_remainder_skus.append(_sku_label)
                safety_warning_issued = True

        # Recompute totals after cap+redistribute
        total_units = sum(int(it["suggested"]) for it in final_preds)
        max_single_row = max((p.get("suggested", 0) for p in final_preds), default=0)
        capped_rows = len([p for p in final_preds if p.get("suggested", 0) == MAX_UNITS_PER_STORE_EVENT])
        app.logger.debug(f"[PLAN] after safety cap+redistribute: total_units={total_units} max_single_row={max_single_row} safety_capped_pids={len(safety_remainder_skus)}")

        if safety_warning_issued:
            _warn_note = (
                f"ADVERTENCIA: Parte del saldo no pudo distribuirse por límite de seguridad "
                f"por tienda (límite={MAX_UNITS_PER_STORE_EVENT}). "
                f"SKUs afectados: {', '.join(safety_remainder_skus[:20])}"
            )
            if prediction_run.notes:
                prediction_run.notes = prediction_run.notes + " | " + _warn_note
            else:
                prediction_run.notes = _warn_note
    
    target_week = next_monday()
    preds_bulk = []
    assigned_by_product = defaultdict(int)

    for it in final_preds:
        assigned_qty = int(it["suggested"])
        assigned_by_product[it["product_id"]] += assigned_qty

    for it in final_preds:
        assigned_qty = int(it["suggested"])

        debug_data = {
            'w0_units': it.get('w0_units'),
            'w1_units': it.get('w1_units'),
            'sma_mean': it.get('sma_mean'),
            'weeks_target': it.get('weeks_target'),
            'target_units': it.get('target_units'),
            'stock_store_used': it.get('stock_store_used'),
            'cd_stock_used': it.get('cd_stock_used'),
            'suggested_before_caps': it.get('suggested_before_caps'),
            'suggested_final': it.get('suggested_final', assigned_qty),
            'reason_code': it.get('reason_code', 'OK'),
            'store_rank': it.get('store_rank'),
            'total_sales_in_window': it.get('total_sales_in_window'),
        }
        debug_json_str = json.dumps(debug_data)

        existing = Prediction.query.filter_by(
            product_id=it["product_id"],
            store_id=it["store_id"],
            target_period_start=target_week,
            run_id=run_id
        ).first()
        
        if existing:
            existing.quantity = assigned_qty
            existing.model_name = it["model_name"]
            existing.debug_json = debug_json_str
        else:
            preds_bulk.append(Prediction(
                product_id=it["product_id"],
                store_id=it["store_id"],
                target_period_start=target_week,
                quantity=assigned_qty,
                model_name=it["model_name"],
                run_id=run_id,
                debug_json=debug_json_str
            ))
    
    if preds_bulk:
        db.session.add_all(preds_bulk)

    # Reserva de stock CD como evento de ledger (reversible) en vez de mutar
    # StockCD.quantity directamente: si la corrida es rechazada/cancelada,
    # distribution.reject_run / cancel_run registran el evento opuesto para
    # restaurar el stock. Ver get_cd_operational_stock*() en utils.py.
    for product_id, assigned_total in assigned_by_product.items():
        if assigned_total <= 0:
            continue
        db.session.add(InventoryEvent(
            event_type='DISTRIBUTION_RESERVED',
            event_date=date.today(),
            product_id=product_id,
            store_id=None,
            qty_delta=-assigned_total,
            ref_type='prediction_run',
            ref_id=run_id,
            note=f'Reserva CD por corrida {run_id[:8]}',
            created_by_user_id=user_id,
        ))

    prediction_run.status = 'completed'
    prediction_run.predictions_count = len(final_preds)
    prediction_run.rows_count = total_units

    db.session.commit()

    app.logger.info(f"[DISTRIBUTION] run completed: {len(final_preds)} predictions, {total_units} units")
    
    return run_id, len(final_preds), total_units



# inject_sidebar_counts → blueprints/auth.py

@app.route('/wms/mobile')
@login_required
@require_wms_mobile_access
def wms_mobile_home():
    uid = current_user.id
    kpi = {'waves': 0, 'issues': 0, 'counts': 0, 'replen': 0}
    try:
        wave_ids = [w.id for w in db.session.query(WmsPickWave.id)
                    .filter(WmsPickWave.assigned_to == uid,
                            WmsPickWave.status.in_(('ASSIGNED', 'IN_PROGRESS', 'NEEDS_REVIEW'))).all()]
        kpi['waves'] = len(wave_ids)
        if wave_ids:
            kpi['issues'] = db.session.query(WmsPickIssue.id).filter(
                WmsPickIssue.wave_id.in_(wave_ids)).count()
        kpi['counts'] = db.session.query(WmsCycleCountRun.id).filter(
            WmsCycleCountRun.assigned_to == uid,
            WmsCycleCountRun.status.in_(('ASSIGNED', 'IN_PROGRESS'))).count()
        kpi['replen'] = db.session.query(WmsReplenishmentRun.id).filter(
            WmsReplenishmentRun.assigned_to_user_id == uid,
            WmsReplenishmentRun.status.in_(('ASSIGNED', 'IN_PROGRESS'))).count()
    except Exception as e:
        app.logger.warning(f"[WMS MOBILE HOME] kpi error: {e}")
    can_pack = False
    try:
        can_pack = current_user.has_permission('wms:pack_manage')
    except Exception:
        pass
    role_label = {
        'WarehouseManager': 'Jefe de Bodega',
        'WarehouseOps': 'Supervisor de Bodega',
        'WarehouseOperator': 'Operario de Bodega',
        'Admin': 'Administrador',
    }.get(current_user.role or '', current_user.role or 'Usuario')
    today_es = datetime.now().strftime('%d/%m/%Y')
    return render_template('wms_mobile_home.html',
                           kpi=kpi, can_pack=can_pack,
                           role_label=role_label, today_es=today_es)

# ======================================================
# RESET DE DATOS
# ======================================================

def _wms_inventory_query(args):
    q = (
        db.session.query(
            WmsWarehouse.code.label('warehouse'),
            WmsLocation.location_code,
            WmsLocation.location_type,
            WmsLocation.max_pallets,
            WmsLocation.location,
            WmsLocation.box_number,
            WmsLocation.rack,
            WmsLocation.level,
            WmsLocation.pallet_position,
            Product.sku,
            Product.name.label('product_name'),
            WmsInventory.on_hand_units,
            WmsInventory.allocated_units,
            WmsInventory.on_hand_pallets,
            WmsInventory.id.label('inv_id'),
            WmsInventory.stock_bucket,
            WmsLocation.id.label('location_id'),
        )
        .join(WmsLocation, WmsInventory.location_id == WmsLocation.id)
        .join(WmsWarehouse, WmsInventory.warehouse_id == WmsWarehouse.id)
        .join(Product, WmsInventory.product_id == Product.id)
    )

    f_search = (args.get('q') or '').strip()
    f_warehouse = (args.get('wh') or '').strip()
    f_location = (args.get('loc') or '').strip()
    f_box = (args.get('box') or '').strip()
    f_stock = (args.get('stock') or '').strip()
    f_bucket = (args.get('bucket') or '').strip().upper()
    f_min_units = args.get('min_units', type=int)
    f_min_pallets = args.get('min_pallets', type=float)

    if f_search:
        pat = f"%{f_search}%"
        q = q.filter(or_(Product.sku.ilike(pat), Product.name.ilike(pat)))
    if f_warehouse:
        q = q.filter(WmsWarehouse.code == f_warehouse.upper())
    if f_location:
        q = q.filter(WmsLocation.location == f_location.upper())
    if f_box:
        q = q.filter(WmsLocation.box_number == f_box)
    if f_bucket and f_bucket in ('MAIN', 'WEB'):
        q = q.filter(WmsInventory.stock_bucket == f_bucket)

    rows = q.order_by(
        WmsInventory.stock_bucket,
        WmsLocation.location,
        WmsLocation.box_number,
        WmsLocation.location_code,
        Product.sku
    ).all()

    inventory = []
    total_units = 0
    total_available = 0
    location_set = set()
    product_set = set()

    for r in rows:
        units = r.on_hand_units or 0
        alloc = r.allocated_units or 0
        avail = units - alloc
        pallets = r.on_hand_pallets

        if f_stock == 'con_stock' and units <= 0:
            continue
        if f_stock == 'sin_stock' and units > 0:
            continue
        if f_stock == 'con_pallets' and (pallets is None or pallets <= 0):
            continue
        if f_stock == 'con_alloc' and alloc <= 0:
            continue
        if f_min_units is not None and units < f_min_units:
            continue
        if f_min_pallets is not None and (pallets is None or pallets < f_min_pallets):
            continue

        inventory.append({
            'warehouse': r.warehouse,
            'location_code': r.location_code,
            'location': r.location,
            'box_number': r.box_number,
            'location_type': r.location_type,
            'max_pallets': r.max_pallets,
            'rack': r.rack,
            'level': r.level,
            'pallet_position': r.pallet_position,
            'sku': r.sku,
            'product_name': r.product_name,
            'on_hand_units': units,
            'allocated_units': alloc,
            'available_units': avail,
            'on_hand_pallets': pallets,
            'inv_id': r.inv_id,
            'stock_bucket': r.stock_bucket or 'MAIN',
            'location_id': r.location_id,
        })
        total_units += units
        total_available += avail
        location_set.add(r.location_code)
        product_set.add(r.sku)

    kpis = {
        'total_locations': len(location_set),
        'total_skus': len(product_set),
        'total_units': total_units,
        'total_available': total_available,
    }
    return inventory, kpis


def _group_inventory_by_location(inventory, sort_key='rack_asc'):
    from collections import OrderedDict
    groups = OrderedDict()
    for item in inventory:
        key = f"{item['warehouse']}|{item['location_code']}"
        if key not in groups:
            groups[key] = {
                'warehouse': item['warehouse'],
                'location_code': item['location_code'],
                'location': item.get('location'),
                'box_number': item.get('box_number'),
                'location_type': item['location_type'],
                'max_pallets': item.get('max_pallets'),
                'rack': item.get('rack'),
                'level': item.get('level'),
                'pallet_position': item.get('pallet_position'),
                'total_units': 0,
                'total_allocated': 0,
                'total_available': 0,
                'total_pallets': 0,
                'products': [],
            }
        g = groups[key]
        g['total_units'] += item['on_hand_units']
        g['total_allocated'] += item['allocated_units']
        g['total_available'] += item['available_units']
        g['total_pallets'] += (item['on_hand_pallets'] or 0)
        g['products'].append(item)

    for g in groups.values():
        mp = g['max_pallets']
        if mp and mp > 0 and g['total_pallets'] > 0:
            g['occupancy_pct'] = min(round(g['total_pallets'] / mp * 100, 1), 100)
        else:
            g['occupancy_pct'] = 0

    loc_list = list(groups.values())
    if sort_key == 'rack_asc':
        loc_list.sort(key=lambda x: (x['location'] or x['rack'] or 'ZZZ', x['box_number'] or x['pallet_position'] or 'ZZZ'))
    elif sort_key == 'avail_desc':
        loc_list.sort(key=lambda x: x['total_available'], reverse=True)
    elif sort_key == 'avail_asc':
        loc_list.sort(key=lambda x: x['total_available'])
    elif sort_key == 'units_desc':
        loc_list.sort(key=lambda x: x['total_units'], reverse=True)
    elif sort_key == 'sku_asc':
        loc_list.sort(key=lambda x: x['location_code'])
    return loc_list


@app.route('/wms/inventory')
@login_required
@require_permission('wms:view')
def wms_inventory():
    inventory, kpis = _wms_inventory_query(request.args)

    warehouses = [r[0] for r in db.session.query(WmsWarehouse.code).order_by(WmsWarehouse.code).all()]
    loc_values = sorted({r[0] for r in db.session.query(WmsLocation.location).filter(WmsLocation.location.isnot(None)).all()})
    box_values = sorted({r[0] for r in db.session.query(WmsLocation.box_number).filter(WmsLocation.box_number.isnot(None)).all()})
    bucket_values = list(WMS_STOCK_BUCKETS)

    sort_key = (request.args.get('sort') or 'rack_asc').strip()
    loc_groups = _group_inventory_by_location(inventory, sort_key)

    valid_per_page = (25, 50, 100)
    per_page = request.args.get('per_page', 25, type=int)
    if per_page not in valid_per_page:
        per_page = 25

    total_locations = len(loc_groups)
    total_pages = max(1, (total_locations + per_page - 1) // per_page)
    page = request.args.get('page', 1, type=int)
    page = max(1, min(page, total_pages))

    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    page_groups = loc_groups[start_idx:end_idx]

    has_any_data = db.session.query(WmsInventory.id).first() is not None

    return render_template(
        'wms_inventory.html',
        loc_groups=loc_groups,
        page_groups=page_groups,
        kpis=kpis,
        total=len(inventory),
        warehouses=warehouses,
        loc_values=loc_values,
        box_values=box_values,
        bucket_values=bucket_values,
        filters=request.args,
        has_any_data=has_any_data,
        page=page,
        per_page=per_page,
        total_pages=total_pages,
        total_locations=total_locations,
        start_idx=start_idx + 1,
        end_idx=min(end_idx, total_locations),
    )


@app.route('/wms/api/boxes-by-location')
@login_required
@require_permission('wms:view')
def api_wms_boxes_by_location():
    wh_code = (request.args.get('warehouse') or 'MAIN').upper()
    loc_val = (request.args.get('location') or '').strip()
    if not loc_val:
        return jsonify({'ok': False, 'error': 'location requerido'}), 400
    q = (
        db.session.query(WmsLocation.box_number)
        .join(WmsWarehouse, WmsLocation.warehouse_id == WmsWarehouse.id)
        .filter(WmsLocation.is_active == True)
        .filter(WmsLocation.location == loc_val)
        .filter(WmsLocation.box_number.isnot(None))
    )
    if wh_code and wh_code != 'ALL':
        q = q.filter(WmsWarehouse.code == wh_code)
    rows = q.distinct().order_by(WmsLocation.box_number).all()
    boxes = [r[0] for r in rows if r[0]]
    return jsonify({'ok': True, 'boxes': boxes})


@app.route('/wms/inventory/export')
@login_required
@require_permission('wms:view')
def wms_inventory_export():
    inventory, kpis = _wms_inventory_query(request.args)

    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = 'Inventario WMS'

    headers = ['Warehouse', 'Ubicación', 'Caja', 'Código ubicación', 'Tipo', 'SKU', 'Producto', 'Unidades', 'Asignadas', 'Disponibles', 'Pallets']
    header_font = Font(bold=True, color='FFFFFF')
    header_fill = PatternFill(start_color='1e40af', end_color='1e40af', fill_type='solid')
    for col, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=h)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal='center')

    for idx, item in enumerate(inventory, 2):
        ws.cell(row=idx, column=1, value=item['warehouse'])
        ws.cell(row=idx, column=2, value=item.get('location') or item.get('rack') or '')
        ws.cell(row=idx, column=3, value=item.get('box_number') or item.get('pallet_position') or '')
        ws.cell(row=idx, column=4, value=item['location_code'])
        ws.cell(row=idx, column=5, value=item.get('location_type') or '')
        ws.cell(row=idx, column=6, value=item['sku'])
        ws.cell(row=idx, column=7, value=item['product_name'])
        ws.cell(row=idx, column=8, value=item['on_hand_units'])
        ws.cell(row=idx, column=9, value=item['allocated_units'])
        ws.cell(row=idx, column=10, value=item['available_units'])
        ws.cell(row=idx, column=11, value=item.get('on_hand_pallets') or 0)

    for col in [1, 2, 3, 4, 5]:
        ws.column_dimensions[chr(64 + col)].width = 15
    ws.column_dimensions['F'].width = 12
    ws.column_dimensions['G'].width = 30
    for col in [8, 9, 10, 11]:
        ws.column_dimensions[chr(64 + col)].width = 13

    wh_code = (request.args.get('wh') or 'ALL').upper()
    fname = f"FastWMS_Inventory_{date.today().isoformat()}_{wh_code}.xlsx"

    import io
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name=fname,
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


def _get_or_create_wms_inventory(warehouse_id, location_id, product_id, stock_bucket='MAIN'):
    stock_bucket = (stock_bucket or 'MAIN').upper()
    if stock_bucket not in WMS_STOCK_BUCKETS:
        stock_bucket = 'MAIN'
    inv = WmsInventory.query.filter_by(
        location_id=location_id, product_id=product_id, stock_bucket=stock_bucket
    ).first()
    if not inv:
        inv = WmsInventory(
            warehouse_id=warehouse_id, location_id=location_id, product_id=product_id,
            stock_bucket=stock_bucket, on_hand_units=0, allocated_units=0, on_hand_pallets=0
        )
        db.session.add(inv)
        db.session.flush()
    return inv


@app.route('/wms/moves')
@login_required
@require_permission('wms:view')
def wms_moves():
    locations = (
        db.session.query(
            WmsLocation.id, WmsLocation.location_code, WmsLocation.location_type,
            WmsLocation.location, WmsLocation.box_number,
            WmsLocation.rack, WmsLocation.level, WmsLocation.pallet_position,
            WmsWarehouse.code.label('warehouse_code')
        )
        .join(WmsWarehouse, WmsLocation.warehouse_id == WmsWarehouse.id)
        .filter(WmsLocation.is_active == True)
        .order_by(WmsWarehouse.code, WmsLocation.location, WmsLocation.box_number, WmsLocation.location_code)
        .all()
    )
    def _loc_label(loc):
        loc_part = loc.location or (f"{loc.rack}-{loc.level}" if loc.rack and loc.level else None)
        box_part = loc.box_number or loc.pallet_position
        if loc_part and box_part:
            return f"{loc_part} | Caja {box_part} ({loc.location_type or '—'})"
        return f"{loc.warehouse_code} / {loc.location_code} ({loc.location_type or '—'})"
    location_options = [
        {'id': loc.id, 'label': _loc_label(loc)}
        for loc in locations
    ]

    valid_per_page = (25, 50, 100)
    moves_per_page = request.args.get('per_page', 25, type=int)
    if moves_per_page not in valid_per_page:
        moves_per_page = 25
    moves_total = WmsMoveRun.query.count()
    moves_total_pages = max(1, (moves_total + moves_per_page - 1) // moves_per_page)
    moves_page = max(1, min(request.args.get('page', 1, type=int), moves_total_pages))
    moves_start = (moves_page - 1) * moves_per_page

    recent_runs_q = (
        WmsMoveRun.query
        .order_by(WmsMoveRun.created_at.desc())
        .offset(moves_start)
        .limit(moves_per_page)
        .all()
    )
    runs_data = []
    for run in recent_runs_q:
        user = run.created_by
        runs_data.append({
            'id': run.id,
            'created_at': run.created_at.strftime('%Y-%m-%d %H:%M') if run.created_at else '',
            'user': user.username if user else '—',
            'total_lines': run.total_lines,
            'total_units': run.total_units,
            'note': run.note or '',
            'status': run.status,
        })

    return render_template(
        'wms_moves.html',
        locations=location_options,
        recent_runs=runs_data,
        moves_page=moves_page,
        moves_per_page=moves_per_page,
        moves_total=moves_total,
        moves_total_pages=moves_total_pages,
        moves_start=moves_start + 1,
        moves_end=min(moves_start + moves_per_page, moves_total),
    )


@app.route('/wms/moves/create', methods=['POST'])
@login_required
@require_permission('wms:view')
def wms_moves_create():
    try:
        file = request.files.get('file')
        lines_to_process = []

        if file and file.filename:
            fname = file.filename.lower()
            if not (fname.endswith('.csv') or fname.endswith('.xlsx') or fname.endswith('.xls')):
                flash('Formato no soportado. Usa .csv o .xlsx', 'danger')
                return redirect(url_for('wms_moves'))

            upload_dir = os.path.join(BASE_DIR, 'instance', 'uploads')
            os.makedirs(upload_dir, exist_ok=True)
            saved = os.path.join(upload_dir, f"wms_move_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{file.filename}")
            file.save(saved)

            try:
                if saved.endswith('.csv'):
                    df = pd.read_csv(saved, dtype=str)
                else:
                    df = pd.read_excel(saved, dtype=str)
            finally:
                try:
                    os.remove(saved)
                except:
                    pass

            df.columns = [str(c).strip().lower() for c in df.columns]
            required = {'sku', 'from_location', 'to_location', 'units'}
            if not required.issubset(set(df.columns)):
                flash(f'Archivo debe tener columnas: {", ".join(sorted(required))}', 'danger')
                return redirect(url_for('wms_moves'))

            for _, row in df.iterrows():
                sku = normalize_sku(str(row['sku']))
                from_loc = str(row['from_location']).strip()
                to_loc = str(row['to_location']).strip()
                try:
                    units = int(float(row['units']))
                except (ValueError, TypeError):
                    flash(f'Unidades inválidas para SKU {sku}', 'danger')
                    return redirect(url_for('wms_moves'))
                pallets = 0
                if 'pallets' in df.columns:
                    try:
                        p = row.get('pallets')
                        if pd.notna(p):
                            pallets = float(p)
                    except (ValueError, TypeError):
                        pass
                reason = ''
                if 'reason' in df.columns:
                    r = row.get('reason', '')
                    if pd.notna(r):
                        reason = str(r).strip()
                lines_to_process.append({
                    'sku': sku, 'from_location': from_loc, 'to_location': to_loc,
                    'units': units, 'pallets': pallets, 'reason': reason
                })
        else:
            sku = normalize_sku(request.form.get('sku', '').strip())
            from_loc_id = request.form.get('from_location_id', '').strip()
            to_loc_id = request.form.get('to_location_id', '').strip()
            try:
                units = int(request.form.get('units', 0))
            except (ValueError, TypeError):
                flash('Unidades inválidas.', 'danger')
                return redirect(url_for('wms_moves'))
            try:
                pallets = float(request.form.get('pallets', 0) or 0)
            except (ValueError, TypeError):
                pallets = 0
            reason = request.form.get('reason', '').strip()

            if not sku or not from_loc_id or not to_loc_id or units <= 0:
                flash('Completa todos los campos requeridos (SKU, origen, destino, unidades > 0).', 'warning')
                return redirect(url_for('wms_moves'))

            from_loc_obj = db.session.get(WmsLocation, int(from_loc_id))
            to_loc_obj = db.session.get(WmsLocation, int(to_loc_id))
            if not from_loc_obj or not to_loc_obj:
                flash('Ubicación origen o destino no encontrada.', 'danger')
                return redirect(url_for('wms_moves'))

            lines_to_process.append({
                'sku': sku, 'from_location': from_loc_obj.location_code,
                'to_location': to_loc_obj.location_code,
                'units': units, 'pallets': pallets, 'reason': reason,
                '_from_loc_obj': from_loc_obj, '_to_loc_obj': to_loc_obj,
            })

        if not lines_to_process:
            flash('No hay líneas para procesar.', 'warning')
            return redirect(url_for('wms_moves'))

        for line in lines_to_process:
            if line['units'] <= 0:
                flash(f"SKU {line['sku']}: unidades debe ser > 0.", 'danger')
                return redirect(url_for('wms_moves'))
            if line['pallets'] < 0:
                flash(f"SKU {line['sku']}: pallets no puede ser negativo.", 'danger')
                return redirect(url_for('wms_moves'))
            if line['from_location'] == line['to_location']:
                flash(f"SKU {line['sku']}: origen y destino no pueden ser iguales.", 'danger')
                return redirect(url_for('wms_moves'))

        sku_map = {}
        all_skus = list(set(l['sku'] for l in lines_to_process))
        for p in Product.query.filter(Product.sku.in_(all_skus)).all():
            sku_map[p.sku] = p
            sku_map[normalize_sku(p.sku)] = p
        for line in lines_to_process:
            if line['sku'] not in sku_map:
                flash(f"SKU {line['sku']} no existe en el catálogo.", 'danger')
                return redirect(url_for('wms_moves'))

        loc_cache = {}
        for loc in WmsLocation.query.filter(WmsLocation.is_active == True).all():
            loc_cache[loc.location_code.upper()] = loc

        for line in lines_to_process:
            if '_from_loc_obj' not in line:
                fl = loc_cache.get(line['from_location'].strip().upper())
                tl = loc_cache.get(line['to_location'].strip().upper())
                if not fl:
                    flash(f"Ubicación origen '{line['from_location']}' no encontrada o inactiva.", 'danger')
                    return redirect(url_for('wms_moves'))
                if not tl:
                    flash(f"Ubicación destino '{line['to_location']}' no encontrada o inactiva.", 'danger')
                    return redirect(url_for('wms_moves'))
                if fl.warehouse_id != tl.warehouse_id:
                    flash(f"SKU {line['sku']}: origen y destino deben pertenecer a la misma bodega.", 'danger')
                    return redirect(url_for('wms_moves'))
                line['_from_loc_obj'] = fl
                line['_to_loc_obj'] = tl
            else:
                fl = line['_from_loc_obj']
                tl = line['_to_loc_obj']
                if fl.warehouse_id != tl.warehouse_id:
                    flash(f"SKU {line['sku']}: origen y destino deben pertenecer a la misma bodega.", 'danger')
                    return redirect(url_for('wms_moves'))

        note = request.form.get('note', '').strip()
        move_run = WmsMoveRun(
            created_by_user_id=current_user.id if current_user.is_authenticated else None,
            note=note or None,
            status='POSTED',
            total_lines=len(lines_to_process),
            total_units=sum(l['units'] for l in lines_to_process),
        )
        db.session.add(move_run)
        db.session.flush()

        now = datetime.utcnow()
        for line in lines_to_process:
            fl = line['_from_loc_obj']
            tl = line['_to_loc_obj']
            product = sku_map[line['sku']]
            units = line['units']
            pallets = line['pallets']

            from_inv = _get_or_create_wms_inventory(fl.warehouse_id, fl.id, product.id)
            avail = (from_inv.on_hand_units or 0) - (from_inv.allocated_units or 0)
            if avail < units:
                db.session.rollback()
                flash(f"SKU {line['sku']} en {fl.location_code}: stock disponible insuficiente ({avail} disponible, {units} solicitado).", 'danger')
                return redirect(url_for('wms_moves'))

            if pallets > 0 and (from_inv.on_hand_pallets or 0) < pallets:
                db.session.rollback()
                flash(f"SKU {line['sku']} en {fl.location_code}: pallets insuficientes ({from_inv.on_hand_pallets or 0} disponible, {pallets} solicitado).", 'danger')
                return redirect(url_for('wms_moves'))

            to_inv = _get_or_create_wms_inventory(tl.warehouse_id, tl.id, product.id)

            from_inv.on_hand_units -= units
            to_inv.on_hand_units += units
            if pallets > 0:
                from_inv.on_hand_pallets = (from_inv.on_hand_pallets or 0) - pallets
                to_inv.on_hand_pallets = (to_inv.on_hand_pallets or 0) + pallets
            from_inv.updated_at = now
            to_inv.updated_at = now

            ml = WmsMoveLine(
                move_run_id=move_run.id,
                from_location_id=fl.id,
                to_location_id=tl.id,
                product_id=product.id,
                units=units,
                pallets=pallets if pallets > 0 else None,
                reason=line.get('reason') or None,
                created_at=now,
            )
            db.session.add(ml)

            ref_id = str(move_run.id)
            db.session.add(WmsInventoryEvent(
                event_type='MOVE', ref_type='WmsMoveRun', ref_id=ref_id,
                warehouse_id=fl.warehouse_id, location_id=fl.id, product_id=product.id,
                delta_units=-units, delta_pallets=(-pallets if pallets > 0 else 0),
                note=f"Move out to {tl.location_code}", created_at=now,
            ))
            db.session.add(WmsInventoryEvent(
                event_type='MOVE', ref_type='WmsMoveRun', ref_id=ref_id,
                warehouse_id=tl.warehouse_id, location_id=tl.id, product_id=product.id,
                delta_units=units, delta_pallets=(pallets if pallets > 0 else 0),
                note=f"Move in from {fl.location_code}", created_at=now,
            ))

        db.session.commit()
        flash(f"Move posted: #{move_run.id} — {move_run.total_units} unidades en {move_run.total_lines} línea(s).", 'success')
        return redirect(url_for('wms_moves'))

    except Exception as e:
        db.session.rollback()
        flash(f'Error al procesar movimiento: {str(e)[:200]}', 'danger')
        return redirect(url_for('wms_moves'))


@app.route('/wms/moves/<int:move_id>')
@login_required
@require_permission('wms:view')
def wms_move_detail(move_id):
    run = db.session.get(WmsMoveRun, move_id)
    if not run:
        flash('Movimiento no encontrado.', 'warning')
        return redirect(url_for('wms_moves'))

    lines = (
        db.session.query(
            WmsMoveLine,
            Product.sku,
            Product.name.label('product_name'),
        )
        .join(Product, WmsMoveLine.product_id == Product.id)
        .filter(WmsMoveLine.move_run_id == move_id)
        .all()
    )

    lines_data = []
    for ml, sku, pname in lines:
        fl = db.session.get(WmsLocation, ml.from_location_id)
        tl = db.session.get(WmsLocation, ml.to_location_id)
        lines_data.append({
            'sku': sku,
            'product_name': pname,
            'from_location': fl.location_code if fl else '?',
            'to_location': tl.location_code if tl else '?',
            'units': ml.units,
            'pallets': ml.pallets,
            'reason': ml.reason or '',
        })

    run_data = {
        'id': run.id,
        'created_at': run.created_at.strftime('%Y-%m-%d %H:%M') if run.created_at else '',
        'user': run.created_by.username if run.created_by else '—',
        'note': run.note or '',
        'status': run.status,
        'total_lines': run.total_lines,
        'total_units': run.total_units,
    }

    return render_template('wms_move_detail.html', run=run_data, lines=lines_data)


@app.route('/wms/waves/<int:wave_id>')
@login_required
@require_permission('wms:view')
def wms_wave_detail(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Pick Wave no encontrada.', 'warning')
        return redirect(url_for('planner'))

    plan = wave.plan
    tasks = (
        db.session.query(WmsPickTask)
        .filter(WmsPickTask.wave_id == wave_id)
        .order_by(WmsPickTask.sku)
        .all()
    )

    reservations_raw = (
        db.session.query(WmsPickReservation)
        .filter(WmsPickReservation.wave_id == wave_id)
        .order_by(WmsPickReservation.task_id, WmsPickReservation.id)
        .all()
    )
    res_by_task = {}
    for res in reservations_raw:
        loc_code = res.location_code
        if not loc_code:
            loc_obj = db.session.get(WmsLocation, res.location_id)
            loc_code = loc_obj.location_code if loc_obj else f'LOC-{res.location_id}'
        res_by_task.setdefault(res.task_id, []).append({
            'id': res.id,
            'location_code': loc_code,
            'qty_reserved': res.qty_reserved,
            'qty_picked': res.qty_picked or 0,
            'status': res.status or 'OPEN',
        })

    issues_raw = (
        db.session.query(WmsPickIssue)
        .filter(WmsPickIssue.wave_id == wave_id)
        .order_by(WmsPickIssue.task_id, WmsPickIssue.id)
        .all()
    )
    issues_by_task = {}
    for iss in issues_raw:
        issues_by_task.setdefault(iss.task_id, []).append({
            'id': iss.id,
            'location_code': iss.location_code or '—',
            'missing_qty': iss.missing_qty,
            'reason_code': iss.reason_code,
            'operator_note': iss.operator_note or '',
            'created_at': iss.created_at.strftime('%d/%m %H:%M') if iss.created_at else '',
        })

    total_requested = sum(t.qty_requested for t in tasks)
    total_reserved = sum(
        sum(r['qty_reserved'] for r in res_by_task.get(t.id, []))
        for t in tasks
    )
    fulfillment_pct = round(total_reserved / total_requested * 100, 1) if total_requested > 0 else 0

    tasks_data = []
    for t in tasks:
        task_reservations = res_by_task.get(t.id, [])
        task_reserved = sum(r['qty_reserved'] for r in task_reservations)
        task_issues = issues_by_task.get(t.id, [])
        tasks_data.append({
            'id': t.id,
            'sku': t.sku,
            'product_name': t.product_name or (t.product.name if t.product else t.sku),
            'qty_requested': t.qty_requested,
            'qty_reserved': task_reserved,
            'qty_picked': t.qty_picked or 0,
            'short_qty': t.short_qty or 0,
            'shortage': max(0, t.qty_requested - task_reserved),
            'status': t.status,
            'note': t.note,
            'location_hint': t.location_hint,
            'reservations': task_reservations,
            'issues': task_issues,
        })

    can_operate = current_user.has_permission('planner:operate') or current_user.has_permission('wms:view')
    can_manage = current_user.has_permission('planner:manage') or current_user.has_permission('admin:users')
    fully_reserved = all(td['shortage'] == 0 for td in tasks_data)
    has_issues = bool(issues_raw)

    # WEB-FALLBACK detection: any reservation in this wave has location_code == WEB-FALLBACK
    has_web_fallback = any(
        r['location_code'] == 'WEB-FALLBACK'
        for task_res in res_by_task.values()
        for r in task_res
    )

    # Operators for assignment (users with wms:pick)
    operators = get_assignable_pickers() if can_manage else []

    return render_template(
        'wms_wave_detail.html',
        wave=wave,
        plan=plan,
        tasks=tasks_data,
        total_skus=len(tasks),
        total_requested=total_requested,
        total_reserved=total_reserved,
        fulfillment_pct=fulfillment_pct,
        can_operate=can_operate,
        can_manage=can_manage,
        fully_reserved=fully_reserved,
        has_issues=has_issues,
        issue_reasons=WMS_PICK_ISSUE_REASONS,
        has_web_fallback=has_web_fallback,
        operators=operators,
    )


def _wms_check_priority_gating(wave):
    if wave.urgency_level == 'URGENT':
        return True, None
    urgent_active = db.session.query(WmsPickWave).filter(
        WmsPickWave.urgency_level == 'URGENT',
        WmsPickWave.status.in_(WMS_WAVE_ACTIVE_STATUSES),
        WmsPickWave.id != wave.id
    ).first()
    if urgent_active:
        return False, f'Hay wave(s) URGENTE(s) pendientes (#{urgent_active.id}). Resuelva primero las urgentes.'
    return True, None


def _wms_update_wave_counters(wave):
    tasks = wave.tasks.all()
    wave.picked_lines = sum(1 for t in tasks if t.status in ('PICKED', 'SHORT'))
    wave.picked_units = sum(t.qty_picked for t in tasks)
    wave.short_lines = sum(1 for t in tasks if t.status == 'SHORT')
    wave.short_units = sum(t.short_qty for t in tasks)


def _wms_rollup_operator_kpi(user_id, work_date):
    waves = db.session.query(WmsPickWave).filter(
        WmsPickWave.assigned_to == user_id,
        WmsPickWave.status.in_(('PICKED', 'CLOSED', 'DONE')),
        func.date(WmsPickWave.pick_finished_at) == work_date
    ).all()
    if not waves:
        db.session.query(WmsOperatorKpiDaily).filter_by(user_id=user_id, work_date=work_date).delete()
        return
    total_seconds = 0
    total_units = 0
    total_lines = 0
    short_units = 0
    short_lines = 0
    for w in waves:
        if w.pick_started_at and w.pick_finished_at:
            total_seconds += int((w.pick_finished_at - w.pick_started_at).total_seconds())
        total_units += w.picked_units + w.short_units
        total_lines += w.total_lines
        short_units += w.short_units
        short_lines += w.short_lines
    hours = total_seconds / 3600.0 if total_seconds > 0 else 0
    kpi = db.session.query(WmsOperatorKpiDaily).filter_by(user_id=user_id, work_date=work_date).first()
    if not kpi:
        kpi = WmsOperatorKpiDaily(user_id=user_id, work_date=work_date)
        db.session.add(kpi)
    kpi.waves_completed = len(waves)
    kpi.total_pick_seconds = total_seconds
    kpi.total_units = total_units
    kpi.total_lines = total_lines
    kpi.short_units = short_units
    kpi.short_lines = short_lines
    kpi.units_per_hour = round(total_units / hours, 1) if hours > 0 else 0
    kpi.lines_per_hour = round(total_lines / hours, 1) if hours > 0 else 0
    kpi.accuracy_rate = round(1 - (short_units / max(total_units, 1)), 4)


def get_next_mobile_pick_reservation(wave_id):
    """Return the next OPEN or PARTIAL reservation for a wave (mobile picking order by sequence_order)."""
    tasks = (
        db.session.query(WmsPickTask)
        .filter_by(wave_id=wave_id)
        .filter(WmsPickTask.status.in_(('OPEN', 'PENDING', 'IN_PROGRESS')))
        .order_by(WmsPickTask.id)
        .all()
    )
    task_ids = [t.id for t in tasks]
    if not task_ids:
        return None
    res = (
        db.session.query(WmsPickReservation)
        .filter(WmsPickReservation.wave_id == wave_id)
        .filter(WmsPickReservation.task_id.in_(task_ids))
        .filter(WmsPickReservation.status.in_(('OPEN', 'PARTIAL')))
        .order_by(WmsPickReservation.sequence_order, WmsPickReservation.id)
        .first()
    )
    return res


def _mobile_wave_summary(wave):
    """Return dict with counters for mobile completion screen."""
    tasks = wave.tasks.all()
    return {
        'picked_units': wave.picked_units or 0,
        'short_units': wave.short_units or 0,
        'total_units': wave.total_units or 0,
        'total_lines': wave.total_lines or 0,
        'picked_lines': wave.picked_lines or 0,
        'short_lines': wave.short_lines or 0,
        'tasks_done': sum(1 for t in tasks if t.status == 'DONE'),
        'tasks_short': sum(1 for t in tasks if t.status == 'SHORT'),
        'tasks_total': len(tasks),
    }


@app.route('/wms/waves')
@login_required
@require_permission('wms:view')
def wms_waves_list():
    status_filter = request.args.get('status', '')
    urgency_filter = request.args.get('urgency', '')
    source_filter = request.args.get('source', '')
    q = db.session.query(WmsPickWave).order_by(WmsPickWave.priority_rank, WmsPickWave.created_at.desc())
    if status_filter:
        q = q.filter(WmsPickWave.status == status_filter)
    if urgency_filter:
        q = q.filter(WmsPickWave.urgency_level == urgency_filter)
    if source_filter:
        q = q.filter(WmsPickWave.wave_source == source_filter)

    valid_per_page = (25, 50, 100)
    waves_per_page = request.args.get('per_page', 25, type=int)
    if waves_per_page not in valid_per_page:
        waves_per_page = 25
    waves_total = q.count()
    waves_total_pages = max(1, (waves_total + waves_per_page - 1) // waves_per_page)
    waves_page = max(1, min(request.args.get('page', 1, type=int), waves_total_pages))
    waves_start = (waves_page - 1) * waves_per_page

    waves = q.offset(waves_start).limit(waves_per_page).all()
    operators = get_assignable_pickers()
    return render_template(
        'wms_waves.html',
        waves=waves,
        operators=operators,
        status_filter=status_filter,
        urgency_filter=urgency_filter,
        source_filter=source_filter,
        waves_page=waves_page,
        waves_per_page=waves_per_page,
        waves_total=waves_total,
        waves_total_pages=waves_total_pages,
        waves_start=waves_start + 1,
        waves_end=min(waves_start + waves_per_page, waves_total),
    )


@app.route('/wms/manual-waves/new', methods=['GET', 'POST'])
@login_required
@require_permission('wms:moves')
def wms_manual_wave_new():
    """Create a manual WMS pick wave (WEB or MANUAL_OTHER), no Distribution Plan required."""
    all_warehouses = [r[0] for r in db.session.query(WmsWarehouse.code).order_by(WmsWarehouse.code).all()]
    bucket_values = list(WMS_STOCK_BUCKETS)

    if request.method == 'GET':
        return render_template('wms_manual_wave_new.html',
                               all_warehouses=all_warehouses,
                               bucket_values=bucket_values)

    errors = []
    wave_type = request.form.get('wave_type', 'MANUAL_WEB').strip()
    external_ref = request.form.get('external_reference', '').strip()
    priority = request.form.get('priority', 'MEDIUM').strip()
    obs = request.form.get('observation', '').strip()
    customer_name_input = request.form.get('customer_name', '').strip()
    src_bucket = request.form.get('source_stock_bucket', '').strip().upper() or (
        'WEB' if wave_type == 'MANUAL_WEB' else 'MAIN'
    )
    if src_bucket not in ('MAIN', 'WEB'):
        src_bucket = 'WEB' if wave_type == 'MANUAL_WEB' else 'MAIN'
    # backward-compat alias — some templates still send source_warehouse_code
    src_wh = src_bucket

    if wave_type not in ('MANUAL_WEB', 'MANUAL_OTHER'):
        wave_type = 'MANUAL_WEB'
    if wave_type == 'MANUAL_WEB' and not external_ref:
        errors.append('Referencia externa requerida para Venta Web.')
    if priority not in ('LOW', 'MEDIUM', 'URGENT'):
        priority = 'MEDIUM'

    lines_raw = []
    file = request.files.get('file')
    if file and file.filename:
        import io
        fname = file.filename.lower()
        app.logger.debug(f"[MANUAL_WAVE] upload received file={file.filename}")
        try:
            raw_bytes = file.read()
            if fname.endswith('.csv'):
                # dtype=str preserves leading zeros — SKU must never be numeric
                df_upload = pd.read_csv(io.BytesIO(raw_bytes), dtype=str)
            else:
                df_upload = pd.read_excel(io.BytesIO(raw_bytes), dtype=str)
            df_upload.columns = [c.strip().lower() for c in df_upload.columns]
            app.logger.debug(f"[MANUAL_WAVE] parsed rows={len(df_upload)} columns={list(df_upload.columns)}")
            # Ensure SKU column is always pure string (belt-and-suspenders after dtype=str)
            if 'sku' in df_upload.columns:
                df_upload['sku'] = df_upload['sku'].astype(str).str.strip()
            # Accept 'qty' or 'cantidad' as aliases for 'quantity'
            if 'quantity' not in df_upload.columns:
                for alias in ('qty', 'cantidad', 'units', 'unidades'):
                    if alias in df_upload.columns:
                        df_upload = df_upload.rename(columns={alias: 'quantity'})
                        break
            if 'sku' not in df_upload.columns or 'quantity' not in df_upload.columns:
                missing = [c for c in ('sku', 'quantity') if c not in df_upload.columns]
                errors.append(f'El archivo no contiene columnas válidas: {", ".join(missing)}. Columnas encontradas: {", ".join(df_upload.columns.tolist())}')
            else:
                skipped = 0
                for _, row in df_upload.iterrows():
                    raw_sku = str(row.get('sku', '')).strip()
                    # normalize_sku handles float-like ("12345.0"→"12345"), sci-notation,
                    # NaN strings, and preserves leading zeros on valid string SKUs
                    norm_sku = normalize_sku(raw_sku)
                    if norm_sku != raw_sku:
                        app.logger.debug(f"[MANUAL_WAVE] raw sku={raw_sku!r} normalized sku={norm_sku!r}")
                    try:
                        qty_val = int(float(str(row.get('quantity', 0)).replace(',', '.')))
                    except (ValueError, TypeError):
                        qty_val = 0
                    if norm_sku and qty_val > 0:
                        lines_raw.append({'sku': norm_sku, 'qty': qty_val})
                    else:
                        skipped += 1
                app.logger.debug(f"[MANUAL_WAVE] valid lines={len(lines_raw)} skipped={skipped}")
                if not lines_raw:
                    errors.append('No se encontraron líneas válidas en el archivo. Verifica que las columnas sku y quantity tengan datos.')
        except Exception as e:
            app.logger.warning(f"[MANUAL_WAVE] file parse error: {e}")
            errors.append(f'Error al leer archivo: {e}')
    else:
        skus_form = request.form.getlist('sku[]')
        qtys_form = request.form.getlist('qty[]')
        app.logger.debug(f"[MANUAL_WAVE] manual entry skus={len(skus_form)}")
        for sku_val, qty_str in zip(skus_form, qtys_form):
            sku_val = sku_val.strip()
            try:
                qty_val = int(qty_str)
            except (ValueError, TypeError):
                qty_val = 0
            if sku_val and qty_val > 0:
                lines_raw.append({'sku': sku_val, 'qty': qty_val})

    agg_by_sku = {}
    for ln in lines_raw:
        s = normalize_sku(ln['sku'])
        agg_by_sku[s] = agg_by_sku.get(s, 0) + ln['qty']

    if not agg_by_sku and not errors:
        errors.append('No hay líneas válidas. Agrega al menos un SKU con cantidad.')
        app.logger.warning("[MANUAL_WAVE] no valid lines after parsing")

    if errors:
        return render_template('wms_manual_wave_new.html', errors=errors,
                               wave_type=wave_type, external_ref=external_ref,
                               priority=priority, obs=obs, customer_name=customer_name_input,
                               src_wh=src_bucket, src_bucket=src_bucket,
                               all_warehouses=all_warehouses, bucket_values=bucket_values)

    resolved_lines = []
    unknown_skus = []
    for sku_norm, qty in agg_by_sku.items():
        product = db.session.query(Product).filter(
            func.lower(Product.sku) == sku_norm.lower()
        ).first()
        if not product:
            unknown_skus.append(sku_norm)
            product = Product(sku=sku_norm, name=sku_norm, eligible_for_distribution=True, is_on_hold=False)
            db.session.add(product)
            db.session.flush()
            app.logger.debug(f"[MANUAL_WAVE] created stub product sku={sku_norm}")
        resolved_lines.append({
            'product_id': product.id,
            'sku': product.sku,
            'product_name': product.name,
            'qty': qty,
        })

    try:
        channel = 'WEB' if wave_type == 'MANUAL_WEB' else None
        wave, total_req, total_res = create_manual_pick_wave(
            wave_source=wave_type,
            lines=resolved_lines,
            priority=priority,
            external_reference=external_ref or None,
            customer_name=customer_name_input or None,
            channel=channel,
            note=obs or None,
            source_stock_bucket=src_bucket,
            user=current_user,
        )
        db.session.commit()
        app.logger.info(f"[MANUAL_WAVE] wave created id={wave.id} status={wave.status} bucket={src_bucket} lines={len(resolved_lines)} req={total_req} res={total_res}")
        msg = f'Ola de picking creada correctamente (#{wave.id}). SKUs: {len(resolved_lines)}, unidades solicitadas: {total_req}, reservadas: {total_res}.'
        if unknown_skus:
            msg += f' SKUs nuevos (stub): {", ".join(unknown_skus[:5])}.'
        flash(msg, 'success' if wave.status != 'NEEDS_REVIEW' else 'warning')
        return redirect(url_for('wms_wave_detail', wave_id=wave.id))
    except Exception as e:
        db.session.rollback()
        errors.append(f'Error al crear la ola: {e}')
        return render_template('wms_manual_wave_new.html', errors=errors,
                               wave_type=wave_type, external_ref=external_ref,
                               priority=priority, obs=obs, customer_name=customer_name_input,
                               src_wh=src_bucket, src_bucket=src_bucket,
                               all_warehouses=all_warehouses, bucket_values=bucket_values)


def get_assignable_pickers():
    """Return active users whose role grants the wms:pick permission, sorted by username.
    Uses RBAC permission check — not legacy role text fields.
    """
    all_active = db.session.query(User).filter(User.is_active.is_(True)).order_by(User.username).all()
    pickers = [u for u in all_active if u.has_permission('wms:pick')]
    print(f"[WMS] assignable pickers found: {len(pickers)}")
    for u in pickers:
        print(f"[WMS] picker candidate user={u.username} role={u.role_display}")
    return pickers


@app.route('/wms/waves/<int:wave_id>/assign', methods=['POST'])
@login_required
@require_permission('wms:view')
def wms_wave_assign(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Wave no encontrada.', 'warning')
        return redirect(url_for('wms_waves_list'))
    print(f"[WMS] assign picker requested wave={wave_id} source={wave.wave_source} status={wave.status}")
    _assignable_statuses = ('READY_TO_ASSIGN', 'ASSIGNED', 'RELEASED', 'NEEDS_REVIEW')
    if wave.status not in _assignable_statuses:
        flash(f'No se puede asignar wave en estado {wave.status}.', 'warning')
        return redirect(url_for('wms_waves_list'))
    allowed, msg = _wms_check_priority_gating(wave)
    if not allowed:
        flash(msg, 'danger')
        return redirect(url_for('wms_waves_list'))
    operator_id = request.form.get('operator_id', type=int)
    if not operator_id:
        flash('Seleccione un operador.', 'warning')
        return redirect(url_for('wms_waves_list'))
    operator = db.session.get(User, operator_id)
    if not operator:
        flash('Operador no encontrado.', 'danger')
        return redirect(url_for('wms_waves_list'))
    if not operator.has_permission('wms:pick'):
        flash(f'{operator.username} no tiene el permiso de picking requerido (wms:pick).', 'danger')
        return redirect(url_for('wms_waves_list'))
    old_operator = wave.assigned_to
    wave.assigned_to = operator_id
    wave.assigned_at = datetime.utcnow()
    # Advance to ASSIGNED only for non-exception statuses; preserve NEEDS_REVIEW shortage signal
    if wave.status in ('READY_TO_ASSIGN', 'RELEASED'):
        wave.status = 'ASSIGNED'
    # ASSIGNED stays ASSIGNED (re-assign), NEEDS_REVIEW stays NEEDS_REVIEW (picker change only)
    db.session.commit()
    action_str = 'reasignada' if old_operator else 'asignada'
    print(f"[WMS] picker assigned wave={wave_id} user={operator.username} "
          f"source={wave.wave_source} new_status={wave.status}")
    log_audit(action='wms.wave.assign', entity_type='wms_pick_wave', entity_id=wave.id,
              status='success',
              message=f'Wave #{wave.id} ({wave.wave_source}) {action_str} a {operator.username}')
    try:
        event_t = 'PICKER_REASSIGNED' if old_operator else 'PICKER_ASSIGNED'
        sync_plan_from_wave(wave.id, event_type=event_t, actor_user_id=current_user.id,
                            note=f'Asignado desde WMS a {operator.username}')
        print(f"[PLANNER-WMS] assignment mirrored wave={wave_id} source={wave.wave_source}")
    except Exception as _e:
        print(f"[PLANNER-WMS] WARNING: sync on wave assign failed: {_e}")
    flash(f'Wave #{wave.id} {action_str} a {operator.username}', 'success')
    # Redirect back to wave detail if that was the referrer, otherwise waves list
    next_url = request.form.get('next', '')
    if next_url == 'detail':
        return redirect(url_for('wms_wave_detail', wave_id=wave_id))
    return redirect(url_for('wms_waves_list'))


@app.route('/wms/my-waves')
@login_required
@require_permission('wms:view')
def wms_my_waves():
    waves = db.session.query(WmsPickWave).filter(
        WmsPickWave.assigned_to == current_user.id,
        WmsPickWave.status.in_(('ASSIGNED', 'IN_PROGRESS'))
    ).order_by(WmsPickWave.priority_rank, WmsPickWave.created_at).all()
    return render_template('wms_my_waves.html', waves=waves)


@app.route('/wms/waves/<int:wave_id>/start_picking', methods=['POST'])
@login_required
@require_permission('wms:view')
def wms_wave_start_picking(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Pick Wave no encontrada.', 'warning')
        return redirect(url_for('wms_my_waves'))
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        flash('Esta wave no está asignada a usted.', 'danger')
        return redirect(url_for('wms_my_waves'))
    if wave.status not in ('ASSIGNED',):
        flash(f'Solo se puede iniciar picking en waves ASIGNADAS (actual: {wave.status})', 'warning')
        return redirect(url_for('wms_wave_pick', wave_id=wave_id))
    allowed, msg = _wms_check_priority_gating(wave)
    if not allowed:
        flash(msg, 'danger')
        return redirect(url_for('wms_my_waves'))
    wave.status = 'IN_PROGRESS'
    wave.pick_started_at = datetime.utcnow()
    db.session.commit()
    log_audit(action='wms.wave.start_picking', entity_type='wms_pick_wave', entity_id=wave.id,
              status='success', message=f'Pick Wave #{wave.id} iniciada por {current_user.username}')
    flash(f'Pick Wave #{wave.id} — picking iniciado', 'success')
    return redirect(url_for('wms_wave_pick', wave_id=wave_id))


@app.route('/wms/waves/<int:wave_id>/pick', methods=['GET'])
@login_required
@require_permission('wms:view')
def wms_wave_pick(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Pick Wave no encontrada.', 'warning')
        return redirect(url_for('wms_my_waves'))
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        flash('Esta wave no está asignada a usted.', 'danger')
        return redirect(url_for('wms_my_waves'))
    if wave.status not in ('IN_PROGRESS',):
        flash('La wave no está en progreso.', 'warning')
        return redirect(url_for('wms_wave_detail', wave_id=wave_id))
    tasks = wave.tasks.order_by(WmsPickTask.sku).all()
    done_count = sum(1 for t in tasks if t.status in ('PICKED', 'SHORT'))
    total_count = len(tasks)
    progress_pct = round(done_count / total_count * 100) if total_count > 0 else 0
    all_done = all(t.status != 'PENDING' for t in tasks) and total_count > 0
    return render_template('wms_pick.html', wave=wave, tasks=tasks,
                           done_count=done_count, total_count=total_count,
                           progress_pct=progress_pct, all_done=all_done)


@app.route('/wms/waves/<int:wave_id>/pick_task/<int:task_id>', methods=['POST'])
@login_required
@require_permission('wms:view')
def wms_wave_pick_task(wave_id, task_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave or wave.status != 'IN_PROGRESS':
        flash('Wave no disponible para picking.', 'warning')
        return redirect(url_for('wms_my_waves'))
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        flash('No autorizado.', 'danger')
        return redirect(url_for('wms_my_waves'))
    task = db.session.get(WmsPickTask, task_id)
    if not task or task.wave_id != wave_id:
        flash('Tarea no encontrada.', 'warning')
        return redirect(url_for('wms_wave_pick', wave_id=wave_id))
    picked = request.form.get('picked_qty', type=int)
    if picked is None or picked < 0:
        picked = 0
    if picked > task.qty_requested:
        picked = task.qty_requested
    task.qty_picked = picked
    task.short_qty = max(0, task.qty_requested - picked)
    task.updated_at = datetime.utcnow()
    if picked == task.qty_requested:
        task.status = 'PICKED'
    elif picked == 0:
        task.status = 'SHORT'
    else:
        task.status = 'SHORT'
    _wms_update_wave_counters(wave)
    db.session.commit()
    return redirect(url_for('wms_wave_pick', wave_id=wave_id))


@app.route('/wms/waves/<int:wave_id>/finish_picking', methods=['POST'])
@login_required
@require_permission('wms:view')
def wms_wave_finish_picking(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Pick Wave no encontrada.', 'warning')
        return redirect(url_for('wms_my_waves'))
    if wave.status not in ('IN_PROGRESS',):
        flash(f'Solo se puede finalizar picking en waves EN PROGRESO (actual: {wave.status})', 'warning')
        return redirect(url_for('wms_wave_detail', wave_id=wave_id))
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        flash('No autorizado.', 'danger')
        return redirect(url_for('wms_my_waves'))

    tasks = wave.tasks.all()
    pending = [t for t in tasks if t.status == 'PENDING']
    if pending:
        flash(f'No se puede finalizar: {len(pending)} tarea(s) sin registrar. Complete todas las líneas primero.', 'danger')
        return redirect(url_for('wms_wave_pick', wave_id=wave_id))

    wh = (db.session.query(WmsWarehouse).filter_by(code='MAIN').first() or
          db.session.query(WmsWarehouse).filter_by(code=wave.source_warehouse_code).first())

    picked_by_product = {}
    for t in tasks:
        picked_by_product[t.product_id] = picked_by_product.get(t.product_id, 0) + (t.qty_picked or 0)

    reservations = wave.reservations.all()
    res_by_product = {}
    for res in reservations:
        res_by_product.setdefault(res.product_id, []).append(res)

    for product_id, product_reservations in res_by_product.items():
        actual_picked = picked_by_product.get(product_id, 0)
        remaining_to_deduct = actual_picked

        for res in product_reservations:
            if remaining_to_deduct <= 0:
                deduct_from_this = 0
            else:
                deduct_from_this = min(res.qty_reserved, remaining_to_deduct)
                remaining_to_deduct -= deduct_from_this

            release_back = res.qty_reserved - deduct_from_this

            _res_bucket = (res.stock_bucket or 'MAIN').upper()
            inv = (
                db.session.query(WmsInventory)
                .filter_by(location_id=res.location_id, product_id=res.product_id, stock_bucket=_res_bucket)
                .first()
            )
            if inv:
                inv.on_hand_units = max(0, (inv.on_hand_units or 0) - deduct_from_this)
                inv.allocated_units = max(0, (inv.allocated_units or 0) - res.qty_reserved)
                inv.updated_at = datetime.utcnow()

            if deduct_from_this > 0:
                db.session.add(WmsInventoryEvent(
                    event_type='PICK_CONFIRM',
                    ref_type='pick_wave',
                    ref_id=str(wave.id),
                    warehouse_id=wh.id,
                    location_id=res.location_id,
                    product_id=res.product_id,
                    delta_units=-deduct_from_this,
                    delta_pallets=0,
                    note=f"Picking confirmado: -{deduct_from_this} uds desde wave #{wave.id}"
                ))
            if release_back > 0:
                db.session.add(WmsInventoryEvent(
                    event_type='PICK_SHORT',
                    ref_type='pick_wave',
                    ref_id=str(wave.id),
                    warehouse_id=wh.id,
                    location_id=res.location_id,
                    product_id=res.product_id,
                    delta_units=0,
                    delta_pallets=0,
                    note=f"Liberado por short: +{release_back} uds reserva devuelta wave #{wave.id}"
                ))

    _wms_update_wave_counters(wave)
    wave.status = 'PICKED'
    wave.pick_finished_at = datetime.utcnow()
    db.session.commit()

    try:
        _wms_rollup_operator_kpi(wave.assigned_to, date.today())
        db.session.commit()
    except Exception:
        db.session.rollback()

    log_audit(action='wms.wave.finish_picking', entity_type='wms_pick_wave', entity_id=wave.id,
              status='success', message=f'Pick Wave #{wave.id} finalizada — stock descontado')
    flash(f'Pick Wave #{wave.id} finalizada — stock descontado del inventario WMS', 'success')
    return redirect(url_for('wms_wave_detail', wave_id=wave_id))


@app.route('/wms/waves/<int:wave_id>/close', methods=['POST'])
@login_required
@require_permission('wms:view')
def wms_wave_close(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Wave no encontrada.', 'warning')
        return redirect(url_for('wms_waves_list'))
    if wave.status not in ('PICKED', 'DONE'):
        flash(f'Solo se pueden cerrar waves con estado PICKED (actual: {wave.status}).', 'warning')
        return redirect(url_for('wms_wave_detail', wave_id=wave_id))
    wave.status = 'CLOSED'
    wave.closed_at = datetime.utcnow()
    db.session.commit()

    try:
        if wave.assigned_to and wave.pick_finished_at:
            _wms_rollup_operator_kpi(wave.assigned_to, wave.pick_finished_at.date())
            db.session.commit()
    except Exception:
        db.session.rollback()

    try:
        sync_plan_from_wave(wave.id, event_type='WAVE_CLOSED', actor_user_id=current_user.id)
    except Exception as _e:
        print(f"[PLANNER-WMS] WARNING: sync on wave close failed: {_e}")

    log_audit(action='wms.wave.close', entity_type='wms_pick_wave', entity_id=wave.id,
              status='success', message=f'Wave #{wave.id} cerrada')
    flash(f'Wave #{wave.id} cerrada exitosamente.', 'success')
    return redirect(url_for('wms_waves_list'))


def _wms_recompute_task_reservations(task):
    reservations = (
        db.session.query(WmsPickReservation)
        .filter_by(task_id=task.id)
        .order_by(WmsPickReservation.id)
        .all()
    )
    remaining_to_alloc = task.qty_picked or 0
    for res in reservations:
        can_alloc = min(res.qty_reserved, remaining_to_alloc)
        res.qty_picked = can_alloc
        remaining_to_alloc -= can_alloc
        if res.qty_picked >= res.qty_reserved:
            res.status = 'PICKED'
        elif res.qty_picked > 0:
            res.status = 'PARTIAL'
        else:
            res.status = 'OPEN'
        res.updated_at = datetime.utcnow()


@app.route('/api/wms/waves/<int:wave_id>/start', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_wave_start(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        return jsonify({'error': 'Wave no encontrada'}), 404
    if wave.status != 'ASSIGNED':
        return jsonify({'error': f'Solo se puede iniciar picking en estado ASSIGNED (actual: {wave.status})'}), 400
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403
    allowed, msg = _wms_check_priority_gating(wave)
    if not allowed:
        return jsonify({'error': msg}), 400
    wave.status = 'IN_PROGRESS'
    wave.pick_started_at = datetime.utcnow()
    db.session.commit()
    print(f"[WMS] wave {wave_id} iniciada por operador {current_user.username}")
    try:
        sync_plan_from_wave(wave_id, event_type='PICKING_STARTED', actor_user_id=current_user.id)
    except Exception as _e:
        print(f"[PLANNER-WMS] WARNING: sync on wave start failed: {_e}")
    return jsonify({'ok': True, 'status': wave.status})


@app.route('/api/wms/tasks/<int:task_id>/pick', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_task_pick(task_id):
    task = db.session.get(WmsPickTask, task_id)
    if not task:
        return jsonify({'error': 'Tarea no encontrada'}), 404

    wave = db.session.get(WmsPickWave, task.wave_id)
    if not wave or wave.status not in ('IN_PROGRESS', 'NEEDS_REVIEW'):
        return jsonify({'error': 'La wave no está activa (IN_PROGRESS / NEEDS_REVIEW)'}), 400
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403

    data = request.get_json(silent=True) or {}
    picked_qty = data.get('picked_qty')
    note = data.get('note', '')
    if picked_qty is None:
        return jsonify({'error': 'picked_qty requerido'}), 400
    try:
        picked_qty = int(picked_qty)
    except (ValueError, TypeError):
        return jsonify({'error': 'picked_qty debe ser entero'}), 400
    if picked_qty < 0:
        return jsonify({'error': 'picked_qty no puede ser negativo'}), 400

    remaining_capacity = (task.qty_requested or 0) - (task.qty_picked or 0) - (task.short_qty or 0)
    if picked_qty > remaining_capacity:
        return jsonify({'error': f'picked_qty ({picked_qty}) supera la cantidad pendiente ({remaining_capacity})'}), 400

    wh = (db.session.query(WmsWarehouse).filter_by(code='MAIN').first() or
          db.session.query(WmsWarehouse).filter_by(code=wave.source_warehouse_code).first())

    task_reservations = (
        db.session.query(WmsPickReservation)
        .filter_by(task_id=task.id)
        .filter(WmsPickReservation.status.in_(('OPEN', 'PARTIAL')))
        .order_by(WmsPickReservation.id)
        .all()
    )
    qty_to_apply = picked_qty
    for res in task_reservations:
        if qty_to_apply <= 0:
            break
        available_in_res = res.qty_reserved - (res.qty_picked or 0)
        if available_in_res <= 0:
            continue
        apply_here = min(available_in_res, qty_to_apply)
        res.qty_picked = (res.qty_picked or 0) + apply_here
        if res.qty_picked >= res.qty_reserved:
            res.status = 'PICKED'
        else:
            res.status = 'PARTIAL'
        res.updated_at = datetime.utcnow()
        qty_to_apply -= apply_here

        if wh and apply_here > 0:
            _res_bucket = (res.stock_bucket or 'MAIN').upper()
            inv = (
                db.session.query(WmsInventory)
                .filter_by(location_id=res.location_id, product_id=task.product_id, stock_bucket=_res_bucket)
                .first()
            )
            if inv:
                inv.on_hand_units = max(0, (inv.on_hand_units or 0) - apply_here)
                inv.allocated_units = max(0, (inv.allocated_units or 0) - apply_here)
                inv.updated_at = datetime.utcnow()
            db.session.add(WmsInventoryEvent(
                event_type='PICK_PICK',
                ref_type='pick_task',
                ref_id=str(task.id),
                warehouse_id=wh.id,
                location_id=res.location_id,
                product_id=task.product_id,
                delta_units=-apply_here,
                delta_pallets=0,
                note=f"Pick: -{apply_here} uds en {res.location_code or res.location_id} task #{task.id} bucket={_res_bucket}"
            ))

    task.qty_picked = (task.qty_picked or 0) + picked_qty
    if note:
        task.note = note
    _total_accounted = task.qty_picked + (task.short_qty or 0)
    if task.qty_picked >= task.qty_requested:
        task.status = 'DONE'
    elif _total_accounted >= task.qty_requested and (task.short_qty or 0) > 0:
        task.status = 'SHORT'
    elif task.qty_picked > 0 or (task.short_qty or 0) > 0:
        task.status = 'IN_PROGRESS'
    task.updated_at = datetime.utcnow()
    _wms_update_wave_counters(wave)
    wave_became_needs_review = False
    if task.status == 'SHORT' and wave.status == 'IN_PROGRESS' and wave.short_units and wave.short_units > 0:
        wave.status = 'NEEDS_REVIEW'
        wave_became_needs_review = True
    db.session.commit()
    print(f"[WMS] pick sku={task.sku} picked={picked_qty} remaining={task.qty_requested - task.qty_picked - (task.short_qty or 0)}")
    if wave_became_needs_review:
        try:
            sync_plan_from_wave(wave.id, event_type='PICKING_SHORTAGE_REPORTED', actor_user_id=current_user.id,
                                note=f'SKU {task.sku}: tarea marcada SHORT via pick')
        except Exception as _e:
            print(f"[PLANNER-WMS] WARNING: sync NEEDS_REVIEW on task_pick failed: {_e}")
    return jsonify({
        'ok': True,
        'task_status': task.status,
        'qty_picked': task.qty_picked,
        'short_qty': task.short_qty or 0,
        'qty_requested': task.qty_requested,
    })


@app.route('/api/wms/tasks/<int:task_id>/report-issue', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_task_report_issue(task_id):
    task = db.session.get(WmsPickTask, task_id)
    if not task:
        return jsonify({'error': 'Tarea no encontrada'}), 404

    wave = db.session.get(WmsPickWave, task.wave_id)
    if not wave or wave.status not in ('IN_PROGRESS', 'NEEDS_REVIEW'):
        return jsonify({'error': 'La wave no está activa (IN_PROGRESS / NEEDS_REVIEW)'}), 400
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403

    data = request.get_json(silent=True) or {}
    missing_qty = data.get('missing_qty')
    reason_code = data.get('reason_code', '')
    operator_note = data.get('operator_note', '')

    if missing_qty is None:
        return jsonify({'error': 'missing_qty requerido'}), 400
    try:
        missing_qty = int(missing_qty)
    except (ValueError, TypeError):
        return jsonify({'error': 'missing_qty debe ser entero'}), 400
    if missing_qty <= 0:
        return jsonify({'error': 'missing_qty debe ser mayor a 0'}), 400
    if reason_code not in WMS_PICK_ISSUE_REASONS:
        return jsonify({'error': f'reason_code inválido. Opciones: {WMS_PICK_ISSUE_REASONS}'}), 400

    remaining_capacity = (task.qty_requested or 0) - (task.qty_picked or 0) - (task.short_qty or 0)
    if missing_qty > remaining_capacity:
        missing_qty = remaining_capacity
    if missing_qty <= 0:
        return jsonify({'error': 'No hay cantidad pendiente para reportar'}), 400

    open_reservations = (
        db.session.query(WmsPickReservation)
        .filter_by(task_id=task.id)
        .filter(WmsPickReservation.status.in_(('OPEN', 'PARTIAL')))
        .order_by(WmsPickReservation.id)
        .all()
    )

    wh = (db.session.query(WmsWarehouse).filter_by(code='MAIN').first() or
          db.session.query(WmsWarehouse).filter_by(code=wave.source_warehouse_code).first())
    qty_to_release = missing_qty
    affected_reservation = open_reservations[0] if open_reservations else None

    for res in open_reservations:
        if qty_to_release <= 0:
            break
        available_in_res = res.qty_reserved - (res.qty_picked or 0)
        if available_in_res <= 0:
            continue
        release_here = min(available_in_res, qty_to_release)
        qty_to_release -= release_here

        if wh:
            _res_bucket = (res.stock_bucket or 'MAIN').upper()
            inv = (
                db.session.query(WmsInventory)
                .filter_by(location_id=res.location_id, product_id=task.product_id, stock_bucket=_res_bucket)
                .first()
            )
            if inv:
                inv.allocated_units = max(0, (inv.allocated_units or 0) - release_here)
                inv.updated_at = datetime.utcnow()
            db.session.add(WmsInventoryEvent(
                event_type='PICK_SHORT_RELEASE',
                ref_type='pick_task',
                ref_id=str(task.id),
                warehouse_id=wh.id,
                location_id=res.location_id,
                product_id=task.product_id,
                delta_units=0,
                delta_pallets=0,
                note=f"Short release: {release_here} uds liberadas en {res.location_code or res.location_id} task #{task.id} razón={reason_code}"
            ))

        remaining_in_res = available_in_res - release_here
        if remaining_in_res <= 0:
            res.status = 'SHORT'
        else:
            res.status = 'PARTIAL'
        res.updated_at = datetime.utcnow()

    issue = WmsPickIssue(
        wave_id=wave.id,
        task_id=task.id,
        reservation_id=affected_reservation.id if affected_reservation else None,
        product_id=task.product_id,
        sku=task.sku,
        location_id=affected_reservation.location_id if affected_reservation else None,
        location_code=affected_reservation.location_code if affected_reservation else None,
        missing_qty=missing_qty,
        reason_code=reason_code,
        operator_note=operator_note or None,
        reported_by_user_id=current_user.id,
    )
    db.session.add(issue)

    task.short_qty = (task.short_qty or 0) + missing_qty
    if (task.qty_picked or 0) + task.short_qty >= task.qty_requested:
        task.status = 'SHORT'
    else:
        task.status = 'IN_PROGRESS'
    task.updated_at = datetime.utcnow()

    if reason_code in ('DAMAGED', 'QUALITY_HOLD', 'MIXED_SKU') and wh and affected_reservation:
        db.session.add(WmsInventoryEvent(
            event_type='QUALITY_FLAG',
            ref_type='pick_issue',
            ref_id=str(issue.id) if issue.id else '?',
            warehouse_id=wh.id,
            location_id=affected_reservation.location_id,
            product_id=task.product_id,
            delta_units=0,
            delta_pallets=0,
            note=f"Incidencia calidad: {reason_code} — {operator_note or ''} (task #{task.id})"
        ))

    _wms_update_wave_counters(wave)
    wave_transitioned_needs_review = False
    if wave.status == 'IN_PROGRESS' and wave.short_units and wave.short_units > 0:
        wave.status = 'NEEDS_REVIEW'
        wave_transitioned_needs_review = True
    db.session.commit()
    print(f"[WMS] issue sku={task.sku} missing={missing_qty} reason={reason_code} wave_status={wave.status}")
    if wave_transitioned_needs_review:
        try:
            sync_plan_from_wave(wave.id, event_type='PICKING_SHORTAGE_REPORTED', actor_user_id=current_user.id,
                                note=f'SKU {task.sku}: {missing_qty} faltantes ({reason_code})')
        except Exception as _e:
            print(f"[PLANNER-WMS] WARNING: sync on issue report failed: {_e}")
    return jsonify({
        'ok': True,
        'task_status': task.status,
        'short_qty': task.short_qty,
        'qty_picked': task.qty_picked or 0,
        'qty_requested': task.qty_requested,
    })


@app.route('/api/wms/waves/<int:wave_id>/finish', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_wave_finish(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        return jsonify({'error': 'Wave no encontrada'}), 404
    if wave.status not in ('IN_PROGRESS', 'NEEDS_REVIEW'):
        return jsonify({'error': f'Solo se puede finalizar en estado IN_PROGRESS o NEEDS_REVIEW (actual: {wave.status})'}), 400
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403

    tasks = wave.tasks.all()
    incomplete = [t for t in tasks if t.status not in ('DONE', 'SHORT')]
    if incomplete:
        return jsonify({
            'error': f'No se puede finalizar: {len(incomplete)} tarea(s) sin completar. Estado requerido: DONE o SHORT.',
            'incomplete_skus': [t.sku for t in incomplete]
        }), 400

    wave.status = 'PICKED'
    wave.pick_finished_at = datetime.utcnow()
    _wms_update_wave_counters(wave)
    db.session.commit()

    try:
        _wms_rollup_operator_kpi(wave.assigned_to, date.today())
        db.session.commit()
    except Exception:
        db.session.rollback()

    print(f"[WMS] wave finished id={wave_id} status={wave.status}")
    log_audit(action='wms.wave.finish', entity_type='wms_pick_wave', entity_id=wave.id,
              status='success', message=f'Wave #{wave.id} finalizada via API')
    try:
        sync_plan_from_wave(wave_id, event_type='PICKING_COMPLETED', actor_user_id=current_user.id)
    except Exception as _e:
        print(f"[PLANNER-WMS] WARNING: sync on wave finish failed: {_e}")
    return jsonify({'ok': True, 'status': wave.status, 'picked_units': wave.picked_units, 'short_units': wave.short_units})


@app.route('/api/wms/waves/<int:wave_id>/close', methods=['POST'])
@login_required
@require_permission('planner:manage')
def api_wms_wave_close(wave_id):
    """Manager closes a PICKED wave via JSON API; syncs Planner status."""
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        return jsonify({'error': 'Wave no encontrada'}), 404
    if wave.status not in ('PICKED', 'DONE'):
        return jsonify({'error': f'Solo se pueden cerrar waves en estado PICKED o DONE (actual: {wave.status})'}), 400
    try:
        close_wave_and_update_plan(wave_id, actor_user_id=current_user.id)
    except Exception as _e:
        return jsonify({'error': f'Error al cerrar wave: {_e}'}), 500
    log_audit(action='wms.wave.close_api', entity_type='wms_pick_wave', entity_id=wave_id,
              status='success', message=f'Wave #{wave_id} cerrada via API por {current_user.username}')
    db.session.refresh(wave)
    return jsonify({'ok': True, 'status': wave.status, 'wave_id': wave.id})


@app.route('/wms/kpis')
@login_required
@require_permission('wms:view')
def wms_kpis():
    from_date_str = request.args.get('from_date', '')
    to_date_str = request.args.get('to_date', '')
    operator_id = request.args.get('operator_id', type=int)
    urgency_filter = request.args.get('urgency', '')

    try:
        from_date = date.fromisoformat(from_date_str) if from_date_str else date.today() - timedelta(days=30)
    except ValueError:
        from_date = date.today() - timedelta(days=30)
    try:
        to_date = date.fromisoformat(to_date_str) if to_date_str else date.today()
    except ValueError:
        to_date = date.today()

    q = db.session.query(WmsPickWave).filter(
        WmsPickWave.status.in_(('PICKED', 'CLOSED', 'DONE')),
        WmsPickWave.pick_finished_at.isnot(None),
        func.date(WmsPickWave.pick_finished_at) >= from_date,
        func.date(WmsPickWave.pick_finished_at) <= to_date,
    )
    if operator_id:
        q = q.filter(WmsPickWave.assigned_to == operator_id)
    if urgency_filter:
        q = q.filter(WmsPickWave.urgency_level == urgency_filter)
    waves = q.all()

    total_waves = len(waves)
    total_seconds = 0
    total_units = 0
    total_lines = 0
    total_short_units = 0
    for w in waves:
        if w.pick_started_at and w.pick_finished_at:
            total_seconds += int((w.pick_finished_at - w.pick_started_at).total_seconds())
        total_units += w.picked_units + w.short_units
        total_lines += w.total_lines
        total_short_units += w.short_units
    hours = total_seconds / 3600.0 if total_seconds > 0 else 0
    avg_seconds = total_seconds / total_waves if total_waves > 0 else 0
    global_uph = round(total_units / hours, 1) if hours > 0 else 0
    global_lph = round(total_lines / hours, 1) if hours > 0 else 0
    global_accuracy = round(1 - (total_short_units / max(total_units, 1)), 4)

    op_map = {}
    for w in waves:
        if not w.assigned_to:
            continue
        op = op_map.setdefault(w.assigned_to, {
            'user_id': w.assigned_to,
            'username': w.assigned_operator.username if w.assigned_operator else f'ID-{w.assigned_to}',
            'waves': 0, 'seconds': 0, 'units': 0, 'lines': 0, 'short_units': 0, 'short_lines': 0
        })
        op['waves'] += 1
        if w.pick_started_at and w.pick_finished_at:
            op['seconds'] += int((w.pick_finished_at - w.pick_started_at).total_seconds())
        op['units'] += w.picked_units + w.short_units
        op['lines'] += w.total_lines
        op['short_units'] += w.short_units
        op['short_lines'] += w.short_lines
    operator_rows = []
    for op in op_map.values():
        h = op['seconds'] / 3600.0 if op['seconds'] > 0 else 0
        operator_rows.append({
            'user_id': op['user_id'],
            'username': op['username'],
            'waves': op['waves'],
            'pick_hours': round(h, 2),
            'units': op['units'],
            'lines': op['lines'],
            'uph': round(op['units'] / h, 1) if h > 0 else 0,
            'lph': round(op['lines'] / h, 1) if h > 0 else 0,
            'accuracy': round(1 - (op['short_units'] / max(op['units'], 1)), 4),
            'short_units': op['short_units'],
        })
    operator_rows.sort(key=lambda r: r['uph'], reverse=True)

    operators = get_assignable_pickers()

    return render_template('wms_kpis.html',
                           from_date=from_date.isoformat(), to_date=to_date.isoformat(),
                           operator_id=operator_id, urgency_filter=urgency_filter,
                           total_waves=total_waves, avg_seconds=int(avg_seconds),
                           global_uph=global_uph, global_lph=global_lph,
                           global_accuracy=global_accuracy,
                           operator_rows=operator_rows, operators=operators)


# ============================================================
# Cycle Counting (Conteo cíclico) — Phase 1: list + create
# ============================================================

def _users_with_permission(perm_code):
    """Return active users whose role grants the given permission code."""
    return (db.session.query(User)
            .join(Role, User.role_id == Role.id)
            .join(RolePermission, Role.id == RolePermission.role_id)
            .join(Permission, RolePermission.permission_id == Permission.id)
            .filter(User.is_active == True,
                    Permission.code == perm_code)
            .distinct()
            .order_by(User.username)
            .all())


def _next_cycle_count_code():
    """Generate next CC-YYYYMMDD-### code."""
    today_prefix = f"CC-{date.today().strftime('%Y%m%d')}"
    last = (db.session.query(WmsCycleCountRun)
            .filter(WmsCycleCountRun.code.like(f"{today_prefix}-%"))
            .order_by(WmsCycleCountRun.id.desc())
            .first())
    if not last:
        return f"{today_prefix}-001"
    try:
        n = int(last.code.rsplit('-', 1)[1]) + 1
    except (ValueError, IndexError):
        n = 1
    return f"{today_prefix}-{n:03d}"


@app.route('/wms/cycle-counts')
@login_required
@require_permission('wms:count_manage')
def wms_cycle_counts_list():
    f_status = (request.args.get('status', '') or '').strip().upper()
    f_bucket = (request.args.get('bucket', '') or '').strip().upper()
    f_operator = request.args.get('operator_id', type=int)

    q = db.session.query(WmsCycleCountRun)
    if f_status and f_status in WMS_CC_RUN_STATUSES:
        q = q.filter(WmsCycleCountRun.status == f_status)
    if f_bucket and f_bucket in WMS_STOCK_BUCKETS:
        q = q.filter(WmsCycleCountRun.stock_bucket == f_bucket)
    if f_operator:
        q = q.filter(WmsCycleCountRun.assigned_to == f_operator)

    runs = q.order_by(WmsCycleCountRun.created_at.desc()).limit(200).all()

    # KPI cards
    kpis = {
        'total': db.session.query(func.count(WmsCycleCountRun.id)).scalar() or 0,
        'in_progress': db.session.query(func.count(WmsCycleCountRun.id))
                         .filter(WmsCycleCountRun.status.in_(('ASSIGNED', 'IN_PROGRESS'))).scalar() or 0,
        'review_pending': db.session.query(func.count(WmsCycleCountRun.id))
                            .filter(WmsCycleCountRun.status == 'REVIEW_PENDING').scalar() or 0,
        'closed': db.session.query(func.count(WmsCycleCountRun.id))
                    .filter(WmsCycleCountRun.status == 'CLOSED').scalar() or 0,
    }

    operators = _users_with_permission('wms:count_execute')

    return render_template('wms_cycle_counts.html',
                           runs=runs, kpis=kpis,
                           operators=operators,
                           filters={'status': f_status, 'bucket': f_bucket,
                                    'operator_id': f_operator or ''},
                           statuses=WMS_CC_RUN_STATUSES,
                           buckets=list(WMS_STOCK_BUCKETS))


@app.route('/wms/cycle-counts/new', methods=['GET'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_counts_new():
    warehouses = [w.code for w in WmsWarehouse.query.order_by(WmsWarehouse.code).all()] or ['MAIN']
    locations = (db.session.query(WmsLocation)
                 .order_by(WmsLocation.location_code).limit(2000).all())
    operators = _users_with_permission('wms:count_execute')
    return render_template('wms_cycle_count_new.html',
                           warehouses=warehouses,
                           locations=locations,
                           operators=operators,
                           buckets=list(WMS_STOCK_BUCKETS))


@app.route('/wms/cycle-counts/create', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_counts_create():
    warehouse_code = (request.form.get('warehouse_code', 'MAIN') or 'MAIN').strip().upper()
    bucket_raw = (request.form.get('stock_bucket', '') or '').strip().upper()
    stock_bucket = bucket_raw if bucket_raw in WMS_STOCK_BUCKETS else None  # blank = all
    location_id = request.form.get('location_id', type=int)
    location_prefix = (request.form.get('location_prefix', '') or '').strip()
    sku_filter = (request.form.get('sku', '') or '').strip()
    sku_filter = normalize_sku(sku_filter) if sku_filter else ''
    note = (request.form.get('note', '') or '').strip()
    assigned_to = request.form.get('assigned_to', type=int)

    # Resolve warehouse_id
    wh = WmsWarehouse.query.filter_by(code=warehouse_code).first()
    if not wh:
        flash(f'Warehouse {warehouse_code} no existe.', 'danger')
        return redirect(url_for('wms_cycle_counts_new'))

    # Validate assigned operator actually has the execution permission
    if assigned_to:
        eligible_ids = {u.id for u in _users_with_permission('wms:count_execute')}
        if assigned_to not in eligible_ids:
            flash('El operador seleccionado no tiene permiso para ejecutar conteos cíclicos.', 'danger')
            return redirect(url_for('wms_cycle_counts_new'))

    # Build inventory query for tasks
    inv_q = (db.session.query(WmsInventory, WmsLocation, Product)
             .join(WmsLocation, WmsInventory.location_id == WmsLocation.id)
             .join(Product, WmsInventory.product_id == Product.id)
             .filter(WmsInventory.warehouse_id == wh.id))

    if stock_bucket:
        inv_q = inv_q.filter(WmsInventory.stock_bucket == stock_bucket)
    if location_id:
        inv_q = inv_q.filter(WmsInventory.location_id == location_id)
    elif location_prefix:
        inv_q = inv_q.filter(WmsLocation.location_code.like(f'{location_prefix}%'))
    if sku_filter:
        inv_q = inv_q.filter(Product.sku == sku_filter)

    rows = inv_q.order_by(WmsLocation.location_code, Product.sku).all()
    if not rows:
        flash('No se encontraron ítems de inventario que coincidan con los filtros. No se creó el conteo.', 'warning')
        return redirect(url_for('wms_cycle_counts_new'))

    # Create the run
    code = _next_cycle_count_code()
    initial_status = 'ASSIGNED' if assigned_to else 'DRAFT'
    run = WmsCycleCountRun(
        code=code,
        note=note or None,
        warehouse_code=warehouse_code,
        stock_bucket=stock_bucket,
        status=initial_status,
        assigned_to=assigned_to,
        assigned_at=datetime.utcnow() if assigned_to else None,
        created_by_user_id=current_user.id,
        total_tasks=len(rows),
    )
    db.session.add(run)
    db.session.flush()

    # Create tasks
    for inv, loc, prod in rows:
        task = WmsCycleCountTask(
            run_id=run.id,
            location_id=loc.id,
            location=loc.location,
            box_number=loc.box_number,
            location_code=loc.location_code,
            product_id=prod.id,
            sku=prod.sku,
            product_name=prod.name,
            stock_bucket=inv.stock_bucket or 'MAIN',
            expected_qty=inv.on_hand_units or 0,
            status='OPEN',
        )
        db.session.add(task)

    db.session.commit()
    print(f"[COUNT] run created id={run.id} code={code} tasks={len(rows)} bucket={stock_bucket or 'ALL'} "
          f"warehouse={warehouse_code} assigned_to={assigned_to or '-'}")
    log_audit('cycle_count.create', status='success',
              message=f'Conteo cíclico creado: {code} ({len(rows)} tareas)',
              entity_type='WmsCycleCountRun', entity_id=run.id)

    flash(f'Conteo {code} creado con {len(rows)} tareas.', 'success')
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


@app.route('/wms/cycle-counts/<int:run_id>')
@login_required
@require_permission('wms:count_manage')
def wms_cycle_counts_review(run_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)

    f_only_var = request.args.get('only_variance') in ('1', 'true', 'on')
    f_bucket = (request.args.get('bucket', '') or '').strip().upper()
    f_status = (request.args.get('task_status', '') or '').strip().upper()

    q = run.tasks
    if f_only_var:
        q = q.filter(WmsCycleCountTask.variance_type.in_(('SHORT', 'OVER')))
    if f_bucket and f_bucket in WMS_STOCK_BUCKETS:
        q = q.filter(WmsCycleCountTask.stock_bucket == f_bucket)
    if f_status and f_status in WMS_CC_TASK_STATUSES:
        q = q.filter(WmsCycleCountTask.status == f_status)

    tasks = q.order_by(WmsCycleCountTask.location_code, WmsCycleCountTask.sku).all()

    # Summary cards
    all_tasks = run.tasks.all()
    summary = {
        'total': len(all_tasks),
        'matched': sum(1 for t in all_tasks if t.variance_type == 'MATCH'),
        'with_variance': sum(1 for t in all_tasks if t.variance_type in ('SHORT', 'OVER')),
        'pending': sum(1 for t in all_tasks if t.status == 'OPEN'),
        'counted': sum(1 for t in all_tasks if t.status == 'COUNTED'),
        'reviewed': sum(1 for t in all_tasks if t.status == 'REVIEWED'),
        'adjusted': sum(1 for t in all_tasks if t.status == 'ADJUSTED'),
        'rejected': sum(1 for t in all_tasks if t.status == 'REJECTED'),
    }

    eligible_operators = _users_with_permission('wms:count_execute')

    return render_template('wms_cycle_count_review.html',
                           run=run, tasks=tasks, summary=summary,
                           filters={'only_variance': f_only_var,
                                    'bucket': f_bucket,
                                    'task_status': f_status},
                           buckets=list(WMS_STOCK_BUCKETS),
                           task_statuses=WMS_CC_TASK_STATUSES,
                           eligible_operators=eligible_operators)


# ============================================================
# Cycle Counting — Phase 2: supervisor actions + mobile execution
# ============================================================

def _compute_variance(expected_qty, counted_qty):
    diff = int(counted_qty or 0) - int(expected_qty or 0)
    if diff == 0:
        return 0, 'MATCH'
    if diff < 0:
        return diff, 'SHORT'
    return diff, 'OVER'


def _can_access_count_run(run, for_execute=False):
    """True if current_user can access this run (assigned operator OR manager)."""
    if current_user.has_permission('wms:count_manage'):
        return True
    if for_execute and current_user.has_permission('wms:count_execute'):
        return run.assigned_to == current_user.id
    return False


@app.route('/wms/cycle-counts/<int:run_id>/assign', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_count_assign(run_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    if run.status not in ('DRAFT', 'ASSIGNED'):
        flash('Sólo se puede reasignar un conteo en estado DRAFT o ASSIGNED.', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    new_operator_id = request.form.get('assigned_to', type=int)
    if not new_operator_id:
        flash('Debes seleccionar un operador.', 'danger')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    eligible_ids = {u.id for u in _users_with_permission('wms:count_execute')}
    if new_operator_id not in eligible_ids:
        flash('El operador seleccionado no tiene permiso para ejecutar conteos cíclicos.', 'danger')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    run.assigned_to = new_operator_id
    run.assigned_at = datetime.utcnow()
    run.status = 'ASSIGNED'
    db.session.commit()
    print(f"[COUNT] run assigned id={run.id} code={run.code} to_user_id={new_operator_id}")
    log_audit('cycle_count.assign', status='success',
              message=f'Conteo {run.code} asignado a usuario {new_operator_id}',
              entity_type='WmsCycleCountRun', entity_id=run.id)
    flash('Operador asignado correctamente.', 'success')
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


@app.route('/wms/cycle-counts/<int:run_id>/task/<int:task_id>/review', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_count_task_review(run_id, task_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    task = WmsCycleCountTask.query.get_or_404(task_id)
    if task.run_id != run.id:
        abort(404)
    if run.status not in ('REVIEW_PENDING', 'COMPLETED'):
        flash('El conteo no está en revisión.', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))
    if task.status != 'COUNTED':
        flash(f'Sólo se pueden revisar tareas en estado COUNTED (actual: {task.status}).', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    task.status = 'REVIEWED'
    task.reviewed_by_user_id = current_user.id
    task.reviewed_at = datetime.utcnow()
    db.session.commit()
    print(f"[COUNT] task reviewed run={run.id} task={task.id} by_user_id={current_user.id}")
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


@app.route('/wms/cycle-counts/<int:run_id>/task/<int:task_id>/reject', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_count_task_reject(run_id, task_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    task = WmsCycleCountTask.query.get_or_404(task_id)
    if task.run_id != run.id:
        abort(404)
    if run.status not in ('REVIEW_PENDING', 'COMPLETED'):
        flash('El conteo no está en revisión.', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))
    if task.status not in ('COUNTED', 'REVIEWED'):
        flash(f'Sólo se pueden rechazar tareas en estado COUNTED o REVIEWED (actual: {task.status}).', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    reason = (request.form.get('rejection_reason', '') or '').strip()
    task.status = 'REJECTED'
    task.reviewed_by_user_id = current_user.id
    task.reviewed_at = datetime.utcnow()
    task.rejection_reason = reason or 'Sin motivo especificado'
    db.session.commit()
    print(f"[COUNT] adjustment rejected task={task.id} run={run.id} by_user_id={current_user.id} "
          f"reason={task.rejection_reason!r}")
    log_audit('cycle_count.reject', status='success',
              message=f'Conteo {run.code} tarea #{task.id} rechazada: {task.rejection_reason}',
              entity_type='WmsCycleCountTask', entity_id=task.id)
    flash(f'Tarea #{task.id} rechazada. No se aplicará al inventario.', 'info')
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


# ---------- Phase 3: inventory adjustments ----------

def _apply_count_adjustment(task, run, user):
    """
    Apply a single cycle-count task adjustment to WmsInventory.
    Returns (status, message) where status in {'applied', 'blocked', 'noop', 'invalid'}.
    Safety rules:
      - Task must be in REVIEWED status.
      - Bucket must be set (never mix MAIN/WEB).
      - Block when allocated_units > counted_qty (would oversell allocated stock).
      - Always write WmsInventoryAdjustmentLog when on_hand_units changes.
    """
    if task.status != 'REVIEWED':
        return ('invalid', f'La tarea debe estar REVIEWED (actual: {task.status}).')

    if task.counted_qty is None:
        return ('invalid', 'La tarea no tiene cantidad contada.')

    if int(task.counted_qty) < 0:
        return ('invalid', 'La cantidad contada no puede ser negativa.')

    if not task.product_id:
        return ('invalid', 'La tarea no tiene producto asociado.')

    if not task.location_id:
        return ('invalid', 'La tarea no tiene ubicación asociada.')

    bucket = task.stock_bucket
    if not bucket or bucket not in WMS_STOCK_BUCKETS:
        return ('invalid', 'La tarea no tiene un bucket de stock válido.')

    # MATCH = no-op, just close out the task
    if task.variance_type == 'MATCH' or (task.variance_qty or 0) == 0:
        task.status = 'ADJUSTED'
        print(f"[COUNT] adjustment approved task={task.id} type=NOOP variance=0")
        return ('noop', 'Sin diferencia: tarea cerrada sin cambios.')

    # Resolve warehouse
    wh = WmsWarehouse.query.filter_by(code=run.warehouse_code).first()
    if not wh:
        return ('invalid', f'Warehouse {run.warehouse_code} no existe.')

    # Locate the exact (warehouse, location, product, bucket) inventory row
    inv = (db.session.query(WmsInventory)
           .filter(WmsInventory.warehouse_id == wh.id,
                   WmsInventory.location_id == task.location_id,
                   WmsInventory.product_id == task.product_id,
                   WmsInventory.stock_bucket == bucket)
           .first())

    counted = int(task.counted_qty)
    old_qty = int(inv.on_hand_units) if inv else 0
    allocated = int(inv.allocated_units) if inv else 0

    # SAFETY: never reduce on_hand below already-allocated stock
    if allocated > counted:
        print(f"[COUNT] adjustment blocked task={task.id} reason=allocated_gt_counted "
              f"allocated={allocated} counted={counted} bucket={bucket}")
        return ('blocked',
                f'Bloqueado: hay {allocated} unidades comprometidas (allocated) y el conteo es {counted}. '
                f'Libera la asignación antes de ajustar.')

    # Apply: update or create the inventory row
    if inv:
        inv.on_hand_units = counted
        inv.updated_at = datetime.utcnow()
    else:
        inv = WmsInventory(
            warehouse_id=wh.id,
            location_id=task.location_id,
            product_id=task.product_id,
            stock_bucket=bucket,
            on_hand_units=counted,
            allocated_units=0,
        )
        db.session.add(inv)

    # Audit trail: WmsInventoryAdjustmentLog
    adj_log = WmsInventoryAdjustmentLog(
        task_id=task.id,
        product_id=task.product_id,
        sku=task.sku or '',
        location_id=task.location_id,
        location_code=task.location_code,
        stock_bucket=bucket,
        old_qty=old_qty,
        new_qty=counted,
        variance_qty=counted - old_qty,
        approved_by_user_id=user.id,
        note=f'Cycle count {run.code} task #{task.id}',
    )
    db.session.add(adj_log)

    task.status = 'ADJUSTED'
    print(f"[COUNT] adjustment approved task={task.id} bucket={bucket} "
          f"old={old_qty} new={counted} variance={counted - old_qty}")
    return ('applied', f'Ajuste aplicado: {old_qty} → {counted} ({counted - old_qty:+d}).')


@app.route('/wms/cycle-counts/<int:run_id>/task/<int:task_id>/apply', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_count_task_apply(run_id, task_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    task = WmsCycleCountTask.query.get_or_404(task_id)
    if task.run_id != run.id:
        abort(404)
    if run.status not in ('REVIEW_PENDING', 'COMPLETED'):
        flash('El conteo no está en revisión.', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    status, msg = _apply_count_adjustment(task, run, current_user)
    if status in ('invalid', 'blocked'):
        db.session.rollback()
        flash(msg, 'danger' if status == 'blocked' else 'warning')
        log_audit('cycle_count.adjust', status='failed',
                  message=f'Conteo {run.code} tarea #{task.id}: {msg}',
                  entity_type='WmsCycleCountTask', entity_id=task.id)
    else:
        db.session.commit()
        flash(msg, 'success')
        log_audit('cycle_count.adjust', status='success',
                  message=f'Conteo {run.code} tarea #{task.id}: {msg}',
                  entity_type='WmsCycleCountTask', entity_id=task.id)
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


@app.route('/wms/cycle-counts/<int:run_id>/apply-all', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_count_apply_all(run_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    if run.status not in ('REVIEW_PENDING', 'COMPLETED'):
        flash('El conteo no está en revisión.', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    # Note: REJECTED tasks are intentionally excluded — they were rejected by
    # the supervisor and must not be applied to inventory.
    eligible = run.tasks.filter(WmsCycleCountTask.status == 'REVIEWED').all()
    counts = {'applied': 0, 'noop': 0, 'blocked': 0, 'invalid': 0}
    blocked_msgs = []

    for task in eligible:
        # Per-task savepoint so a single failure (DB integrity, etc.)
        # never poisons the rest of the batch.
        sp = db.session.begin_nested()
        try:
            status, msg = _apply_count_adjustment(task, run, current_user)
            if status in ('applied', 'noop'):
                sp.commit()
            else:
                sp.rollback()
        except Exception as exc:  # noqa: BLE001
            sp.rollback()
            status = 'invalid'
            msg = f'Error al procesar tarea: {exc}'
            print(f"[COUNT] adjustment blocked task={task.id} reason=exception err={exc}")

        counts[status] = counts.get(status, 0) + 1
        if status == 'blocked':
            blocked_msgs.append(f'#{task.id} ({task.sku}): {msg}')
        elif status == 'invalid':
            blocked_msgs.append(f'#{task.id} ({task.sku}): {msg}')

    db.session.commit()

    parts = [f"Aplicados: {counts['applied']}",
             f"sin diferencia: {counts['noop']}",
             f"bloqueados: {counts['blocked']}"]
    if counts['invalid']:
        parts.append(f"inválidos: {counts['invalid']}")
    summary = ', '.join(parts)
    print(f"[COUNT] apply-all run={run.id} code={run.code} {summary}")
    log_audit('cycle_count.adjust_all', status='success',
              message=f'Conteo {run.code} apply-all: {summary}',
              entity_type='WmsCycleCountRun', entity_id=run.id)

    if counts['blocked']:
        flash(f'{summary}. Tareas bloqueadas: ' + ' | '.join(blocked_msgs[:3])
              + ('...' if len(blocked_msgs) > 3 else ''), 'warning')
    else:
        flash(summary, 'success')
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


@app.route('/wms/cycle-counts/<int:run_id>/close', methods=['POST'])
@login_required
@require_permission('wms:count_manage')
def wms_cycle_count_close(run_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    if run.status not in ('REVIEW_PENDING', 'COMPLETED'):
        flash('Sólo se puede cerrar un conteo en revisión.', 'warning')
        return redirect(url_for('wms_cycle_counts_review', run_id=run.id))

    # Phase 2: close without applying inventory adjustments. Phase 3 will add
    # the "aplicar ajustes" path that writes to WmsInventoryAdjustmentLog
    # and updates WmsInventory rows.
    run.status = 'CLOSED'
    run.closed_at = datetime.utcnow()
    run.closed_by_user_id = current_user.id
    db.session.commit()
    print(f"[COUNT] run closed id={run.id} code={run.code} no_adjustments=True")
    log_audit('cycle_count.close', status='success',
              message=f'Conteo {run.code} cerrado sin aplicar ajustes (Fase 2)',
              entity_type='WmsCycleCountRun', entity_id=run.id)
    flash(f'Conteo {run.code} cerrado. Los ajustes de inventario se aplicarán en la siguiente fase.', 'success')
    return redirect(url_for('wms_cycle_counts_review', run_id=run.id))


# ---------- Mobile execution (operator) ----------

@app.route('/wms/mobile/counts')
@login_required
@require_permission('wms:count_execute')
def wms_mobile_counts_list():
    runs = (db.session.query(WmsCycleCountRun)
            .filter(WmsCycleCountRun.assigned_to == current_user.id,
                    WmsCycleCountRun.status.in_(('ASSIGNED', 'IN_PROGRESS')))
            .order_by(WmsCycleCountRun.created_at.desc())
            .all())
    return render_template('wms_mobile_counts.html', runs=runs)


@app.route('/wms/mobile/counts/<int:run_id>')
@login_required
@require_permission('wms:count_execute')
def wms_mobile_count_run(run_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    if not _can_access_count_run(run, for_execute=True):
        abort(403)
    if run.status not in ('ASSIGNED', 'IN_PROGRESS'):
        flash('Este conteo ya no está disponible para ejecución.', 'warning')
        return redirect(url_for('wms_mobile_counts_list'))

    pending_tasks = (run.tasks.filter(WmsCycleCountTask.status == 'OPEN')
                     .order_by(WmsCycleCountTask.location_code, WmsCycleCountTask.sku)
                     .all())
    counted_tasks = (run.tasks.filter(WmsCycleCountTask.status != 'OPEN')
                     .order_by(WmsCycleCountTask.counted_at.desc())
                     .limit(20).all())
    return render_template('wms_mobile_count_run.html',
                           run=run,
                           pending_tasks=pending_tasks,
                           counted_tasks=counted_tasks)


@app.route('/wms/mobile/counts/<int:run_id>/task/<int:task_id>', methods=['GET', 'POST'])
@login_required
@require_permission('wms:count_execute')
def wms_mobile_count_task(run_id, task_id):
    run = WmsCycleCountRun.query.get_or_404(run_id)
    task = WmsCycleCountTask.query.get_or_404(task_id)
    if task.run_id != run.id:
        abort(404)
    if not _can_access_count_run(run, for_execute=True):
        abort(403)
    if run.status not in ('ASSIGNED', 'IN_PROGRESS'):
        flash('Este conteo ya no está disponible para ejecución.', 'warning')
        return redirect(url_for('wms_mobile_counts_list'))

    if request.method == 'POST':
        raw = (request.form.get('counted_qty', '') or '').strip()
        try:
            counted_qty = int(raw)
        except (TypeError, ValueError):
            flash('Cantidad inválida. Ingresa un número entero.', 'danger')
            return redirect(url_for('wms_mobile_count_task', run_id=run.id, task_id=task.id))
        if counted_qty < 0:
            flash('La cantidad contada no puede ser negativa.', 'danger')
            return redirect(url_for('wms_mobile_count_task', run_id=run.id, task_id=task.id))

        note = (request.form.get('note', '') or '').strip()

        was_open = task.status == 'OPEN'
        prior_was_variance = task.variance_type in ('SHORT', 'OVER')

        variance_qty, variance_type = _compute_variance(task.expected_qty, counted_qty)
        task.counted_qty = counted_qty
        task.variance_qty = variance_qty
        task.variance_type = variance_type
        task.counted_by_user_id = current_user.id
        task.counted_at = datetime.utcnow()
        task.status = 'COUNTED'
        if note:
            task.note = note

        # Update run counters
        if was_open:
            run.counted_tasks = (run.counted_tasks or 0) + 1
        if variance_type in ('SHORT', 'OVER') and not prior_was_variance:
            run.variance_tasks = (run.variance_tasks or 0) + 1
        elif variance_type == 'MATCH' and prior_was_variance:
            run.variance_tasks = max((run.variance_tasks or 0) - 1, 0)

        # Status transitions
        if run.status == 'ASSIGNED':
            run.status = 'IN_PROGRESS'

        all_counted = (run.tasks.filter(WmsCycleCountTask.status == 'OPEN').count() == 0)
        if all_counted:
            run.status = 'REVIEW_PENDING'
            run.completed_at = datetime.utcnow()

        db.session.commit()
        print(f"[COUNT] task counted run={run.id} task={task.id} expected={task.expected_qty} "
              f"counted={counted_qty} variance={variance_qty} type={variance_type}")

        if all_counted:
            flash('¡Conteo completado! Pasó a revisión.', 'success')
            return redirect(url_for('wms_mobile_counts_list'))
        flash('Cantidad guardada.', 'success')
        return redirect(url_for('wms_mobile_count_run', run_id=run.id))

    return render_template('wms_mobile_count_task.html', run=run, task=task)


@app.route('/wms/mobile/issues')
@login_required
@require_permission('wms:view')
def wms_mobile_issues():
    wave_ids = [
        w.id for w in db.session.query(WmsPickWave.id)
        .filter(WmsPickWave.assigned_to == current_user.id).all()
    ]
    issues = []
    if wave_ids:
        raw = (
            db.session.query(WmsPickIssue)
            .filter(WmsPickIssue.wave_id.in_(wave_ids))
            .order_by(WmsPickIssue.created_at.desc())
            .limit(100)
            .all()
        )
        for iss in raw:
            loc = iss.location
            issues.append({
                'id': iss.id,
                'sku': iss.sku,
                'product_name': iss.product.name if iss.product else iss.sku,
                'location_code': iss.location_code or '',
                'location': (loc.location or loc.rack or '') if loc else '',
                'box_number': (loc.box_number or loc.pallet_position or '') if loc else '',
                'missing_qty': iss.missing_qty,
                'reason_code': iss.reason_code,
                'operator_note': iss.operator_note or '',
                'created_at': iss.created_at.strftime('%d/%m %H:%M') if iss.created_at else '',
                'wave_id': iss.wave_id,
            })
    return render_template('wms_mobile_issues.html', issues=issues)


@app.route('/wms/mobile/issues/<int:issue_id>')
@login_required
@require_permission('wms:view')
def wms_mobile_issue_detail(issue_id):
    iss = db.session.get(WmsPickIssue, issue_id)
    if not iss:
        flash('Incidencia no encontrada.', 'warning')
        return redirect(url_for('wms_mobile_issues'))
    wave = db.session.get(WmsPickWave, iss.wave_id)
    if wave and wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        flash('No tienes acceso a esta incidencia.', 'danger')
        return redirect(url_for('wms_mobile_issues'))
    loc = iss.location
    task = db.session.get(WmsPickTask, iss.task_id) if iss.task_id else None
    detail = {
        'id': iss.id,
        'sku': iss.sku,
        'product_name': iss.product.name if iss.product else iss.sku,
        'product_category': iss.product.category if iss.product else '',
        'location_code': iss.location_code or '',
        'location': (loc.location or loc.rack or '') if loc else '',
        'box_number': (loc.box_number or loc.pallet_position or '') if loc else '',
        'location_type': (loc.location_type or 'BULK') if loc else 'BULK',
        'missing_qty': iss.missing_qty,
        'reason_code': iss.reason_code,
        'operator_note': iss.operator_note or '',
        'created_at': iss.created_at.strftime('%d/%m/%Y %H:%M') if iss.created_at else '',
        'wave_id': iss.wave_id,
        'task_sku': task.sku if task else '',
        'task_requested': task.qty_requested if task else 0,
        'task_picked': task.qty_picked if task else 0,
        'bucket': wave.source_stock_bucket if wave else 'MAIN',
    }
    return render_template('wms_mobile_issue_detail.html', issue=detail, wave=wave)


@app.route('/wms/mobile/moves', methods=['GET'])
@login_required
@require_permission('wms:view')
def wms_mobile_moves():
    locations = (
        db.session.query(
            WmsLocation.id, WmsLocation.location_code, WmsLocation.location_type,
            WmsLocation.location, WmsLocation.box_number,
            WmsLocation.rack, WmsLocation.level, WmsLocation.pallet_position,
            WmsWarehouse.code.label('warehouse_code')
        )
        .join(WmsWarehouse, WmsLocation.warehouse_id == WmsWarehouse.id)
        .filter(WmsLocation.is_active == True)
        .order_by(WmsLocation.location, WmsLocation.box_number, WmsLocation.location_code)
        .all()
    )
    def _loc_label(loc):
        loc_part = loc.location or (f"{loc.rack}-{loc.level}" if loc.rack and loc.level else None)
        box_part = loc.box_number or loc.pallet_position
        if loc_part and box_part:
            return f"{loc_part} | Caja {box_part} ({loc.location_type or 'BULK'})"
        return f"{loc.location_code} ({loc.location_type or 'BULK'})"
    location_options = [{'id': loc.id, 'label': _loc_label(loc)} for loc in locations]
    recent_runs = (
        WmsMoveRun.query
        .order_by(WmsMoveRun.created_at.desc())
        .limit(20)
        .all()
    )
    runs_data = []
    for run in recent_runs:
        lines = WmsMoveLine.query.filter_by(move_run_id=run.id).all()
        first_line = lines[0] if lines else None
        from_loc = db.session.get(WmsLocation, first_line.from_location_id) if first_line else None
        to_loc = db.session.get(WmsLocation, first_line.to_location_id) if first_line else None
        prod = db.session.get(Product, first_line.product_id) if first_line else None
        runs_data.append({
            'id': run.id,
            'created_at': run.created_at.strftime('%d/%m %H:%M') if run.created_at else '',
            'user': run.created_by.username if run.created_by else '—',
            'total_lines': run.total_lines or 0,
            'total_units': run.total_units or 0,
            'status': run.status or 'OK',
            'note': run.note or '',
            'from_loc': from_loc.location_code if from_loc else '?',
            'to_loc': to_loc.location_code if to_loc else '?',
            'first_sku': prod.sku if prod else '?',
        })
    # Optional prefill from inventory "Mover" action
    prefill_sku = (request.args.get('sku') or '').strip()
    prefill_from_loc_id = request.args.get('from_loc_id', type=int)
    return render_template('wms_mobile_moves.html',
                           location_options=location_options,
                           recent_runs=runs_data,
                           prefill_sku=prefill_sku,
                           prefill_from_loc_id=prefill_from_loc_id)


@app.route('/wms/mobile/inventory', methods=['GET'])
@login_required
@require_permission('wms:view')
def wms_mobile_inventory():
    args = request.args
    search_q = (args.get('q') or '').strip()
    has_filter = bool(search_q or args.get('loc') or args.get('box') or args.get('bucket') or args.get('stock'))
    inventory = []
    stats = {'total_units': 0, 'total_available': 0, 'location_count': 0, 'product_count': 0}
    if has_filter:
        inv_rows, kpis = _wms_inventory_query(args)
        inventory = inv_rows[:80]
        stats = {
            'total_units': kpis['total_units'],
            'total_available': kpis['total_available'],
            'location_count': kpis['total_locations'],
            'product_count': kpis['total_skus'],
        }
    return render_template('wms_mobile_inventory.html',
                           inventory=inventory,
                           stats=stats,
                           has_filter=has_filter,
                           q=search_q,
                           f_loc=args.get('loc', ''),
                           f_box=args.get('box', ''),
                           f_bucket=args.get('bucket', ''),
                           f_stock=args.get('stock', ''))


@app.route('/wms/mobile/my-waves')
@login_required
@require_permission('wms:view')
def wms_mobile_my_waves():
    waves = (
        db.session.query(WmsPickWave)
        .filter(WmsPickWave.assigned_to == current_user.id)
        .filter(WmsPickWave.status.in_(('ASSIGNED', 'IN_PROGRESS', 'NEEDS_REVIEW')))
        .order_by(WmsPickWave.priority_rank, WmsPickWave.created_at.desc())
        .all()
    )
    wave_data = []
    for w in waves:
        plan = w.plan
        wsrc = (w.wave_source or 'PLANNER').upper()
        progress_pct = 0
        total = (w.total_lines or 0)
        done = (w.picked_lines or 0) + (w.short_lines or 0)
        if total > 0:
            progress_pct = round(100 * done / total)

        if wsrc == 'PLANNER':
            ref_label = 'Folio'
            ref_value = plan.folio if plan else f'Wave #{w.id}'
        else:
            ref_label = 'Referencia'
            ref_value = w.external_reference or f'Wave #{w.id}'

        src_badge = 'PLANNER' if wsrc == 'PLANNER' else ('WEB' if wsrc == 'MANUAL_WEB' else 'MANUAL')

        wd = {
            'id': w.id,
            'ref_label': ref_label,
            'ref_value': ref_value,
            'status': w.status,
            'urgency_level': w.urgency_level or 'MEDIUM',
            'wave_source': wsrc,
            'src_badge': src_badge,
            'source_warehouse_code': w.source_warehouse_code or 'MAIN',
            'total_lines': w.total_lines or 0,
            'total_units': w.total_units or 0,
            'picked_units': w.picked_units or 0,
            'short_units': w.short_units or 0,
            'progress_pct': progress_pct,
        }
        wave_data.append(wd)
        app.logger.debug(f"[WMS MOBILE] wave id={w.id} source={wsrc} status={w.status} " f"assigned_to={w.assigned_to} ref={ref_value}")

    app.logger.info(f"[WMS MOBILE] current_user={current_user.username} assigned_waves={len(wave_data)}")
    return render_template('wms_mobile_my_waves.html', waves=wave_data)


@app.route('/wms/mobile/wave/<int:wave_id>')
@login_required
@require_permission('wms:view')
def wms_mobile_pick_wave(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        flash('Wave no encontrada.', 'warning')
        return redirect(url_for('wms_mobile_my_waves'))
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        flash('No tienes acceso a esta wave.', 'danger')
        return redirect(url_for('wms_mobile_my_waves'))
    if wave.status not in ('ASSIGNED', 'IN_PROGRESS', 'NEEDS_REVIEW', 'PICKED'):
        flash(f'Esta wave no está activa (estado: {wave.status}).', 'warning')
        return redirect(url_for('wms_mobile_my_waves'))

    plan = wave.plan
    summary = _mobile_wave_summary(wave)
    next_res = get_next_mobile_pick_reservation(wave_id) if wave.status in ('IN_PROGRESS', 'NEEDS_REVIEW') else None

    next_res_data = None
    if next_res:
        task = db.session.get(WmsPickTask, next_res.task_id) if next_res.task_id else None
        loc = next_res.location
        remaining_in_res = (next_res.qty_reserved or 0) - (next_res.qty_picked or 0)
        next_res_data = {
            'reservation_id': next_res.id,
            'task_id': next_res.task_id,
            'sku': task.sku if task else '',
            'product_name': task.product_name if task else '',
            'qty_reserved': next_res.qty_reserved or 0,
            'qty_picked': next_res.qty_picked or 0,
            'remaining': remaining_in_res,
            'location_code': next_res.location_code or '',
            'location': (loc.location or loc.rack or '') if loc else '',
            'box_number': (loc.box_number or loc.pallet_position or '') if loc else '',
            'location_type': (loc.location_type or 'BULK') if loc else 'BULK',
            'task_requested': task.qty_requested if task else 0,
            'task_picked': task.qty_picked if task else 0,
            'task_short': task.short_qty if task else 0,
            'is_reallocation': bool(next_res.is_reallocation),
        }

    return render_template(
        'wms_mobile_pick_wave.html',
        wave=wave,
        plan=plan,
        summary=summary,
        next_res=next_res_data,
        issue_reasons=WMS_PICK_ISSUE_REASONS,
    )


@app.route('/api/wms/mobile/waves/<int:wave_id>/start', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_mobile_wave_start(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        return jsonify({'error': 'Wave no encontrada'}), 404
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403
    if wave.status == 'IN_PROGRESS':
        return jsonify({'ok': True, 'status': wave.status, 'redirect': url_for('wms_mobile_pick_wave', wave_id=wave_id)})
    if wave.status != 'ASSIGNED':
        return jsonify({'error': f'La wave no puede iniciarse en estado {wave.status}'}), 400
    allowed, msg = _wms_check_priority_gating(wave)
    if not allowed:
        return jsonify({'error': msg}), 400
    wave.status = 'IN_PROGRESS'
    if not wave.pick_started_at:
        wave.pick_started_at = datetime.utcnow()
    db.session.commit()
    try:
        sync_plan_from_wave(wave_id, event_type='PICKING_STARTED', actor_user_id=current_user.id)
    except Exception as _e:
        print(f"[MOBILE-WMS] WARNING: sync on wave start failed: {_e}")
    return jsonify({'ok': True, 'status': wave.status, 'redirect': url_for('wms_mobile_pick_wave', wave_id=wave_id)})


@app.route('/api/wms/mobile/reservations/<int:res_id>/pick', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_mobile_reservation_pick(res_id):
    res = db.session.get(WmsPickReservation, res_id)
    if not res:
        return jsonify({'error': 'Reservación no encontrada'}), 404
    wave = db.session.get(WmsPickWave, res.wave_id)
    if not wave or wave.status not in ('IN_PROGRESS', 'NEEDS_REVIEW'):
        return jsonify({'error': 'La wave no está activa'}), 400
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403
    if res.status not in ('OPEN', 'PARTIAL'):
        return jsonify({'error': f'Reservación ya finalizada (estado: {res.status})'}), 400

    data = request.get_json(silent=True) or {}
    picked_qty = data.get('picked_qty')
    note = data.get('note', '')
    if picked_qty is None:
        return jsonify({'error': 'picked_qty requerido'}), 400
    try:
        picked_qty = int(picked_qty)
    except (ValueError, TypeError):
        return jsonify({'error': 'picked_qty debe ser entero'}), 400
    if picked_qty <= 0:
        return jsonify({'error': 'picked_qty debe ser mayor a 0'}), 400
    remaining_in_res = (res.qty_reserved or 0) - (res.qty_picked or 0)
    if picked_qty > remaining_in_res:
        return jsonify({'error': f'picked_qty ({picked_qty}) supera el pendiente en esta reservación ({remaining_in_res})'}), 400

    wh = (db.session.query(WmsWarehouse).filter_by(code='MAIN').first() or
          db.session.query(WmsWarehouse).filter_by(code=wave.source_warehouse_code).first())
    res.qty_picked = (res.qty_picked or 0) + picked_qty
    if res.qty_picked >= res.qty_reserved:
        res.status = 'PICKED'
    else:
        res.status = 'PARTIAL'
    res.updated_at = datetime.utcnow()

    _is_web_fallback = (res.location_code == 'WEB-FALLBACK')

    if wh and picked_qty > 0:
        _bucket = (res.stock_bucket or 'MAIN').upper()
        _loc_code = res.location_code or str(res.location_id)
        _box = getattr(res, 'box_number', '') or ''

        if _is_web_fallback:
            # Legacy WEB-FALLBACK reservation — log loudly, treat as normal WmsInventory decrement.
            # In the shared-location model, WEB-FALLBACK should not appear in normal operations.
            print(f"[WMS] legacy fallback used unexpectedly sku={res.sku if hasattr(res, 'sku') else res.product_id} "
                  f"bucket={_bucket} location={_loc_code}")

        # Normal WMS inventory decrement — filter strictly by stock_bucket from reservation
        inv = (
            db.session.query(WmsInventory)
            .filter_by(location_id=res.location_id, product_id=res.product_id, stock_bucket=_bucket)
            .first()
        )
        if inv:
            inv.on_hand_units = max(0, (inv.on_hand_units or 0) - picked_qty)
            inv.allocated_units = max(0, (inv.allocated_units or 0) - picked_qty)
            inv.updated_at = datetime.utcnow()
        else:
            print(f"[WMS] pick confirm WARNING: WmsInventory row not found "
                  f"location_id={res.location_id} bucket={_bucket} picked={picked_qty}")

        print(f"[WMS] pick confirm sku={res.product_id} bucket={_bucket} "
              f"location={_loc_code} box={_box} qty={picked_qty}")

        db.session.add(WmsInventoryEvent(
            event_type='PICK_PICK',
            ref_type='pick_reservation',
            ref_id=str(res_id),
            warehouse_id=wh.id,
            location_id=res.location_id,
            product_id=res.product_id,
            delta_units=-picked_qty,
            delta_pallets=0,
            note=f"Mobile pick [{_bucket}]: -{picked_qty} uds en {_loc_code} res #{res_id}"
        ))

    task = db.session.get(WmsPickTask, res.task_id) if res.task_id else None
    if task:
        task.qty_picked = (task.qty_picked or 0) + picked_qty
        if note:
            task.note = note
        total_accounted = (task.qty_picked or 0) + (task.short_qty or 0)
        if task.qty_picked >= task.qty_requested:
            task.status = 'DONE'
        elif total_accounted >= task.qty_requested and (task.short_qty or 0) > 0:
            task.status = 'SHORT'
        elif task.qty_picked > 0:
            task.status = 'IN_PROGRESS'
        task.updated_at = datetime.utcnow()

    _wms_update_wave_counters(wave)
    wave_became_needs_review = False
    if task and task.status == 'SHORT' and wave.status == 'IN_PROGRESS' and (wave.short_units or 0) > 0:
        wave.status = 'NEEDS_REVIEW'
        wave_became_needs_review = True
    db.session.commit()

    if wave_became_needs_review:
        try:
            sync_plan_from_wave(wave.id, event_type='PICKING_SHORTAGE_REPORTED',
                                actor_user_id=current_user.id,
                                note=f'SKU {task.sku if task else "?"}: tarea marcada SHORT via mobile pick')
        except Exception as _e:
            print(f"[MOBILE-WMS] WARNING: sync NEEDS_REVIEW on mobile pick failed: {_e}")

    next_res = get_next_mobile_pick_reservation(wave.id)
    return jsonify({
        'ok': True,
        'reservation_status': res.status,
        'task_status': task.status if task else None,
        'wave_status': wave.status,
        'has_next': next_res is not None,
        'next_reservation_id': next_res.id if next_res else None,
    })


WMS_REALLOC_ELIGIBLE_REASONS = {'NO_STOCK', 'DAMAGED', 'NOT_FOUND', 'MIXED_SKU', 'QUALITY_HOLD'}


def try_reallocate_shortage_for_reservation(reservation_id, missing_qty):
    """
    Attempt to cover missing_qty for a failed reservation by finding alternative
    WmsInventory rows for the same product in the same warehouse, excluding the
    original location.

    Returns dict:
        qty_reallocated: int
        new_reservation_ids: list[int]
        remaining_uncovered: int
    """
    res = db.session.get(WmsPickReservation, reservation_id)
    if not res or missing_qty <= 0:
        return {'qty_reallocated': 0, 'new_reservation_ids': [], 'remaining_uncovered': missing_qty}

    wave = db.session.get(WmsPickWave, res.wave_id)
    task = db.session.get(WmsPickTask, res.task_id) if res.task_id else None

    wh = (db.session.query(WmsWarehouse).filter_by(code='MAIN').first() or
          db.session.query(WmsWarehouse).filter_by(code=(wave.source_warehouse_code if wave else 'MAIN')).first())
    if not wh:
        print(f"[WMS] reallocation search: warehouse not found for reservation={reservation_id}")
        return {'qty_reallocated': 0, 'new_reservation_ids': [], 'remaining_uncovered': missing_qty}

    sku_display = task.sku if task else str(res.product_id)
    _realloc_bucket_preview = (res.stock_bucket or 'MAIN').upper()
    print(f"[WMS] reallocation sku={sku_display} bucket={_realloc_bucket_preview} missing={missing_qty} candidates=searching...")

    loc_type_priority = db.case(
        (WmsLocation.location_type == 'PICK', 0),
        else_=1
    )

    _realloc_bucket = (res.stock_bucket or 'MAIN').upper()
    candidates = (
        db.session.query(WmsInventory, WmsLocation)
        .join(WmsLocation, WmsLocation.id == WmsInventory.location_id)
        .filter(
            WmsInventory.stock_bucket == _realloc_bucket,
            WmsInventory.product_id == res.product_id,
            WmsLocation.is_active == True,
            WmsInventory.location_id != res.location_id,
        )
        .filter(
            (WmsInventory.on_hand_units - WmsInventory.allocated_units) > 0
        )
        .order_by(
            loc_type_priority,
            WmsInventory.on_hand_units - WmsInventory.allocated_units,
            WmsLocation.location,
            WmsLocation.box_number,
            WmsLocation.location_code,
        )
        .all()
    )

    print(f"[WMS] reallocation search sku={sku_display} missing={missing_qty} candidates={len(candidates)}")

    max_seq = db.session.query(func.max(WmsPickReservation.sequence_order)).filter_by(wave_id=res.wave_id).scalar() or 0

    remaining = missing_qty
    qty_reallocated = 0
    new_reservation_ids = []

    for inv, loc in candidates:
        if remaining <= 0:
            break
        available = (inv.on_hand_units or 0) - (inv.allocated_units or 0)
        if available <= 0:
            continue
        reserve_qty = min(available, remaining)
        inv.allocated_units = (inv.allocated_units or 0) + reserve_qty
        inv.updated_at = datetime.utcnow()

        max_seq += 1
        new_res = WmsPickReservation(
            wave_id=res.wave_id,
            task_id=res.task_id,
            product_id=res.product_id,
            location_id=loc.id,
            location_code=loc.location_code,
            stock_bucket=_realloc_bucket,
            qty_reserved=reserve_qty,
            qty_picked=0,
            status='OPEN',
            is_reallocation=True,
            reallocated_from_reservation_id=reservation_id,
            sequence_order=max_seq,
        )
        db.session.add(new_res)
        db.session.flush()

        db.session.add(WmsInventoryEvent(
            event_type='PICK_REALLOC_RESERVE',
            ref_type='pick_reservation',
            ref_id=str(new_res.id),
            warehouse_id=wh.id,
            location_id=loc.id,
            product_id=res.product_id,
            delta_units=0,
            delta_pallets=0,
            note=f"Reasignación: {reserve_qty} uds de {loc.location_code} para cubrir faltante en {res.location_code} res#{reservation_id}"
        ))

        new_reservation_ids.append(new_res.id)
        remaining -= reserve_qty
        qty_reallocated += reserve_qty
        print(f"[WMS] reallocate sku={sku_display} bucket={_realloc_bucket} "
              f"old_location={res.location_code} new_location={loc.location_code} qty={reserve_qty}")

    return {
        'qty_reallocated': qty_reallocated,
        'new_reservation_ids': new_reservation_ids,
        'remaining_uncovered': remaining,
    }


@app.route('/api/wms/mobile/reservations/<int:res_id>/issue', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_mobile_reservation_issue(res_id):
    res = db.session.get(WmsPickReservation, res_id)
    if not res:
        return jsonify({'error': 'Reservación no encontrada'}), 404
    wave = db.session.get(WmsPickWave, res.wave_id)
    if not wave or wave.status not in ('IN_PROGRESS', 'NEEDS_REVIEW'):
        return jsonify({'error': 'La wave no está activa'}), 400
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403
    if res.status not in ('OPEN', 'PARTIAL'):
        return jsonify({'error': f'Reservación ya finalizada (estado: {res.status})'}), 400

    data = request.get_json(silent=True) or {}
    missing_qty = data.get('missing_qty')
    reason_code = data.get('reason_code', '')
    operator_note = data.get('operator_note', '')

    if missing_qty is None:
        return jsonify({'error': 'missing_qty requerido'}), 400
    try:
        missing_qty = int(missing_qty)
    except (ValueError, TypeError):
        return jsonify({'error': 'missing_qty debe ser entero'}), 400
    if missing_qty <= 0:
        return jsonify({'error': 'missing_qty debe ser mayor a 0'}), 400
    if reason_code not in WMS_PICK_ISSUE_REASONS:
        return jsonify({'error': f'reason_code inválido. Opciones: {WMS_PICK_ISSUE_REASONS}'}), 400

    remaining_in_res = (res.qty_reserved or 0) - (res.qty_picked or 0)
    if missing_qty > remaining_in_res:
        missing_qty = remaining_in_res
    if missing_qty <= 0:
        return jsonify({'error': 'No hay cantidad pendiente en esta reservación'}), 400

    wh = (db.session.query(WmsWarehouse).filter_by(code='MAIN').first() or
          db.session.query(WmsWarehouse).filter_by(code=wave.source_warehouse_code).first())
    if wh:
        _bucket = (res.stock_bucket or 'MAIN').upper()
        inv = (
            db.session.query(WmsInventory)
            .filter_by(location_id=res.location_id, product_id=res.product_id, stock_bucket=_bucket)
            .first()
        )
        if inv:
            inv.allocated_units = max(0, (inv.allocated_units or 0) - missing_qty)
            inv.updated_at = datetime.utcnow()
        db.session.add(WmsInventoryEvent(
            event_type='PICK_SHORT_RELEASE',
            ref_type='pick_reservation',
            ref_id=str(res_id),
            warehouse_id=wh.id,
            location_id=res.location_id,
            product_id=res.product_id,
            delta_units=0,
            delta_pallets=0,
            note=f"Mobile short release: {missing_qty} uds liberadas en {res.location_code or res.location_id} razón={reason_code}"
        ))

    remaining_after = remaining_in_res - missing_qty
    if remaining_after <= 0:
        res.status = 'SHORT'
    else:
        res.status = 'PARTIAL'
    res.updated_at = datetime.utcnow()

    task = db.session.get(WmsPickTask, res.task_id) if res.task_id else None
    issue = WmsPickIssue(
        wave_id=wave.id,
        task_id=task.id if task else (res.task_id or 0),
        reservation_id=res.id,
        product_id=res.product_id,
        sku=task.sku if task else '',
        location_id=res.location_id,
        location_code=res.location_code,
        missing_qty=missing_qty,
        reason_code=reason_code,
        operator_note=operator_note or None,
        reported_by_user_id=current_user.id,
    )
    db.session.add(issue)

    print(f"[WMS] issue reported reservation={res_id} sku={task.sku if task else '?'} missing={missing_qty} reason={reason_code}")

    realloc_result = {'qty_reallocated': 0, 'new_reservation_ids': [], 'remaining_uncovered': missing_qty}
    if reason_code in WMS_REALLOC_ELIGIBLE_REASONS:
        realloc_result = try_reallocate_shortage_for_reservation(res_id, missing_qty)

    qty_reallocated = realloc_result['qty_reallocated']
    net_short = missing_qty - qty_reallocated

    if task:
        task.short_qty = (task.short_qty or 0) + net_short
        total_accounted = (task.qty_picked or 0) + task.short_qty
        if total_accounted >= task.qty_requested:
            if task.short_qty > 0 and qty_reallocated == 0:
                task.status = 'SHORT'
            else:
                task.status = 'IN_PROGRESS'
        else:
            task.status = 'IN_PROGRESS'
        task.updated_at = datetime.utcnow()

    if reason_code in ('DAMAGED', 'QUALITY_HOLD', 'MIXED_SKU') and wh:
        db.session.add(WmsInventoryEvent(
            event_type='QUALITY_FLAG',
            ref_type='pick_issue',
            ref_id='?',
            warehouse_id=wh.id,
            location_id=res.location_id,
            product_id=res.product_id,
            delta_units=0,
            delta_pallets=0,
            note=f"Incidencia calidad mobile: {reason_code} — {operator_note or ''} res #{res_id}"
        ))

    _wms_update_wave_counters(wave)
    wave_transitioned = False
    if wave.status == 'IN_PROGRESS' and (wave.short_units or 0) > 0 and net_short > 0:
        wave.status = 'NEEDS_REVIEW'
        wave_transitioned = True
    db.session.commit()

    if wave_transitioned:
        try:
            sync_plan_from_wave(wave.id, event_type='PICKING_SHORTAGE_REPORTED',
                                actor_user_id=current_user.id,
                                note=f'SKU {task.sku if task else "?"}: {missing_qty} faltantes ({reason_code}) via mobile; reasignados={qty_reallocated}')
        except Exception as _e:
            print(f"[MOBILE-WMS] WARNING: sync on mobile issue report failed: {_e}")

    next_res = get_next_mobile_pick_reservation(wave.id)
    return jsonify({
        'ok': True,
        'reservation_status': res.status,
        'task_status': task.status if task else None,
        'wave_status': wave.status,
        'has_next': next_res is not None,
        'next_reservation_id': next_res.id if next_res else None,
        'reallocation_qty': qty_reallocated,
        'reallocation_new_reservations': realloc_result['new_reservation_ids'],
        'net_short': net_short,
    })


@app.route('/api/wms/mobile/waves/<int:wave_id>/finish', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_mobile_wave_finish(wave_id):
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        return jsonify({'error': 'Wave no encontrada'}), 404
    if wave.assigned_to != current_user.id and not current_user.has_permission('admin:users'):
        return jsonify({'error': 'No autorizado'}), 403
    if wave.status not in ('IN_PROGRESS', 'NEEDS_REVIEW'):
        return jsonify({'error': f'Solo se puede finalizar en estado IN_PROGRESS o NEEDS_REVIEW (actual: {wave.status})'}), 400

    tasks = wave.tasks.all()
    incomplete = [t for t in tasks if t.status not in ('DONE', 'SHORT')]
    if incomplete:
        return jsonify({
            'error': f'Hay {len(incomplete)} tarea(s) pendiente(s). Completa o reporta incidencia para cada una.',
            'incomplete_skus': [t.sku for t in incomplete]
        }), 400

    wave.status = 'PICKED'
    wave.pick_finished_at = datetime.utcnow()
    _wms_update_wave_counters(wave)
    db.session.commit()
    try:
        _wms_rollup_operator_kpi(wave.assigned_to, date.today())
        db.session.commit()
    except Exception:
        db.session.rollback()
    log_audit(action='wms.wave.finish_mobile', entity_type='wms_pick_wave', entity_id=wave.id,
              status='success', message=f'Wave #{wave.id} finalizada via mobile por {current_user.username}')
    try:
        sync_plan_from_wave(wave_id, event_type='PICKING_COMPLETED', actor_user_id=current_user.id)
    except Exception as _e:
        print(f"[MOBILE-WMS] WARNING: sync on mobile wave finish failed: {_e}")
    summary = _mobile_wave_summary(wave)
    return jsonify({'ok': True, 'status': wave.status, **summary})


@app.route('/api/wms/mobile/scans', methods=['POST'])
@login_required
@require_permission('wms:view')
def api_wms_mobile_scan_log():
    data = request.get_json(silent=True) or {}
    wave_id = data.get('wave_id')
    scan_type = (data.get('scan_type') or '').upper()
    scanned_value = data.get('scanned_value', '').strip()
    expected_value = data.get('expected_value', '').strip()

    if not wave_id or not scanned_value or scan_type not in WMS_SCAN_TYPES:
        return jsonify({'error': 'wave_id, scan_type, scanned_value requeridos'}), 400

    is_match = scanned_value.upper() == (expected_value or '').upper()
    log = WmsPickScanLog(
        wave_id=wave_id,
        task_id=data.get('task_id'),
        reservation_id=data.get('reservation_id'),
        scan_type=scan_type,
        scanned_value=scanned_value,
        expected_value=expected_value or None,
        is_match=is_match,
        scanned_by_user_id=current_user.id,
    )
    db.session.add(log)
    try:
        db.session.commit()
    except Exception as _e:
        db.session.rollback()
        print(f"[MOBILE-WMS] scan log failed: {_e}")
    return jsonify({'ok': True, 'is_match': is_match})





def explain_distribution(product_id, store_id, prediction_qty, run_id=None):
    """
    Generate human-readable explanation for a distribution suggestion.
    Uses the same calculation logic as generate_predictions (SMA with optional stock adjustment).
    Returns a list of bullet points explaining the suggestion.
    """
    try:
        bullets = []
        
        product = Product.query.get(product_id)
        store = Store.query.get(store_id)
        
        if not product or not store:
            return ["Error: Producto o tienda no encontrados"]
        
        run_mode = "sma3_min3"
        run_meta = None
        use_stock = True
        if run_id:
            run_obj = Run.query.filter_by(run_id=run_id).first()
            if run_obj:
                run_mode = run_obj.mode or "sma3_min3"
                run_meta = f"{run_obj.folio or ''} {run_obj.responsable or ''} {run_obj.categoria or ''}".strip()
        
        if "ignore_stock" in run_mode:
            use_stock = False
        
        if run_mode.startswith("sma3"):
            win = 3
            if use_stock:
                method_label = "Promedio móvil 3 semanas (SMA3) ajustado por stock"
            else:
                method_label = "Promedio móvil 3 semanas (SMA3) sin ajuste de stock"
        elif run_mode.startswith("sma2"):
            win = 2
            if use_stock:
                method_label = "Promedio móvil 2 semanas (SMA2) ajustado por stock"
            else:
                method_label = "Promedio móvil 2 semanas (SMA2) sin ajuste de stock"
        else:
            win = 1
            if use_stock:
                method_label = "Última semana ajustado por stock"
            else:
                method_label = "Última semana sin ajuste de stock"
        
        # Primary window sales query
        sales_q = (
            db.session.query(
                db.func.strftime('%Y-%W', DistributionRecord.event_date).label('week'),
                db.func.sum(DistributionRecord.quantity).label('qty')
            )
            .filter(
                DistributionRecord.product_id == product_id,
                DistributionRecord.store_id == store_id
            )
            .group_by(db.func.strftime('%Y-%W', DistributionRecord.event_date))
            .order_by(db.func.strftime('%Y-%W', DistributionRecord.event_date).desc())
            .limit(win)
            .all()
        )
        
        weekly_totals = [int(r.qty) for r in sales_q]
        total_weeks = len(weekly_totals)
        total_sales = sum(weekly_totals) if weekly_totals else 0
        primary_sma_value = round(total_sales / max(total_weeks, 1), 1)
        
        store_stock = 0
        stock_date = "N/A"
        if use_stock:
            store_stock = get_store_operational_stock(store_id, product_id)
            latest_stock_row = (
                StockSnapshot.query
                .filter(
                    StockSnapshot.product_id == product_id,
                    StockSnapshot.store_id == store_id
                )
                .order_by(StockSnapshot.as_of_date.desc())
                .first()
            )
            stock_date = latest_stock_row.as_of_date if latest_stock_row else "N/A"
        
        # Stockout-aware backoff logic
        FALLBACK_WINDOW_WEEKS = 12
        backoff_applied = False
        fallback_sma_value = 0.0
        sma_value = primary_sma_value
        
        if total_sales == 0 and store_stock == 0:
            # Query fallback window (12 weeks)
            fallback_q = (
                db.session.query(
                    db.func.strftime('%Y-%W', DistributionRecord.event_date).label('week'),
                    db.func.sum(DistributionRecord.quantity).label('qty')
                )
                .filter(
                    DistributionRecord.product_id == product_id,
                    DistributionRecord.store_id == store_id
                )
                .group_by(db.func.strftime('%Y-%W', DistributionRecord.event_date))
                .order_by(db.func.strftime('%Y-%W', DistributionRecord.event_date).desc())
                .limit(FALLBACK_WINDOW_WEEKS)
                .all()
            )
            fallback_totals = [int(r.qty) for r in fallback_q]
            fallback_sum = sum(fallback_totals) if fallback_totals else 0
            if fallback_sum > 0:
                fallback_sma_value = round(fallback_sum / min(len(fallback_totals), FALLBACK_WINDOW_WEEKS), 1)
                sma_value = fallback_sma_value
                backoff_applied = True
        
        cd_stock = get_cd_operational_stock(product_id)
        
        if use_stock:
            raw_suggested = max(int(round(sma_value)) - store_stock, 0)
        else:
            raw_suggested = int(round(sma_value))
        
        bullets.append(f"Método: {method_label}")
        if run_meta:
            bullets.append(f"Run: {run_meta}")
        
        if backoff_applied:
            bullets.append(f"BACKOFF STOCKOUT: Tienda sin stock y sin ventas en ventana primaria ({win} semanas)")
            bullets.append(f"Se usa promedio de 12 semanas en lugar de SMA{win}")
            bullets.append(f"Ventas últimas 12 semanas: {int(fallback_sum)} unidades")
            bullets.append(f"Promedio semanal (fallback 12 sem): {sma_value} unidades")
        elif total_weeks > 0:
            weeks_str = ", ".join([str(w) for w in weekly_totals])
            bullets.append(f"Ventas últimas {total_weeks} semanas: [{weeks_str}]")
            bullets.append(f"Promedio semanal (SMA{win}): {sma_value} unidades")
        else:
            bullets.append("Sin historial de ventas reciente")
        
        if use_stock:
            bullets.append(f"Stock tienda actual: {store_stock} unidades (fecha: {stock_date})")
            if backoff_applied:
                bullets.append(f"Cálculo: Fallback ({sma_value}) - Stock tienda ({store_stock}) = {raw_suggested}")
            else:
                bullets.append(f"Cálculo: SMA{win} ({sma_value}) - Stock tienda ({store_stock}) = {raw_suggested}")
        else:
            bullets.append("Ajuste de stock: desactivado para este run")
            bullets.append(f"Cálculo: SMA{win} ({sma_value}) = {raw_suggested}")
        
        bullets.append(f"Stock CD disponible: {cd_stock} unidades")
        
        if cd_stock > 0:
            if prediction_qty < raw_suggested:
                bullets.append(f"Limitado por disponibilidad CD: {prediction_qty} de {raw_suggested} unidades asignadas")
            elif prediction_qty == 0 and raw_suggested > 0:
                bullets.append("Sin stock disponible en CD para cubrir sugerencia")
        elif cd_stock == 0 and raw_suggested > 0:
            bullets.append("Sin stock en CD - no se puede enviar mercancía")
        
        bullets.append(f"Cantidad final sugerida: {prediction_qty} unidades")
        
        return bullets
    except Exception as e:
        return [f"Error generando explicación: {str(e)}"]


def explain_forecast(sku, horizon_weeks=8, lead_time_weeks=4, safety_pct=0.1, store_filter=None):
    """
    Generate human-readable explanation for a forecast purchase suggestion.
    Uses the same calculation logic as Forecast V2 page (avg_last4 weeks).
    Returns a list of bullet points explaining the suggestion.
    """
    try:
        today = date.today()
        bullets = []
        
        product = Product.query.filter_by(sku=sku).first()
        if not product:
            return ["Error: SKU no encontrado"]
        
        week_expr = db.func.strftime('%Y-%W', DistributionRecord.event_date)
        
        weekly_q = (
            db.session.query(
                week_expr.label('week'),
                db.func.sum(DistributionRecord.quantity).label('qty')
            )
            .filter(DistributionRecord.product_id == product.id)
        )
        
        store_name = store_filter
        if store_filter:
            store = Store.query.filter_by(name=store_filter).first()
            if store:
                weekly_q = weekly_q.filter(DistributionRecord.store_id == store.id)
        
        weekly_q = (
            weekly_q
            .group_by(week_expr)
            .order_by(week_expr.desc())
            .limit(4)
            .all()
        )
        
        weekly_values = [int(r.qty) for r in weekly_q]
        num_weeks = len(weekly_values)
        total_last4 = sum(weekly_values) if weekly_values else 0
        avg_last4 = round(total_last4 / max(num_weeks, 1), 1)
        
        cd_stock = get_cd_operational_stock(product.id)

        forecast_total = avg_last4 * horizon_weeks
        demand_lead_time = avg_last4 * lead_time_weeks
        safety_units = int(round(avg_last4 * lead_time_weeks * safety_pct))
        
        total_required = forecast_total + demand_lead_time + safety_units
        suggested_purchase = max(0, int(round(total_required - cd_stock)))
        
        woc_cd = round(cd_stock / max(avg_last4, 0.01), 1) if avg_last4 > 0 else 0
        
        bullets.append(f"SKU: {sku}")
        if store_name:
            bullets.append(f"Tienda: {store_name}")
        else:
            bullets.append("Todas las tiendas")
        
        if num_weeks > 0:
            weeks_str = ", ".join([str(w) for w in weekly_values])
            bullets.append(f"Ventas últimas {num_weeks} semanas: [{weeks_str}]")
        else:
            bullets.append("Sin historial de ventas reciente")
        
        bullets.append(f"Promedio semanal (últimas 4 sem): {avg_last4} unidades")
        bullets.append(f"Horizonte de cobertura: {horizon_weeks} semanas")
        bullets.append(f"Forecast horizonte: {avg_last4} × {horizon_weeks} = {int(forecast_total)} unidades")
        
        bullets.append(f"Lead time: {lead_time_weeks} semanas")
        bullets.append(f"Demanda lead time: {avg_last4} × {lead_time_weeks} = {int(demand_lead_time)} unidades")
        
        bullets.append(f"Stock de seguridad: {int(safety_pct * 100)}%")
        bullets.append(f"Unidades de seguridad: {safety_units} unidades")
        
        bullets.append(f"Stock CD actual: {cd_stock} unidades")
        bullets.append(f"Cobertura CD: {woc_cd} semanas")
        
        bullets.append(f"Requerimiento total: {int(total_required)} unidades")
        bullets.append(f"Cálculo compra: {int(total_required)} - {cd_stock} = {suggested_purchase}")
        bullets.append(f"Compra sugerida: {suggested_purchase} unidades")
        
        return bullets
    except Exception as e:
        return [f"Error generando explicación: {str(e)}"]


@app.route('/api/explain/distribution')
@login_required
def api_explain_distribution():
    """API endpoint for distribution explainability."""
    product_id = request.args.get('product_id', type=int)
    store_id = request.args.get('store_id', type=int)
    qty = request.args.get('qty', 0, type=int)
    run_id = request.args.get('run_id', '')
    
    if not product_id or not store_id:
        return jsonify({'error': 'Se requiere product_id y store_id', 'bullets': []}), 400
    
    product = Product.query.get(product_id)
    store = Store.query.get(store_id)
    
    if not product:
        return jsonify({'error': 'Producto no encontrado', 'bullets': []}), 404
    if not store:
        return jsonify({'error': 'Tienda no encontrada', 'bullets': []}), 404
    
    bullets = explain_distribution(product_id, store_id, qty, run_id)
    
    return jsonify({
        'sku': product.sku,
        'product_name': product.name,
        'store_name': store.name,
        'quantity': qty,
        'bullets': bullets
    })


@app.route('/api/explain/forecast')
@login_required
def api_explain_forecast():
    """API endpoint for forecast explainability."""
    sku = request.args.get('sku', '').strip()
    horizon_weeks = request.args.get('horizon_weeks', 8, type=int)
    lead_time_weeks = request.args.get('lead_time_weeks', 4, type=float)
    safety_pct = request.args.get('safety_pct', 0.1, type=float)
    store_filter = request.args.get('store', '').strip() or None
    
    if not sku:
        return jsonify({'error': 'Se requiere SKU', 'bullets': []}), 400
    
    product = Product.query.filter_by(sku=sku).first()
    if not product:
        return jsonify({'error': 'SKU no encontrado', 'bullets': []}), 404
    
    bullets = explain_forecast(sku, horizon_weeks, lead_time_weeks, safety_pct, store_filter)
    
    return jsonify({
        'sku': sku,
        'product_name': product.name,
        'store': store_filter or 'Todas',
        'bullets': bullets
    })






def ensure_ai_schema():
    from sqlalchemy import inspect
    inspector = inspect(db.engine)
    table_names = inspector.get_table_names()
    if 'ai_run_insight' not in table_names:
        AiRunInsight.__table__.create(db.engine)
        print("[AI] Created ai_run_insight table")
    app.logger.info(f"[AI] AI_ENABLED={os.environ.get('AI_ENABLED', '0')}")
    print("[AI] AIAnalysis table ready")


def ensure_inventory_schema():
    """Ensure inventory ledger tables exist and baseline rows are initialized."""
    from sqlalchemy import inspect, text

    # Backfill de columnas vía ALTER TABLE crudo: solo aplica a instalaciones
    # SQLite antiguas (usa tipos SQLite-only como BOOLEAN DEFAULT 1/DATETIME).
    # En una BD nueva (Postgres/Supabase) estas columnas ya existen vía
    # db.create_all(), así que se omite este backfill.
    is_sqlite = db.engine.dialect.name == 'sqlite'

    inspector = inspect(db.engine)
    table_names = inspector.get_table_names()
    
    tables_created = []
    if 'inventory_baseline' not in table_names:
        InventoryBaseline.__table__.create(db.engine)
        tables_created.append('inventory_baseline')
    if 'inventory_event' not in table_names:
        InventoryEvent.__table__.create(db.engine)
        tables_created.append('inventory_event')
    if 'product_hold' not in table_names:
        ProductHold.__table__.create(db.engine)
        tables_created.append('product_hold')
    
    if tables_created:
        print(f"[INVENTORY] Created tables: {', '.join(tables_created)}")
    
    if is_sqlite and 'product' in table_names:
        product_cols = [col['name'] for col in inspector.get_columns('product')]
        col_defs = {
            'eligible_for_distribution': "BOOLEAN DEFAULT 1",
            'risk_score': "FLOAT",
            'risk_reason': "TEXT",
            'is_on_hold': "BOOLEAN DEFAULT 0",
            'hold_reason': "TEXT",
            'hold_source': "VARCHAR(50)",
            'hold_created_at': "DATETIME",
        }
        for col_name, col_type in col_defs.items():
            if col_name not in product_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(f"ALTER TABLE product ADD COLUMN {col_name} {col_type}"))
                    conn.commit()
                print(f"[INVENTORY] Added column product.{col_name}")

    if is_sqlite and 'stock_cd' in table_names:
        stock_cd_cols = [col['name'] for col in inspector.get_columns('stock_cd')]
        if 'quality_status' not in stock_cd_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE stock_cd ADD COLUMN quality_status VARCHAR(20) DEFAULT 'OK'"))
                conn.commit()
            print("[INVENTORY] Added column stock_cd.quality_status")
        if 'problem_reason' not in stock_cd_cols:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE stock_cd ADD COLUMN problem_reason TEXT"))
                conn.commit()
            print("[INVENTORY] Added column stock_cd.problem_reason")

    if is_sqlite and 'distribution_plan_line' in table_names:
        dpl_cols = [col['name'] for col in inspector.get_columns('distribution_plan_line')]
        dpl_new_cols = {
            'qty_suggested': 'INTEGER',
            'qty_final': 'INTEGER',
            'is_manually_adjusted': 'BOOLEAN DEFAULT 0',
            'adjustment_note': 'TEXT',
        }
        for col_name, col_type in dpl_new_cols.items():
            if col_name not in dpl_cols:
                with db.engine.connect() as conn:
                    conn.execute(text(f"ALTER TABLE distribution_plan_line ADD COLUMN {col_name} {col_type}"))
                    conn.commit()
                print(f"[DIST] Added column distribution_plan_line.{col_name}")

    if 'distribution_adjustment_log' not in table_names:
        DistributionAdjustmentLog.__table__.create(db.engine)
        print("[DIST] Created distribution_adjustment_log table")

    cd_baseline = InventoryBaseline.query.filter_by(scope='cd').first()
    if not cd_baseline:
        latest_cd = db.session.query(func.max(StockCD.as_of_date)).scalar()
        bl_date = latest_cd if latest_cd else date.today()
        db.session.add(InventoryBaseline(scope='cd', baseline_date=bl_date))
        db.session.commit()
        print(f"[INVENTORY] Created CD baseline: {bl_date}")
    
    store_baseline = InventoryBaseline.query.filter_by(scope='store').first()
    if not store_baseline:
        latest_store = db.session.query(func.max(StockSnapshot.as_of_date)).scalar()
        bl_date = latest_store if latest_store else date.today()
        db.session.add(InventoryBaseline(scope='store', baseline_date=bl_date))
        db.session.commit()
        print(f"[INVENTORY] Created store baseline: {bl_date}")


def seed_rbac():
    """Seed Role, Permission, RolePermission tables from ROLE_PERMISSIONS dict. Idempotent."""
    try:
        all_codes = set()
        for codes in ROLE_PERMISSIONS.values():
            all_codes.update(codes)

        # code -> nombre de bucket de PERMISSION_MODULES (ej. "wms:pick" -> "WMS"),
        # para que Permission.module coincida con lo que la UI de roles agrupa.
        code_to_module_bucket = {
            code: bucket_name
            for bucket_name, codes in PERMISSION_MODULES.items()
            for code in codes
        }

        for code in sorted(all_codes):
            if not Permission.query.filter_by(code=code).first():
                module = code_to_module_bucket.get(code) or (code.split(':')[0] if ':' in code else code)
                description = PERMISSION_LABELS.get(code, {}).get('description', code)
                perm = Permission(code=code, module=module, description=description)
                db.session.add(perm)

        # Backfill: permisos ya existentes cuya description nunca se personalizó
        # (quedó igual al code, del seed original antes de tener labels humanos).
        for perm in Permission.query.filter(Permission.description == Permission.code).all():
            label_info = PERMISSION_LABELS.get(perm.code)
            if label_info:
                perm.description = label_info['description']
            bucket = code_to_module_bucket.get(perm.code)
            if bucket:
                perm.module = bucket
        db.session.flush()

        for role_name in ROLES:
            if not Role.query.filter_by(name=role_name).first():
                role = Role(name=role_name, description=role_name, is_active=True)
                db.session.add(role)
        db.session.flush()

        for role_name, codes in ROLE_PERMISSIONS.items():
            role = Role.query.filter_by(name=role_name).first()
            if not role:
                continue
            existing_perm_ids = {
                rp.permission_id
                for rp in RolePermission.query.filter_by(role_id=role.id).all()
            }
            for code in codes:
                perm = Permission.query.filter_by(code=code).first()
                if perm and perm.id not in existing_perm_ids:
                    db.session.add(RolePermission(role_id=role.id, permission_id=perm.id))

        db.session.commit()

        unmapped = User.query.filter(User.role_id == None).all()
        for user in unmapped:
            role_obj = Role.query.filter_by(name=user.role).first()
            if not role_obj:
                role_obj = Role.query.filter_by(name='Viewer').first()
            if role_obj:
                user.role_id = role_obj.id
        db.session.commit()
        app.logger.debug(f"[RBAC] Seeded roles/permissions; mapped {len(unmapped)} users")
    except Exception as e:
        db.session.rollback()
        app.logger.debug(f"[RBAC] Seed warning: {e}")


# ====================================================================
# ============ Internal Replenishment (Reabastecimiento) =============
# ====================================================================

def _replen_loc_label(loc):
    """Compact display label for a WmsLocation."""
    if not loc:
        return ''
    if loc.location and loc.box_number:
        return f"{loc.location} | Caja {loc.box_number}"
    return loc.location_code or ''


def generate_replenishment_suggestions(stock_bucket=None, location_filter=None,
                                       sku_filter=None, only_urgent=False):
    """
    Scan PICK locations and produce internal replenishment suggestions
    BULK→PICK (or any non-PICK→PICK) within the same stock bucket.

    Returns a list of dicts (not persisted).
    """
    suggestions = []
    buckets_to_scan = [stock_bucket] if stock_bucket else list(WMS_STOCK_BUCKETS)

    pick_q = WmsLocation.query.filter(
        WmsLocation.is_active == True,
        WmsLocation.location_type == 'PICK',
        WmsLocation.min_units.isnot(None),
        WmsLocation.target_units.isnot(None),
    )
    if location_filter:
        like = f"%{location_filter.strip()}%"
        pick_q = pick_q.filter(db.or_(
            WmsLocation.location_code.ilike(like),
            WmsLocation.location.ilike(like),
        ))
    pick_locs = pick_q.all()

    for pick_loc in pick_locs:
        min_u = int(pick_loc.min_units or 0)
        tgt_u = int(pick_loc.target_units or 0)
        if min_u <= 0 or tgt_u <= min_u:
            continue

        for bucket in buckets_to_scan:
            inv_rows = (db.session.query(WmsInventory, Product)
                        .join(Product, Product.id == WmsInventory.product_id)
                        .filter(WmsInventory.location_id == pick_loc.id,
                                WmsInventory.stock_bucket == bucket)
                        .all())

            for inv, prod in inv_rows:
                if sku_filter and sku_filter.strip().lower() not in (prod.sku or '').lower():
                    continue
                available = int(inv.on_hand_units or 0) - int(inv.allocated_units or 0)
                if available >= min_u:
                    continue

                needed = tgt_u - available
                if needed <= 0:
                    continue
                is_urgent = int(inv.allocated_units or 0) > 0
                if only_urgent and not is_urgent:
                    continue

                src_q = (db.session.query(WmsInventory, WmsLocation)
                         .join(WmsLocation, WmsLocation.id == WmsInventory.location_id)
                         .filter(WmsInventory.product_id == prod.id,
                                 WmsInventory.stock_bucket == bucket,
                                 WmsLocation.is_active == True,
                                 WmsLocation.id != pick_loc.id,
                                 WmsLocation.warehouse_id == pick_loc.warehouse_id,
                                 WmsLocation.location_type != 'PICK')
                         .all())

                src_rows = sorted(
                    src_q,
                    key=lambda t: (
                        0 if (t[1].location_type or '').upper() == 'BULK' else 1,
                        -(int(t[0].on_hand_units or 0) - int(t[0].allocated_units or 0)),
                    )
                )

                remaining = needed
                for src_inv, src_loc in src_rows:
                    if remaining <= 0:
                        break
                    src_avail = int(src_inv.on_hand_units or 0) - int(src_inv.allocated_units or 0)
                    if src_avail <= 0:
                        continue
                    take = min(src_avail, remaining)
                    if take <= 0:
                        continue
                    suggestions.append({
                        'product_id': prod.id,
                        'sku': prod.sku,
                        'product_name': prod.name or prod.sku,
                        'stock_bucket': bucket,
                        'source_location_id': src_loc.id,
                        'source_location': src_loc.location,
                        'source_box_number': src_loc.box_number,
                        'source_location_code': src_loc.location_code,
                        'source_location_label': _replen_loc_label(src_loc),
                        'source_location_type': src_loc.location_type or 'BULK',
                        'source_available': src_avail,
                        'dest_location_id': pick_loc.id,
                        'dest_location': pick_loc.location,
                        'dest_box_number': pick_loc.box_number,
                        'dest_location_code': pick_loc.location_code,
                        'dest_location_label': _replen_loc_label(pick_loc),
                        'dest_available': available,
                        'min_units': min_u,
                        'target_units': tgt_u,
                        'qty_suggested': take,
                        'is_urgent': is_urgent,
                    })
                    print(f"[REPL] suggestion sku={prod.sku} bucket={bucket} "
                          f"source={src_loc.location_code} dest={pick_loc.location_code} qty={take}"
                          + (" URGENT" if is_urgent else ""))
                    remaining -= take

                if remaining > 0 and needed > 0 and not src_rows:
                    print(f"[REPL] blocked because source stock insufficient sku={prod.sku} "
                          f"bucket={bucket} dest={pick_loc.location_code} needed={needed}")

    suggestions.sort(key=lambda s: (0 if s['is_urgent'] else 1, s['sku']))
    return suggestions


def _next_replen_code():
    last = WmsReplenishmentRun.query.order_by(WmsReplenishmentRun.id.desc()).first()
    n = (last.id + 1) if last else 1
    return f"REPL-{datetime.utcnow().strftime('%Y%m%d')}-{n:04d}"


def _create_replen_run(suggestions, bucket, user_id, note=None):
    """Persist a replenishment run + tasks. Returns the run."""
    run = WmsReplenishmentRun(
        code=_next_replen_code(),
        created_by_user_id=user_id,
        status='DRAFT',
        stock_bucket=bucket,
        note=note,
    )
    db.session.add(run)
    db.session.flush()

    for s in suggestions:
        if int(s.get('qty_suggested') or 0) <= 0:
            continue
        t = WmsReplenishmentTask(
            run_id=run.id,
            product_id=s['product_id'],
            sku=s['sku'],
            product_name=s.get('product_name'),
            stock_bucket=s['stock_bucket'],
            source_location_id=s['source_location_id'],
            source_location=s.get('source_location'),
            source_box_number=s.get('source_box_number'),
            source_location_code=s.get('source_location_code'),
            dest_location_id=s['dest_location_id'],
            dest_location=s.get('dest_location'),
            dest_box_number=s.get('dest_box_number'),
            dest_location_code=s.get('dest_location_code'),
            qty_suggested=int(s['qty_suggested']),
            is_urgent=bool(s.get('is_urgent')),
            status='OPEN',
        )
        db.session.add(t)

    db.session.commit()
    print(f"[REPL] run created id={run.id} code={run.code} tasks={run.tasks.count()} bucket={bucket}")
    return run


def _apply_replen_task(task, qty_confirmed, user_id):
    """
    Apply a confirmed replenishment task: decrement source, increment dest,
    write WmsMoveRun + WmsMoveLine + WmsInventoryEvent.
    Atomic: single commit at end, full rollback on any error.
    Returns (ok, error_msg).
    """
    qty = int(qty_confirmed or 0)
    if qty <= 0:
        return False, 'Cantidad debe ser > 0.'
    if qty > int(task.qty_suggested or 0):
        return False, f'Cantidad excede la sugerida ({task.qty_suggested}).'

    try:
        # Re-read task in this transaction to detect concurrent confirmation
        live_task = (db.session.query(WmsReplenishmentTask)
                     .filter(WmsReplenishmentTask.id == task.id)
                     .with_for_update(of=WmsReplenishmentTask, nowait=False)
                     .first()) if db.engine.dialect.name != 'sqlite' else \
                    db.session.get(WmsReplenishmentTask, task.id)
        if not live_task:
            return False, 'Tarea no encontrada.'
        if live_task.status == 'DONE':
            return False, 'Tarea ya completada.'
        if live_task.status == 'CANCELLED':
            return False, 'Tarea cancelada.'

        src_inv = (WmsInventory.query
                   .filter_by(location_id=live_task.source_location_id,
                              product_id=live_task.product_id,
                              stock_bucket=live_task.stock_bucket)
                   .first())
        if not src_inv:
            return False, 'No hay inventario en origen para este SKU/bucket.'
        src_avail = int(src_inv.on_hand_units or 0) - int(src_inv.allocated_units or 0)
        if src_avail < qty:
            print(f"[REPL] blocked because source stock insufficient sku={live_task.sku} "
                  f"available={src_avail} requested={qty}")
            return False, f'Origen sólo tiene {src_avail} disponibles.'

        dest_loc = db.session.get(WmsLocation, live_task.dest_location_id)
        src_loc = db.session.get(WmsLocation, live_task.source_location_id)
        if not dest_loc:
            return False, 'Ubicación destino inexistente.'
        if not src_loc:
            return False, 'Ubicación origen inexistente.'
        if src_loc.warehouse_id != dest_loc.warehouse_id:
            return False, 'Origen y destino están en almacenes distintos.'

        dest_inv = (WmsInventory.query
                    .filter_by(location_id=live_task.dest_location_id,
                               product_id=live_task.product_id,
                               stock_bucket=live_task.stock_bucket)
                    .first())
        if not dest_inv:
            dest_inv = WmsInventory(
                warehouse_id=dest_loc.warehouse_id,
                location_id=dest_loc.id,
                product_id=live_task.product_id,
                stock_bucket=live_task.stock_bucket,
                on_hand_units=0,
                allocated_units=0,
            )
            db.session.add(dest_inv)
            db.session.flush()

        if dest_loc.target_units is not None:
            new_dest_total = int(dest_inv.on_hand_units or 0) + qty
            if new_dest_total > int(dest_loc.target_units):
                return False, f'Destino se pasaría de target ({dest_loc.target_units}).'

        src_inv.on_hand_units = int(src_inv.on_hand_units or 0) - qty
        dest_inv.on_hand_units = int(dest_inv.on_hand_units or 0) + qty

        move_run = WmsMoveRun(
            created_by_user_id=user_id,
            note=f"REPL run #{live_task.run_id} task #{live_task.id} sku={live_task.sku} bucket={live_task.stock_bucket}",
            status='POSTED',
            total_lines=1,
            total_units=qty,
        )
        db.session.add(move_run)
        db.session.flush()
        db.session.add(WmsMoveLine(
            move_run_id=move_run.id,
            from_location_id=live_task.source_location_id,
            to_location_id=live_task.dest_location_id,
            product_id=live_task.product_id,
            units=qty,
            pallets=0,
            reason=f"REPL #{live_task.run_id}/{live_task.id}",
        ))
        db.session.add(WmsInventoryEvent(
            event_type='REPLEN_OUT', ref_type='replen_task', ref_id=str(live_task.id),
            warehouse_id=src_loc.warehouse_id, location_id=live_task.source_location_id,
            product_id=live_task.product_id, delta_units=-qty,
            note=f"REPL run #{live_task.run_id} bucket={live_task.stock_bucket}",
        ))
        db.session.add(WmsInventoryEvent(
            event_type='REPLEN_IN', ref_type='replen_task', ref_id=str(live_task.id),
            warehouse_id=dest_loc.warehouse_id, location_id=live_task.dest_location_id,
            product_id=live_task.product_id, delta_units=qty,
            note=f"REPL run #{live_task.run_id} bucket={live_task.stock_bucket}",
        ))

        live_task.qty_confirmed = qty
        live_task.status = 'DONE'
        live_task.completed_at = datetime.utcnow()
        live_task.completed_by_user_id = user_id

        run = db.session.get(WmsReplenishmentRun, live_task.run_id)
        if run and run.status in ('DRAFT', 'ASSIGNED'):
            run.status = 'IN_PROGRESS'
        if run:
            # Count remaining open tasks INCLUDING the one we just marked DONE in session
            open_left = (db.session.query(WmsReplenishmentTask)
                         .filter(WmsReplenishmentTask.run_id == run.id,
                                 WmsReplenishmentTask.status.in_(['OPEN', 'IN_PROGRESS']),
                                 WmsReplenishmentTask.id != live_task.id)
                         .count())
            if open_left == 0:
                run.status = 'COMPLETED'

        db.session.commit()
    except Exception as e:
        db.session.rollback()
        app.logger.warning(f"[REPL] ERROR confirming task #{task.id}: {e}")
        return False, f'Error interno: {e}'

    print(f"[REPL] task confirmed sku={task.sku} qty={qty} "
          f"source={task.source_location_code} dest={task.dest_location_code}")
    try:
        log_audit('wms_replen_confirm', status='success',
                  message=f"Replen task #{task.id} sku={task.sku} qty={qty}",
                  entity_type='replen_task', entity_id=task.id,
                  metadata={'run_id': task.run_id, 'sku': task.sku, 'qty': qty,
                            'bucket': task.stock_bucket})
    except Exception:
        pass
    return True, None


# ---------- Desktop routes ----------
@app.route('/wms/replenishment')
@login_required
@require_permission('wms:replen_manage')
def wms_replenishment_list():
    bucket = (request.args.get('stock_bucket') or '').strip().upper() or None
    only_urgent = request.args.get('only_urgent') in ('1', 'on', 'true')
    suggestions = []
    try:
        suggestions = generate_replenishment_suggestions(
            stock_bucket=bucket, only_urgent=only_urgent)
    except Exception as e:
        app.logger.warning(f"[REPL] list suggestions error: {e}")
    pending = (WmsReplenishmentRun.query
               .filter(WmsReplenishmentRun.status.in_(('DRAFT', 'ASSIGNED', 'IN_PROGRESS')))
               .order_by(WmsReplenishmentRun.id.desc()).limit(50).all())
    runs = (WmsReplenishmentRun.query
            .order_by(WmsReplenishmentRun.id.desc()).limit(100).all())
    urgent_count = sum(1 for s in suggestions if s.get('is_urgent'))
    return render_template('wms_replenishment.html',
                           suggestions=suggestions[:80],
                           total_suggestions=len(suggestions),
                           urgent_count=urgent_count,
                           pending=pending, runs=runs,
                           buckets=WMS_STOCK_BUCKETS,
                           bucket=bucket or '',
                           only_urgent=only_urgent,
                           statuses=WMS_REPLEN_RUN_STATUSES)


@app.route('/wms/replenishment/new', methods=['GET', 'POST'])
@login_required
@require_permission('wms:replen_manage')
def wms_replenishment_new():
    suggestions = []
    selected_ids = set()
    bucket = request.values.get('stock_bucket', '').strip().upper() or None
    loc_filter = request.values.get('location_filter', '').strip() or None
    sku_filter = request.values.get('sku_filter', '').strip() or None
    only_urgent = request.values.get('only_urgent') in ('1', 'on', 'true')

    if request.method == 'POST' and request.form.get('action') == 'create_run':
        items = []
        for key, val in request.form.items():
            if not key.startswith('sel_'):
                continue
            try:
                idx = int(key[4:])
            except ValueError:
                continue
            try:
                qty = int(request.form.get(f'qty_{idx}') or 0)
            except (ValueError, TypeError):
                qty = 0
            if qty <= 0:
                continue
            row_bucket = (request.form.get(f'bucket_{idx}') or '').upper()
            if row_bucket not in WMS_STOCK_BUCKETS:
                continue
            try:
                items.append({
                    'product_id': int(request.form.get(f'pid_{idx}')),
                    'sku': request.form.get(f'sku_{idx}', ''),
                    'product_name': request.form.get(f'pname_{idx}', ''),
                    'stock_bucket': row_bucket,
                    'source_location_id': int(request.form.get(f'srcid_{idx}')),
                    'source_location': request.form.get(f'srcloc_{idx}', ''),
                    'source_box_number': request.form.get(f'srcbox_{idx}', '') or None,
                    'source_location_code': request.form.get(f'srccode_{idx}', ''),
                    'dest_location_id': int(request.form.get(f'dstid_{idx}')),
                    'dest_location': request.form.get(f'dstloc_{idx}', ''),
                    'dest_box_number': request.form.get(f'dstbox_{idx}', '') or None,
                    'dest_location_code': request.form.get(f'dstcode_{idx}', ''),
                    'qty_suggested': qty,
                    'is_urgent': request.form.get(f'urg_{idx}') in ('1', 'on', 'true'),
                })
            except (ValueError, TypeError):
                continue
        if not items:
            flash('No se seleccionaron tareas.', 'warning')
            return redirect(url_for('wms_replenishment_new'))
        # Group by bucket to enforce never-mix rule: one run per bucket
        by_bucket = {}
        for it in items:
            by_bucket.setdefault(it['stock_bucket'], []).append(it)
        note_txt = request.form.get('note', '').strip() or None
        created = []
        for buck, items_b in by_bucket.items():
            run = _create_replen_run(items_b, buck, current_user.id, note=note_txt)
            log_audit('wms_replen_run_create', status='success',
                      message=f"Replen run {run.code} con {len(items_b)} tareas",
                      entity_type='replen_run', entity_id=run.id,
                      metadata={'bucket': buck, 'tasks': len(items_b)})
            created.append(run)
        if len(created) == 1:
            r = created[0]
            flash(f'Run {r.code} creado con {len(by_bucket[r.stock_bucket])} tareas.', 'success')
            return redirect(url_for('wms_replenishment_detail', run_id=r.id))
        flash(f'{len(created)} runs creados (uno por bucket): ' +
              ', '.join(r.code for r in created), 'success')
        return redirect(url_for('wms_replenishment_list'))

    do_generate = request.method == 'POST' and request.form.get('action') == 'generate'
    if do_generate or request.args.get('generate') == '1':
        suggestions = generate_replenishment_suggestions(
            stock_bucket=bucket, location_filter=loc_filter,
            sku_filter=sku_filter, only_urgent=only_urgent)
        selected_ids = set(range(len(suggestions)))

    return render_template('wms_replenishment_new.html',
                           suggestions=suggestions,
                           selected_ids=selected_ids,
                           buckets=WMS_STOCK_BUCKETS,
                           bucket=bucket or '',
                           location_filter=loc_filter or '',
                           sku_filter=sku_filter or '',
                           only_urgent=only_urgent)


@app.route('/wms/replenishment/<int:run_id>')
@login_required
@require_permission('wms:replen_manage')
def wms_replenishment_detail(run_id):
    run = db.session.get(WmsReplenishmentRun, run_id)
    if not run:
        flash('Run no encontrado.', 'danger')
        return redirect(url_for('wms_replenishment_list'))
    tasks = run.tasks.order_by(WmsReplenishmentTask.is_urgent.desc(),
                               WmsReplenishmentTask.sku).all()
    operators = _users_with_permission('wms:replen_execute')
    return render_template('wms_replenishment_detail.html',
                           run=run, tasks=tasks, operators=operators,
                           statuses=WMS_REPLEN_RUN_STATUSES)


@app.route('/wms/replenishment/<int:run_id>/assign', methods=['POST'])
@login_required
@require_permission('wms:replen_manage')
def wms_replenishment_assign(run_id):
    run = db.session.get(WmsReplenishmentRun, run_id)
    if not run:
        flash('Run no encontrado.', 'danger')
        return redirect(url_for('wms_replenishment_list'))
    if run.status not in ('DRAFT', 'ASSIGNED'):
        flash(f'Run en estado {run.status}: no se puede reasignar.', 'warning')
        return redirect(url_for('wms_replenishment_detail', run_id=run_id))
    try:
        uid = int(request.form.get('assigned_to_user_id') or 0) or None
    except ValueError:
        uid = None
    run.assigned_to_user_id = uid
    run.status = 'ASSIGNED' if uid else 'DRAFT'
    db.session.commit()
    log_audit('wms_replen_assign', status='success',
              message=f"Replen run {run.code} assigned to user_id={uid}",
              entity_type='replen_run', entity_id=run.id)
    flash('Asignación actualizada.', 'success')
    return redirect(url_for('wms_replenishment_detail', run_id=run_id))


@app.route('/wms/replenishment/<int:run_id>/task/<int:task_id>/confirm', methods=['POST'])
@login_required
def wms_replenishment_confirm_task(run_id, task_id):
    if not (current_user.has_permission('wms:replen_manage') or
            current_user.has_permission('wms:replen_execute')):
        flash('Sin permiso.', 'danger')
        return redirect(url_for('wms_replenishment_list'))
    task = db.session.get(WmsReplenishmentTask, task_id)
    if not task or task.run_id != run_id:
        flash('Tarea no encontrada.', 'danger')
        return redirect(url_for('wms_replenishment_detail', run_id=run_id))
    run = db.session.get(WmsReplenishmentRun, run_id)
    if (not current_user.has_permission('wms:replen_manage') and
            run and run.assigned_to_user_id != current_user.id):
        flash('Run no asignado a ti.', 'warning')
        return redirect(url_for('wms_replenishment_detail', run_id=run_id))
    try:
        qty = int(request.form.get('qty_confirmed') or 0)
    except ValueError:
        qty = 0
    ok, err = _apply_replen_task(task, qty, current_user.id)
    if ok:
        flash(f'Tarea {task.sku} confirmada por {qty} uds.', 'success')
    else:
        flash(err or 'Error al confirmar tarea.', 'danger')
    return redirect(url_for('wms_replenishment_detail', run_id=run_id))


@app.route('/wms/replenishment/<int:run_id>/task/<int:task_id>/cancel', methods=['POST'])
@login_required
@require_permission('wms:replen_manage')
def wms_replenishment_cancel_task(run_id, task_id):
    task = db.session.get(WmsReplenishmentTask, task_id)
    if not task or task.run_id != run_id:
        flash('Tarea no encontrada.', 'danger')
        return redirect(url_for('wms_replenishment_detail', run_id=run_id))
    if task.status == 'DONE':
        flash('No se puede cancelar una tarea ya completada.', 'warning')
        return redirect(url_for('wms_replenishment_detail', run_id=run_id))
    task.status = 'CANCELLED'
    task.note = (task.note or '') + ' [cancelada]'
    db.session.commit()
    flash('Tarea cancelada.', 'info')
    return redirect(url_for('wms_replenishment_detail', run_id=run_id))


@app.route('/wms/replenishment/<int:run_id>/close', methods=['POST'])
@login_required
@require_permission('wms:replen_manage')
def wms_replenishment_close(run_id):
    run = db.session.get(WmsReplenishmentRun, run_id)
    if not run:
        flash('Run no encontrado.', 'danger')
        return redirect(url_for('wms_replenishment_list'))
    run.status = 'CLOSED'
    run.closed_at = datetime.utcnow()
    db.session.commit()
    log_audit('wms_replen_close', status='success',
              message=f"Replen run {run.code} closed",
              entity_type='replen_run', entity_id=run.id)
    flash('Run cerrado.', 'success')
    return redirect(url_for('wms_replenishment_detail', run_id=run_id))


# ---------- Thresholds page ----------
@app.route('/wms/locations/thresholds', methods=['GET', 'POST'])
@login_required
@require_permission('wms:replen_manage')
def wms_location_thresholds():
    if request.method == 'POST':
        updated = 0
        for key, val in request.form.items():
            if not key.startswith('min_'):
                continue
            try:
                loc_id = int(key[4:])
            except ValueError:
                continue
            loc = db.session.get(WmsLocation, loc_id)
            if not loc:
                continue
            min_raw = (request.form.get(f'min_{loc_id}') or '').strip()
            tgt_raw = (request.form.get(f'tgt_{loc_id}') or '').strip()
            try:
                min_v = int(min_raw) if min_raw != '' else None
                tgt_v = int(tgt_raw) if tgt_raw != '' else None
            except ValueError:
                continue
            if min_v is not None and tgt_v is not None and tgt_v <= min_v:
                continue
            if (loc.min_units or None) != min_v or (loc.target_units or None) != tgt_v:
                loc.min_units = min_v
                loc.target_units = tgt_v
                updated += 1
        if updated:
            db.session.commit()
            log_audit('wms_replen_thresholds', status='success',
                      message=f"Updated thresholds on {updated} locations")
        flash(f'{updated} ubicaciones actualizadas.', 'success' if updated else 'info')
        return redirect(url_for('wms_location_thresholds'))

    q = (WmsLocation.query
         .filter(WmsLocation.is_active == True,
                 WmsLocation.location_type == 'PICK')
         .order_by(WmsLocation.location_code))
    locs = q.all()
    return render_template('wms_location_thresholds.html', locations=locs)


# ---------- Mobile routes ----------
@app.route('/wms/mobile/replenishment')
@login_required
@require_permission('wms:replen_execute')
def wms_mobile_replenishment_list():
    runs = (WmsReplenishmentRun.query
            .filter(WmsReplenishmentRun.assigned_to_user_id == current_user.id,
                    WmsReplenishmentRun.status.in_(['ASSIGNED', 'IN_PROGRESS']))
            .order_by(WmsReplenishmentRun.id.desc()).all())
    return render_template('wms_mobile_replenishment.html', runs=runs)


@app.route('/wms/mobile/replenishment/<int:run_id>')
@login_required
@require_permission('wms:replen_execute')
def wms_mobile_replenishment_run(run_id):
    run = db.session.get(WmsReplenishmentRun, run_id)
    if not run:
        flash('Run no encontrado.', 'danger')
        return redirect(url_for('wms_mobile_replenishment_list'))
    if run.assigned_to_user_id != current_user.id and not current_user.has_permission('wms:replen_manage'):
        flash('Run no asignado a ti.', 'warning')
        return redirect(url_for('wms_mobile_replenishment_list'))
    tasks_open = (run.tasks.filter(WmsReplenishmentTask.status.in_(['OPEN', 'IN_PROGRESS']))
                  .order_by(WmsReplenishmentTask.is_urgent.desc(),
                            WmsReplenishmentTask.sku).all())
    tasks_done = (run.tasks.filter(WmsReplenishmentTask.status == 'DONE')
                  .order_by(WmsReplenishmentTask.completed_at.desc()).all())
    current = tasks_open[0] if tasks_open else None
    return render_template('wms_mobile_replen_run.html',
                           run=run, current=current,
                           open_count=len(tasks_open), done_count=len(tasks_done))


@app.route('/wms/mobile/replenishment/<int:run_id>/task/<int:task_id>/confirm', methods=['POST'])
@login_required
@require_permission('wms:replen_execute')
def wms_mobile_replenishment_confirm(run_id, task_id):
    task = db.session.get(WmsReplenishmentTask, task_id)
    if not task or task.run_id != run_id:
        flash('Tarea no encontrada.', 'danger')
        return redirect(url_for('wms_mobile_replenishment_list'))
    run = db.session.get(WmsReplenishmentRun, run_id)
    if run and run.assigned_to_user_id != current_user.id and not current_user.has_permission('wms:replen_manage'):
        flash('Run no asignado a ti.', 'warning')
        return redirect(url_for('wms_mobile_replenishment_list'))

    src_scan = (request.form.get('src_scan') or '').strip()
    dst_scan = (request.form.get('dst_scan') or '').strip()
    if src_scan and src_scan.upper() not in (
        (task.source_location_code or '').upper(),
        (task.source_location or '').upper()):
        flash(f'Origen escaneado no coincide ({src_scan}).', 'danger')
        return redirect(url_for('wms_mobile_replenishment_run', run_id=run_id))
    if dst_scan and dst_scan.upper() not in (
        (task.dest_location_code or '').upper(),
        (task.dest_location or '').upper()):
        flash(f'Destino escaneado no coincide ({dst_scan}).', 'danger')
        return redirect(url_for('wms_mobile_replenishment_run', run_id=run_id))

    try:
        qty = int(request.form.get('qty_confirmed') or 0)
    except ValueError:
        qty = 0
    ok, err = _apply_replen_task(task, qty, current_user.id)
    if ok:
        flash(f'OK: {task.sku} {qty} uds.', 'success')
    else:
        flash(err or 'Error al confirmar.', 'danger')
    return redirect(url_for('wms_mobile_replenishment_run', run_id=run_id))


# ====================================================================
# Receiving (Recepción simple) — engine + routes
# ====================================================================
def _next_recv_code():
    last = WmsReceivingRun.query.order_by(WmsReceivingRun.id.desc()).first()
    n = (last.id + 1) if last else 1
    return f"RCV-{datetime.utcnow().strftime('%Y%m%d')}-{n:04d}"


def _resolve_or_create_location(warehouse_id, location, box_number, location_code):
    """Find existing WmsLocation by code; if missing, create a non-PICK BULK-style
    location for receiving. Returns (loc, created_bool)."""
    wh = WmsWarehouse.query.get(warehouse_id)
    if not wh:
        wh = WmsWarehouse.query.first()
        if not wh:
            return None, False
        warehouse_id = wh.id

    code = (location_code or '').strip()
    if not code:
        loc_part = (location or '').strip()
        box_part = (box_number or '').strip()
        if loc_part and box_part:
            code = f"{loc_part}-{box_part}"
        else:
            code = loc_part or box_part
    code = code.strip().upper()
    if not code:
        return None, False

    existing = WmsLocation.query.filter_by(warehouse_id=warehouse_id, location_code=code).first()
    if existing:
        return existing, False

    new_loc = WmsLocation(
        warehouse_id=warehouse_id,
        location_code=code,
        location_type='BULK',
        is_active=True,
        location=(location or '').strip() or None,
        box_number=(box_number or '').strip() or None,
    )
    db.session.add(new_loc)
    db.session.flush()
    return new_loc, True


def _resolve_or_create_product(sku, name=None, category=None):
    """Find Product by normalized SKU; if missing, create stub. Returns Product."""
    sku_norm = normalize_sku(sku)
    if not sku_norm:
        return None
    p = Product.query.filter_by(sku=sku_norm).first()
    if p:
        return p
    p = Product(
        sku=sku_norm,
        name=(str(name).strip() if name else sku_norm) or sku_norm,
        category=(str(category).strip() if category else None),
        eligible_for_distribution=False,
        is_on_hold=False,
    )
    db.session.add(p)
    db.session.flush()
    print(f"[RCV] product stub created sku={sku_norm}")
    return p


def confirm_receiving_run(run_id, user_id):
    """Atomic confirm: increases WmsInventory.on_hand_units by qty_received per
    line, creates audit WmsMoveRun/WmsMoveLine + WmsInventoryEvent. Single
    transaction; rollback on any failure. Returns (ok, err)."""
    try:
        run = WmsReceivingRun.query.get(run_id)
        if not run:
            return False, 'Recepción no encontrada.'
        if run.status not in ('DRAFT', 'IN_PROGRESS'):
            return False, f'Estado inválido: {run.status}.'

        lines = list(run.lines)
        open_lines = [ln for ln in lines if ln.status == 'OPEN']
        if not open_lines:
            return False, 'No hay líneas abiertas para confirmar.'

        move_run = WmsMoveRun(
            status='POSTED',
            created_by_user_id=user_id,
            note=f'Recepción {run.code} ({run.source_type})',
        )
        db.session.add(move_run)
        db.session.flush()

        total_units = 0
        for ln in open_lines:
            qty = int(ln.qty_received or 0)
            if qty <= 0:
                continue
            if ln.stock_bucket not in WMS_STOCK_BUCKETS:
                raise ValueError(f'Bucket inválido en línea {ln.id}: {ln.stock_bucket}')

            loc, _ = _resolve_or_create_location(
                warehouse_id=(ln.loc.warehouse_id if ln.loc else None) or
                             (WmsWarehouse.query.first().id if WmsWarehouse.query.first() else None),
                location=ln.location, box_number=ln.box_number, location_code=ln.location_code
            )
            if not loc:
                raise ValueError(f'No se pudo resolver ubicación en línea {ln.id}')

            prod = ln.product or _resolve_or_create_product(ln.sku, ln.product_name, ln.category)
            if not prod:
                raise ValueError(f'SKU inválido en línea {ln.id}: {ln.sku}')

            inv = WmsInventory.query.filter_by(
                location_id=loc.id, product_id=prod.id, stock_bucket=ln.stock_bucket
            ).first()
            old_qty = int(inv.on_hand_units) if inv else 0
            if not inv:
                inv = WmsInventory(
                    warehouse_id=loc.warehouse_id,
                    location_id=loc.id, product_id=prod.id, stock_bucket=ln.stock_bucket,
                    on_hand_units=qty, allocated_units=0,
                )
                db.session.add(inv)
            else:
                inv.on_hand_units = old_qty + qty
            db.session.flush()

            db.session.add(WmsMoveLine(
                move_run_id=move_run.id, product_id=prod.id,
                from_location_id=loc.id, to_location_id=loc.id,
                units=qty, reason=f'RECEIVING/{ln.stock_bucket}/{run.code}',
            ))
            db.session.add(WmsInventoryEvent(
                event_type='RECEIVING_IN',
                ref_type='wms_receiving_line', ref_id=str(ln.id),
                warehouse_id=loc.warehouse_id, location_id=loc.id,
                product_id=prod.id, delta_units=qty,
                note=f'bucket={ln.stock_bucket} run={run.code}',
            ))

            # CD operational stock layer (used by FastDSO):
            # MAIN receipts contribute to CD stock available for distribution.
            # WEB receipts stay isolated in WmsInventory only — never mixed into
            # MAIN distribution stock per bucket separation rule.
            if ln.stock_bucket == 'MAIN':
                db.session.add(InventoryEvent(
                    event_type='RECEIVING_IN',
                    event_date=date.today(),
                    product_id=prod.id,
                    store_id=None,
                    qty_delta=qty,
                    ref_type='wms_receiving_line',
                    ref_id=str(ln.id),
                    note=f'bucket=MAIN run={run.code} loc={loc.location_code}',
                    created_by_user_id=user_id,
                ))
                print(f"[RCV] cd stock updated sku={prod.sku} bucket=MAIN qty_received={qty}")
            else:
                print(f"[RCV] cd stock skipped sku={prod.sku} bucket={ln.stock_bucket} (WEB isolated)")

            ln.status = 'RECEIVED'
            ln.received_at = datetime.utcnow()
            ln.received_by_user_id = user_id
            ln.location_id = loc.id
            ln.product_id = prod.id
            ln.location_code = loc.location_code
            total_units += qty
            print(f"[RCV] inventory updated sku={prod.sku} old={old_qty} new={inv.on_hand_units} bucket={ln.stock_bucket} loc={loc.location_code} qty_received={qty}")

        move_run.total_lines = len(open_lines)
        move_run.total_units = total_units
        run.status = 'COMPLETED'
        run.completed_at = datetime.utcnow()
        run.completed_by_user_id = user_id
        db.session.commit()
        try:
            log_audit('wms_receiving_confirm', message=f'run_id={run.id} code={run.code} units={total_units}', entity_type='WmsReceivingRun', entity_id=run.id)
        except Exception as ae:
            print(f"[RCV] audit log failed (non-fatal): {ae}")
        print(f"[RCV] receiving completed run_id={run.id} code={run.code} units={total_units}")
        return True, None
    except Exception as e:
        db.session.rollback()
        print(f"[RCV] confirm failed: {e}")
        return False, f'Error al confirmar recepción: {e}'


def _parse_recv_upload(file_storage):
    """Parse CSV/XLSX upload; returns (rows, errors). Each row dict includes
    sku, qty_received, warehouse, location, box_number, stock_bucket, product_name, note."""
    import io
    rows, errors = [], []
    fname = (file_storage.filename or '').lower()
    try:
        if fname.endswith('.csv'):
            df = pd.read_csv(file_storage)
        else:
            df = pd.read_excel(file_storage)
    except Exception as e:
        return [], [f'No se pudo leer el archivo: {e}']
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = ['sku', 'qty_received', 'location', 'stock_bucket']
    missing = [c for c in required if c not in df.columns]
    if missing:
        return [], [f'Faltan columnas: {", ".join(missing)}']
    for idx, r in df.iterrows():
        try:
            sku = normalize_sku(r.get('sku'))
            qty = int(float(r.get('qty_received') or 0))
            bucket = str(r.get('stock_bucket') or '').strip().upper() or 'MAIN'
            loc = str(r.get('location') or '').strip()
            if not sku or qty <= 0 or bucket not in WMS_STOCK_BUCKETS or not loc:
                errors.append(f'Fila {idx+2}: datos inválidos (sku={sku} qty={qty} bucket={bucket} loc={loc})')
                continue
            rows.append({
                'sku': sku,
                'qty_received': qty,
                'warehouse': str(r.get('warehouse') or 'MAIN').strip() or 'MAIN',
                'location': loc,
                'box_number': str(r.get('box_number') or '').strip(),
                'stock_bucket': bucket,
                'product_name': str(r.get('product_name') or '').strip() or None,
                'note': str(r.get('note') or '').strip() or None,
            })
        except Exception as e:
            errors.append(f'Fila {idx+2}: {e}')
    return rows, errors


@app.route('/wms/receiving')
@login_required
@require_permission('wms:receive_manage')
def wms_receiving():
    status_f = (request.args.get('status') or '').strip().upper()
    src_f = (request.args.get('source') or '').strip().upper()
    q = WmsReceivingRun.query
    if status_f in WMS_RECV_RUN_STATUSES:
        q = q.filter(WmsReceivingRun.status == status_f)
    if src_f in WMS_RECV_SOURCE_TYPES:
        q = q.filter(WmsReceivingRun.source_type == src_f)
    runs = q.order_by(WmsReceivingRun.created_at.desc()).limit(200).all()
    return render_template('wms_receiving.html', runs=runs,
                           statuses=WMS_RECV_RUN_STATUSES,
                           source_types=WMS_RECV_SOURCE_TYPES,
                           status_f=status_f, src_f=src_f)


@app.route('/wms/receiving/new', methods=['GET', 'POST'])
@login_required
@require_permission('wms:receive_manage')
def wms_receiving_new():
    wh_default = WmsWarehouse.query.first()
    if request.method == 'POST':
        action = request.form.get('action', 'create')
        source_type = (request.form.get('source_type') or 'PURCHASE').upper()
        if source_type not in WMS_RECV_SOURCE_TYPES:
            source_type = 'OTHER'
        ext_ref = (request.form.get('external_reference') or '').strip() or None
        note = (request.form.get('note') or '').strip() or None

        upload = request.files.get('upload_file')
        upload_rows, upload_errs = [], []
        if upload and upload.filename:
            upload_rows, upload_errs = _parse_recv_upload(upload)

        manual_rows = []
        idx = 0
        while True:
            if f'sku_{idx}' not in request.form:
                break
            sku = normalize_sku(request.form.get(f'sku_{idx}', ''))
            try:
                qty = int(float(request.form.get(f'qty_{idx}', '0') or 0))
            except Exception:
                qty = 0
            bucket = (request.form.get(f'bucket_{idx}', 'MAIN') or 'MAIN').upper()
            loc = (request.form.get(f'location_{idx}', '') or '').strip()
            box = (request.form.get(f'box_{idx}', '') or '').strip()
            wh_code = (request.form.get(f'wh_{idx}', 'MAIN') or 'MAIN').strip()
            pname = (request.form.get(f'pname_{idx}', '') or '').strip() or None
            if sku and qty > 0 and bucket in WMS_STOCK_BUCKETS and loc:
                manual_rows.append({
                    'sku': sku, 'qty_received': qty, 'stock_bucket': bucket,
                    'location': loc, 'box_number': box, 'warehouse': wh_code,
                    'product_name': pname, 'note': None,
                })
            idx += 1

        all_rows = manual_rows + upload_rows
        if action == 'preview':
            return render_template('wms_receiving_new.html', wh=wh_default,
                                   source_types=WMS_RECV_SOURCE_TYPES,
                                   buckets=WMS_STOCK_BUCKETS,
                                   preview_rows=all_rows, preview_errors=upload_errs,
                                   form_data={'source_type': source_type,
                                              'external_reference': ext_ref or '',
                                              'note': note or ''})

        if not all_rows:
            flash('Agrega al menos una línea válida.', 'warning')
            return render_template('wms_receiving_new.html', wh=wh_default,
                                   source_types=WMS_RECV_SOURCE_TYPES,
                                   buckets=WMS_STOCK_BUCKETS,
                                   preview_rows=[], preview_errors=upload_errs,
                                   form_data={'source_type': source_type,
                                              'external_reference': ext_ref or '',
                                              'note': note or ''})

        run = WmsReceivingRun(
            code=_next_recv_code(), created_by_user_id=current_user.id,
            status='DRAFT', source_type=source_type,
            external_reference=ext_ref, note=note,
        )
        db.session.add(run)
        db.session.flush()
        wh_id = wh_default.id if wh_default else None
        for r in all_rows:
            ln = WmsReceivingLine(
                run_id=run.id, sku=r['sku'], product_name=r.get('product_name'),
                qty_received=int(r['qty_received']), warehouse_code=r.get('warehouse', 'MAIN'),
                location=r['location'], box_number=r.get('box_number'),
                location_code=(r.get('location') + ('-' + r.get('box_number') if r.get('box_number') else '')).upper(),
                stock_bucket=r['stock_bucket'], status='OPEN', note=r.get('note'),
            )
            db.session.add(ln)
        db.session.commit()
        log_audit('wms_receiving_create', message=f'run_id={run.id} code={run.code} lines={len(all_rows)}', entity_type='WmsReceivingRun', entity_id=run.id)
        print(f"[RCV] run created id={run.id} code={run.code} lines={len(all_rows)}")
        for r in all_rows:
            print(f"[RCV] line sku={r['sku']} qty={r['qty_received']} location={r['location']} box={r.get('box_number')} bucket={r['stock_bucket']}")
        flash(f'Recepción {run.code} creada con {len(all_rows)} línea(s).', 'success')
        return redirect(url_for('wms_receiving_detail', run_id=run.id))

    return render_template('wms_receiving_new.html', wh=wh_default,
                           source_types=WMS_RECV_SOURCE_TYPES,
                           buckets=WMS_STOCK_BUCKETS,
                           preview_rows=[], preview_errors=[],
                           form_data={'source_type': 'PURCHASE',
                                      'external_reference': '', 'note': ''})


@app.route('/wms/receiving/<int:run_id>')
@login_required
@require_permission('wms:receive_manage')
def wms_receiving_detail(run_id):
    run = WmsReceivingRun.query.get_or_404(run_id)
    lines = list(run.lines.order_by(WmsReceivingLine.id.asc()))
    main_units = sum(int(ln.qty_received or 0) for ln in lines if ln.stock_bucket == 'MAIN')
    web_units = sum(int(ln.qty_received or 0) for ln in lines if ln.stock_bucket == 'WEB')
    return render_template('wms_receiving_detail.html', run=run, lines=lines,
                           main_units=main_units, web_units=web_units,
                           total_units=main_units + web_units)


@app.route('/wms/receiving/<int:run_id>/confirm', methods=['POST'])
@login_required
@require_permission('wms:receive_manage')
def wms_receiving_confirm(run_id):
    ok, err = confirm_receiving_run(run_id, current_user.id)
    if ok:
        flash('Recepción confirmada y stock CD actualizado correctamente.', 'success')
    else:
        flash(err or 'Error al confirmar.', 'danger')
    return redirect(url_for('wms_receiving_detail', run_id=run_id))


@app.route('/wms/receiving/<int:run_id>/cancel', methods=['POST'])
@login_required
@require_permission('wms:receive_manage')
def wms_receiving_cancel(run_id):
    run = WmsReceivingRun.query.get_or_404(run_id)
    if run.status not in ('DRAFT', 'IN_PROGRESS'):
        flash('No se puede cancelar en este estado.', 'warning')
        return redirect(url_for('wms_receiving_detail', run_id=run_id))
    run.status = 'CANCELLED'
    for ln in run.lines:
        if ln.status == 'OPEN':
            ln.status = 'CANCELLED'
    db.session.commit()
    log_audit('wms_receiving_cancel', message=f'run_id={run.id}', entity_type='WmsReceivingRun', entity_id=run.id)
    flash('Recepción cancelada.', 'info')
    return redirect(url_for('wms_receiving_detail', run_id=run_id))


@app.route('/wms/receiving/<int:run_id>/export')
@login_required
@require_permission('wms:receive_manage')
def wms_receiving_export(run_id):
    import io
    run = WmsReceivingRun.query.get_or_404(run_id)
    lines = list(run.lines.order_by(WmsReceivingLine.id.asc()))
    rows = [{
        'SKU': ln.sku, 'Producto': ln.product_name or '',
        'Qty recibida': ln.qty_received,
        'Ubicación': ln.location or '', 'Caja': ln.box_number or '',
        'Código ubicación': ln.location_code or '',
        'Bucket': ln.stock_bucket, 'Estado': ln.status,
    } for ln in lines]
    df = pd.DataFrame(rows)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as w:
        df.to_excel(w, index=False, sheet_name='Recepción')
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name=f'recepcion_{run.code}.xlsx',
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


# ====================================================================
# Packing / Dispatch — engine + routes
# ====================================================================
WMS_WAVE_TERMINAL = ('PICKED', 'CLOSED', 'DONE')


def _next_pack_code():
    last = WmsPackingRun.query.order_by(WmsPackingRun.id.desc()).first()
    n = (last.id + 1) if last else 1
    return f"PACK-{datetime.utcnow().strftime('%Y%m%d')}-{n:04d}"


def _next_package_code(run_id):
    n = WmsPackage.query.filter_by(packing_run_id=run_id).count() + 1
    return f"BULTO-{run_id:05d}-{n:03d}", n


def _packing_type_for_wave(wave):
    src = (wave.wave_source or '').upper()
    if src == 'MANUAL_WEB':
        return 'WEB_ORDER'
    if src == 'MANUAL_OTHER':
        return 'MANUAL'
    return 'STORE_TRANSFER'


def create_packing_run_from_wave(wave_id, user_id, note=None):
    """Create packing run + lines from a completed wave's actual picked qtys.
    Returns (run, err)."""
    wave = WmsPickWave.query.get(wave_id)
    if not wave:
        return None, 'Wave no encontrada.'
    if wave.status not in WMS_WAVE_TERMINAL:
        return None, f'La wave debe estar en {WMS_WAVE_TERMINAL} (actual: {wave.status}).'

    existing = WmsPackingRun.query.filter_by(wave_id=wave.id).filter(
        WmsPackingRun.status != 'CLOSED').first()
    if existing:
        return None, f'Ya existe un packing run abierto para esta wave: {existing.code}.'

    tasks = list(wave.tasks)
    agg = {}
    for t in tasks:
        qty_p = int(t.qty_picked or 0)
        if qty_p <= 0:
            continue
        key = (t.product_id, t.sku)
        if key in agg:
            agg[key]['qty_picked'] += qty_p
        else:
            agg[key] = {
                'product_id': t.product_id, 'sku': t.sku,
                'product_name': t.product_name, 'qty_picked': qty_p,
            }
    if not agg:
        return None, 'La wave no tiene unidades pickeadas.'

    try:
        recheck = WmsPackingRun.query.filter_by(wave_id=wave.id).filter(
            WmsPackingRun.status != 'CLOSED').with_for_update(read=False).first() \
            if db.engine.dialect.name != 'sqlite' else \
            WmsPackingRun.query.filter_by(wave_id=wave.id).filter(
                WmsPackingRun.status != 'CLOSED').first()
        if recheck:
            return None, f'Ya existe un packing run abierto para esta wave: {recheck.code}.'
        run = WmsPackingRun(
            code=_next_pack_code(), wave_id=wave.id, plan_id=wave.plan_id,
            created_by_user_id=user_id,
            packing_type=_packing_type_for_wave(wave),
            external_reference=wave.external_reference,
            status='DRAFT', note=note,
        )
        db.session.add(run)
        db.session.flush()
        for k, v in agg.items():
            db.session.add(WmsPackingLine(
                packing_run_id=run.id, product_id=v['product_id'], sku=v['sku'],
                product_name=v['product_name'], stock_bucket=wave.source_stock_bucket or 'MAIN',
                qty_picked=v['qty_picked'], qty_packed=0, qty_pending=v['qty_picked'],
                status='OPEN',
            ))
        db.session.commit()
        try:
            log_audit('wms_packing_create', message=f'run_id={run.id} code={run.code} wave={wave.id}', entity_type='WmsPackingRun', entity_id=run.id)
        except Exception:
            pass
        app.logger.info(f"[PACK] run created id={run.id} code={run.code} wave={wave.id} type={run.packing_type} lines={len(agg)}")
        return run, None
    except Exception as e:
        db.session.rollback()
        print(f"[PACK] create failed: {e}")
        return None, f'Error: {e}'


def create_manual_packing_run(packing_type, user_id, external_reference=None, note=None):
    """Create empty manual packing run; lines added by user later (V1: lines
    must come from wave; pure manual would need a separate UI for line entry,
    out of V1 scope). Returns (run, err)."""
    if packing_type not in WMS_PACK_TYPES:
        return None, 'Tipo de packing inválido.'
    try:
        run = WmsPackingRun(
            code=_next_pack_code(), created_by_user_id=user_id,
            packing_type=packing_type, external_reference=external_reference,
            status='DRAFT', note=note,
        )
        db.session.add(run)
        db.session.commit()
        try:
            log_audit('wms_packing_create_manual', message=f'run_id={run.id} type={packing_type}', entity_type='WmsPackingRun', entity_id=run.id)
        except Exception:
            pass
        app.logger.info(f"[PACK] run created id={run.id} code={run.code} type={packing_type} (manual sin líneas)")
        return run, None
    except Exception as e:
        db.session.rollback()
        return None, f'Error: {e}'


def _recalc_run_status(run):
    """Recalculate IN_PROGRESS / PACKED based on lines. Does NOT downgrade
    READY_TO_DISPATCH/DISPATCHED/CLOSED."""
    if run.status in ('READY_TO_DISPATCH', 'DISPATCHED', 'CLOSED'):
        return
    lines = list(run.lines)
    if not lines:
        return
    total_pending = sum(int(l.qty_pending or 0) for l in lines)
    total_packed = sum(int(l.qty_packed or 0) for l in lines)
    if total_pending == 0 and total_packed > 0:
        run.status = 'PACKED'
    elif total_packed > 0:
        run.status = 'IN_PROGRESS'


def create_package_for_run(run_id, user_id, weight=None, volume=None, note=None):
    run = WmsPackingRun.query.get(run_id)
    if not run:
        return None, 'Run no encontrado.'
    if run.status in ('DISPATCHED', 'CLOSED'):
        return None, f'No se puede agregar bultos en estado {run.status}.'
    try:
        code, num = _next_package_code(run_id)
        pkg = WmsPackage(
            packing_run_id=run.id, package_code=code, package_number=num,
            status='OPEN', weight=weight, volume=volume, note=note,
        )
        db.session.add(pkg)
        db.session.commit()
        try:
            log_audit('wms_packing_package_create', message=f'pkg_id={pkg.id} code={code} run={run.id}', entity_type='WmsPackage', entity_id=pkg.id)
        except Exception:
            pass
        print(f"[PACK] package created id={pkg.id} run={run.id} code={code}")
        return pkg, None
    except Exception as e:
        db.session.rollback()
        return None, f'Error: {e}'


def add_lines_to_package(package_id, items, user_id):
    """items: list of {packing_line_id, qty}. Atomic. Validates qty <=
    qty_pending. Updates packing line + run status."""
    pkg = WmsPackage.query.get(package_id)
    if not pkg:
        return False, 'Bulto no encontrado.'
    if pkg.status != 'OPEN':
        return False, f'El bulto está {pkg.status}; no acepta líneas.'
    run = WmsPackingRun.query.get(pkg.packing_run_id)
    if run.status in ('DISPATCHED', 'CLOSED'):
        return False, f'Run en estado {run.status}.'

    try:
        for it in items:
            pl_id = int(it.get('packing_line_id') or 0)
            qty = int(it.get('qty') or 0)
            if pl_id <= 0 or qty <= 0:
                continue
            pl = WmsPackingLine.query.get(pl_id)
            if not pl or pl.packing_run_id != run.id:
                raise ValueError(f'Línea {pl_id} no pertenece al run.')
            if qty > int(pl.qty_pending or 0):
                raise ValueError(f'SKU {pl.sku}: qty {qty} excede pendiente {pl.qty_pending}.')

            db.session.add(WmsPackageLine(
                package_id=pkg.id, packing_line_id=pl.id,
                product_id=pl.product_id, sku=pl.sku, qty_packed=qty,
            ))
            pl.qty_packed = int(pl.qty_packed or 0) + qty
            pl.qty_pending = int(pl.qty_pending or 0) - qty
            if pl.qty_pending <= 0:
                pl.status = 'PACKED'
            elif pl.qty_packed > 0:
                pl.status = 'PARTIAL'
            print(f"[PACK] line packed sku={pl.sku} qty={qty} package={pkg.package_code}")

        _recalc_run_status(run)
        db.session.commit()
        try:
            total_qty = sum(int(it.get('qty') or 0) for it in items)
            log_audit('wms_packing_package_add', message=f'pkg_id={pkg.id} items={len(items)} qty={total_qty}', entity_type='WmsPackage', entity_id=pkg.id)
        except Exception:
            pass
        return True, None
    except Exception as e:
        db.session.rollback()
        print(f"[PACK] add_lines failed: {e}")
        return False, str(e)


def close_package(package_id, user_id):
    pkg = WmsPackage.query.get(package_id)
    if not pkg:
        return False, 'Bulto no encontrado.'
    if pkg.status != 'OPEN':
        return False, f'Bulto ya está {pkg.status}.'
    if pkg.package_lines.count() == 0:
        return False, 'Bulto vacío.'
    pkg.status = 'CLOSED'
    pkg.closed_at = datetime.utcnow()
    db.session.commit()
    try:
        log_audit('wms_packing_package_close', message=f'pkg_id={pkg.id} code={pkg.package_code}', entity_type='WmsPackage', entity_id=pkg.id)
    except Exception:
        pass
    print(f"[PACK] package closed id={pkg.id} code={pkg.package_code}")
    return True, None


def transition_run_status(run_id, new_status, user_id):
    """Allowed transitions:
       PACKED -> READY_TO_DISPATCH (only if all qty_pending==0)
       READY_TO_DISPATCH -> DISPATCHED
       DISPATCHED -> CLOSED"""
    run = WmsPackingRun.query.get(run_id)
    if not run:
        return False, 'Run no encontrado.'
    cur = run.status
    valid = {
        'READY_TO_DISPATCH': (('PACKED',), 'qty_pending'),
        'DISPATCHED': (('READY_TO_DISPATCH',), None),
        'CLOSED': (('DISPATCHED',), None),
    }
    if new_status not in valid:
        return False, 'Transición inválida.'
    allowed_from, check = valid[new_status]
    if cur not in allowed_from:
        return False, f'No se puede pasar de {cur} a {new_status}.'
    if check == 'qty_pending':
        pending = sum(int(l.qty_pending or 0) for l in run.lines)
        if pending > 0:
            return False, f'Aún quedan {pending} unidades pendientes.'
        open_pkgs = run.packages.filter_by(status='OPEN').count()
        if open_pkgs > 0:
            return False, f'Hay {open_pkgs} bulto(s) abierto(s); ciérralos primero.'
    run.status = new_status
    if new_status == 'READY_TO_DISPATCH':
        run.ready_at = datetime.utcnow()
    elif new_status == 'DISPATCHED':
        run.dispatched_at = datetime.utcnow()
        for pkg in run.packages.filter_by(status='CLOSED').all():
            pkg.status = 'DISPATCHED'
    elif new_status == 'CLOSED':
        run.closed_at = datetime.utcnow()
    db.session.commit()
    try:
        log_audit(f'wms_packing_{new_status.lower()}', message=f'run_id={run.id} code={run.code}', entity_type='WmsPackingRun', entity_id=run.id)
    except Exception:
        pass
    print(f"[PACK] run marked {new_status} id={run.id}")
    return True, None


@app.route('/wms/packing')
@login_required
@require_permission('wms:pack_manage')
def wms_packing():
    status_f = (request.args.get('status') or '').strip().upper()
    type_f = (request.args.get('type') or '').strip().upper()
    q = WmsPackingRun.query
    if status_f in WMS_PACK_RUN_STATUSES:
        q = q.filter(WmsPackingRun.status == status_f)
    if type_f in WMS_PACK_TYPES:
        q = q.filter(WmsPackingRun.packing_type == type_f)
    runs = q.order_by(WmsPackingRun.created_at.desc()).limit(200).all()
    return render_template('wms_packing.html', runs=runs,
                           statuses=WMS_PACK_RUN_STATUSES,
                           types=WMS_PACK_TYPES,
                           status_f=status_f, type_f=type_f)


@app.route('/wms/packing/new', methods=['GET', 'POST'])
@login_required
@require_permission('wms:pack_manage')
def wms_packing_new():
    if request.method == 'POST':
        wave_id = request.form.get('wave_id', type=int)
        note = (request.form.get('note') or '').strip() or None
        if wave_id:
            run, err = create_packing_run_from_wave(wave_id, current_user.id, note=note)
            if not run:
                flash(err or 'Error.', 'danger')
                return redirect(url_for('wms_packing_new'))
            flash(f'Packing {run.code} creado desde wave.', 'success')
            return redirect(url_for('wms_packing_detail', run_id=run.id))
        flash('Selecciona una wave.', 'warning')
        return redirect(url_for('wms_packing_new'))

    waves_done = WmsPickWave.query.filter(WmsPickWave.status.in_(WMS_WAVE_TERMINAL))\
        .order_by(WmsPickWave.pick_finished_at.desc().nullslast(),
                  WmsPickWave.id.desc()).limit(80).all()
    used_wave_ids = {r.wave_id for r in WmsPackingRun.query.filter(
        WmsPackingRun.wave_id.isnot(None),
        WmsPackingRun.status != 'CLOSED').all()}
    waves_avail = [w for w in waves_done if w.id not in used_wave_ids]
    return render_template('wms_packing_new.html', waves=waves_avail)


@app.route('/wms/packing/<int:run_id>')
@login_required
@require_permission('wms:pack_manage')
def wms_packing_detail(run_id):
    run = WmsPackingRun.query.get_or_404(run_id)
    lines = list(run.lines.order_by(WmsPackingLine.id.asc()))
    packages = list(run.packages.order_by(WmsPackage.package_number.asc()))
    pkg_summary = []
    for pkg in packages:
        plines = list(pkg.package_lines)
        pkg_summary.append({
            'pkg': pkg, 'lines_count': len(plines),
            'units_total': sum(int(pl.qty_packed or 0) for pl in plines),
            'lines': plines,
        })
    total_picked = sum(int(l.qty_picked or 0) for l in lines)
    total_packed = sum(int(l.qty_packed or 0) for l in lines)
    total_pending = sum(int(l.qty_pending or 0) for l in lines)
    return render_template('wms_packing_detail.html', run=run, lines=lines,
                           pkg_summary=pkg_summary,
                           total_skus=len(lines),
                           total_picked=total_picked, total_packed=total_packed,
                           total_pending=total_pending,
                           total_packages=len(packages))


@app.route('/wms/packing/<int:run_id>/package/new', methods=['POST'])
@login_required
@require_permission('wms:pack_manage')
def wms_packing_package_new(run_id):
    weight = request.form.get('weight', type=float)
    volume = request.form.get('volume', type=float)
    note = (request.form.get('note') or '').strip() or None
    pkg, err = create_package_for_run(run_id, current_user.id, weight=weight, volume=volume, note=note)
    flash(f'Bulto {pkg.package_code} creado.' if pkg else (err or 'Error.'),
          'success' if pkg else 'danger')
    return redirect(url_for('wms_packing_detail', run_id=run_id))


@app.route('/wms/packing/<int:run_id>/package/<int:pkg_id>/add', methods=['POST'])
@login_required
@require_permission('wms:pack_manage')
def wms_packing_package_add(run_id, pkg_id):
    pkg = WmsPackage.query.get_or_404(pkg_id)
    if pkg.packing_run_id != run_id:
        flash('Bulto no pertenece a este run.', 'danger')
        return redirect(url_for('wms_packing_detail', run_id=run_id))
    items = []
    for key, val in request.form.items():
        if key.startswith('qty_line_'):
            try:
                pl_id = int(key.replace('qty_line_', ''))
                qty = int(float(val or 0))
                if qty > 0:
                    items.append({'packing_line_id': pl_id, 'qty': qty})
            except Exception:
                continue
    if not items:
        flash('No se ingresaron cantidades.', 'warning')
        return redirect(url_for('wms_packing_detail', run_id=run_id))
    ok, err = add_lines_to_package(pkg_id, items, current_user.id)
    flash('Líneas agregadas al bulto.' if ok else (err or 'Error.'),
          'success' if ok else 'danger')
    return redirect(url_for('wms_packing_detail', run_id=run_id))


@app.route('/wms/packing/<int:run_id>/package/<int:pkg_id>/close', methods=['POST'])
@login_required
@require_permission('wms:pack_manage')
def wms_packing_package_close(run_id, pkg_id):
    pkg = WmsPackage.query.get_or_404(pkg_id)
    if pkg.packing_run_id != run_id:
        flash('Bulto no pertenece a este run.', 'danger')
        return redirect(url_for('wms_packing_detail', run_id=run_id))
    ok, err = close_package(pkg_id, current_user.id)
    flash('Bulto cerrado.' if ok else (err or 'Error.'), 'success' if ok else 'danger')
    return redirect(url_for('wms_packing_detail', run_id=run_id))


@app.route('/wms/packing/<int:run_id>/transition', methods=['POST'])
@login_required
@require_permission('wms:pack_manage')
def wms_packing_transition(run_id):
    new_status = (request.form.get('new_status') or '').strip().upper()
    ok, err = transition_run_status(run_id, new_status, current_user.id)
    flash(f'Estado: {new_status}.' if ok else (err or 'Error.'),
          'success' if ok else 'danger')
    return redirect(url_for('wms_packing_detail', run_id=run_id))


def init_database():
    """Initialize database with safe schema migration for RBAC and Audit columns."""
    from sqlalchemy import inspect, text
    
    db.create_all()
    ensure_inventory_schema()
    ensure_ai_schema()

    with db.engine.connect() as conn:
        _ensure_wms_defaults()
        db.session.commit()
        print("[WMS] Default warehouse and location ensured")

    # Backfill de columnas vía ALTER TABLE crudo (sintaxis SQLite-only:
    # DATETIME, BOOLEAN DEFAULT 0/1). Solo aplica a instalaciones SQLite
    # antiguas; en una BD nueva (Postgres/Supabase) ya existen vía
    # db.create_all() y se omite.
    if db.engine.dialect.name == 'sqlite':
        # Cycle count task: auto-add review/reject columns for existing DBs
        cc_inspector = inspect(db.engine)
        if 'wms_cycle_count_task' in cc_inspector.get_table_names():
            cc_cols = [c['name'] for c in cc_inspector.get_columns('wms_cycle_count_task')]
            _cc_migrations = {
                'reviewed_by_user_id': "ALTER TABLE wms_cycle_count_task ADD COLUMN reviewed_by_user_id INTEGER",
                'reviewed_at': "ALTER TABLE wms_cycle_count_task ADD COLUMN reviewed_at DATETIME",
                'rejection_reason': "ALTER TABLE wms_cycle_count_task ADD COLUMN rejection_reason TEXT",
            }
            for col_name, sql_stmt in _cc_migrations.items():
                if col_name not in cc_cols:
                    with db.engine.connect() as conn:
                        conn.execute(text(sql_stmt))
                        conn.commit()
                    print(f"[COUNT] Added column wms_cycle_count_task.{col_name}")

        inspector = inspect(db.engine)

        user_columns = [col['name'] for col in inspector.get_columns('user')]

        if 'role' not in user_columns:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE user ADD COLUMN role VARCHAR(50) DEFAULT 'Admin'"))
                conn.commit()
            print("✅ Added 'role' column to user table")

        if 'is_active' not in user_columns:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE user ADD COLUMN is_active BOOLEAN DEFAULT 1"))
                conn.commit()
            print("✅ Added 'is_active' column to user table")

        if 'role_id' not in user_columns:
            with db.engine.connect() as conn:
                conn.execute(text("ALTER TABLE user ADD COLUMN role_id INTEGER"))
                conn.commit()
            print("✅ Added 'role_id' column to user table")

        if 'run' in inspector.get_table_names():
            run_columns = [col['name'] for col in inspector.get_columns('run')]

            if 'user_id' not in run_columns:
                with db.engine.connect() as conn:
                    conn.execute(text("ALTER TABLE run ADD COLUMN user_id INTEGER"))
                    conn.commit()
                print("✅ Added 'user_id' column to run table")

            if 'rows_count' not in run_columns:
                with db.engine.connect() as conn:
                    conn.execute(text("ALTER TABLE run ADD COLUMN rows_count INTEGER"))
                    conn.commit()
                print("✅ Added 'rows_count' column to run table")

            if 'predictions_count' not in run_columns:
                with db.engine.connect() as conn:
                    conn.execute(text("ALTER TABLE run ADD COLUMN predictions_count INTEGER"))
                    conn.commit()
                print("✅ Added 'predictions_count' column to run table")

            if 'is_active' not in run_columns:
                with db.engine.connect() as conn:
                    conn.execute(text("ALTER TABLE run ADD COLUMN is_active BOOLEAN DEFAULT 0"))
                    conn.commit()
                print("✅ Added 'is_active' column to run table")
            if 'exhaust_cd_stock' not in run_columns:
                with db.engine.connect() as conn:
                    conn.execute(text("ALTER TABLE run ADD COLUMN exhaust_cd_stock BOOLEAN NOT NULL DEFAULT 0"))
                    conn.commit()
                print("✅ Added 'exhaust_cd_stock' column to run table")

    seed_rbac()

    admin = User.query.filter_by(username="admin").first()
    if not admin:
        admin_role = Role.query.filter_by(name='Admin').first()
        admin = User(
            username="admin",
            password_hash=generate_password_hash("admin"),
            role='Admin',
            role_id=admin_role.id if admin_role else None,
            is_active=True
        )
        db.session.add(admin)
        db.session.commit()
        print("[INIT] Admin created")
    else:
        needs_update = False
        if admin.role != 'Admin':
            admin.role = 'Admin'
            needs_update = True
        if not admin.is_active:
            admin.is_active = True
            needs_update = True
        if admin.role_id is None:
            admin_role = Role.query.filter_by(name='Admin').first()
            if admin_role:
                admin.role_id = admin_role.id
                needs_update = True
        if needs_update:
            db.session.commit()
            print("[INIT] Admin promoted to admin role")
        else:
            print("[INIT] Admin OK")


with app.app_context():
    init_database()


if __name__ == "__main__":
    app.run(
        host=os.getenv('FLASK_HOST', '127.0.0.1'),
        port=int(os.getenv('FLASK_PORT', '5000')),
        debug=os.getenv('FLASK_DEBUG', '0') == '1',
    )