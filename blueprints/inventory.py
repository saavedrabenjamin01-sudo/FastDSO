"""Blueprint inventario FastDSO — slow stock, store health, alertas, proyección compra."""
import io
import json
import logging
import time as _time
import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta
from io import BytesIO

import pandas as pd
from flask import (Blueprint, current_app, flash, jsonify, redirect,
                   render_template, request, send_file, url_for)
from flask_login import current_user, login_required
from sqlalchemy import func

from extensions import db
from models import (DistributionRecord, InventoryEvent, Prediction, Product,
                    Run, SkuLifecycle, SkuStoreLifecycle, SalesWeeklyAgg,
                    SlowStockRun, SlowStockSuggestion, StockCD, StockSnapshot,
                    Store)
from utils import (Pagination, compute_risk_score, get_analysis_end_date,
                   get_cd_operational_stock_bulk,
                   get_store_operational_stock_bulk, log_audit, normalize_sku,
                   paginate_list, require_permission)

bp = Blueprint('inventory', __name__)

alerts_logger = logging.getLogger('alerts_layer')

# =============================================================================
# AlertRecord — operationalised alert object
# =============================================================================

class AlertRecord:
    """
    Normalized alert record with standardized fields for operational decisions.

    Attributes:
        alert_type: BREAKAGE, PROJECTED_BREAKAGE, OVERSTOCK, NO_MOVEMENT
        severity: HIGH, MEDIUM, LOW
        sku_id: Product SKU identifier
        store_id: Store ID (nullable for CD-level alerts)
        action_hint: BUY, REDISTRIBUTE, BLOCK, NONE
    """
    __slots__ = ['alert_type', 'severity', 'sku_id', 'product_id', 'store_id',
                 'action_hint', 'woc', 'stock', 'rate', 'days_since_sale',
                 'location_name', 'location_type', 'reason', 'category']

    VALID_TYPES = {'BREAKAGE', 'PROJECTED_BREAKAGE', 'OVERSTOCK', 'NO_MOVEMENT'}
    VALID_SEVERITIES = {'HIGH', 'MEDIUM', 'LOW'}
    VALID_ACTIONS = {'BUY', 'REDISTRIBUTE', 'BLOCK', 'NONE'}

    def __init__(self, alert_type, severity, sku_id, product_id=None, store_id=None,
                 action_hint='NONE', woc=None, stock=0, rate=0.0, days_since_sale=None,
                 location_name='', location_type='store', reason='', category=''):
        self.alert_type = alert_type
        self.severity = severity
        self.sku_id = sku_id
        self.product_id = product_id
        self.store_id = store_id
        self.action_hint = action_hint
        self.woc = woc
        self.stock = stock
        self.rate = rate
        self.days_since_sale = days_since_sale
        self.location_name = location_name
        self.location_type = location_type
        self.reason = reason
        self.category = category

    def to_dict(self):
        """Convert to dictionary for JSON serialization and backward compatibility."""
        return {
            'type': self.alert_type,
            'alert_type': self.alert_type,
            'severity': self.severity,
            'sku': self.sku_id,
            'sku_id': self.sku_id,
            'product_id': self.product_id,
            'store_id': self.store_id,
            'action_hint': self.action_hint,
            'woc': self.woc,
            'stock': self.stock,
            'rate': self.rate,
            'days_since_sale': self.days_since_sale,
            'location': self.location_name,
            'location_type': self.location_type,
            'reason': self.reason,
            'category': self.category,
            'product_name': '',  # Populated by consumer if needed
            'action': self._get_action_text()
        }

    def _get_action_text(self):
        """Get Spanish action text for UI display."""
        action_map = {
            'BUY': 'Reponer',
            'REDISTRIBUTE': 'Redistribuir',
            'BLOCK': 'Bloquear compra',
            'NONE': 'Revisar'
        }
        return action_map.get(self.action_hint, 'Revisar')

    @property
    def is_breakage(self):
        return self.alert_type == 'BREAKAGE'

    @property
    def is_projected_breakage(self):
        return self.alert_type == 'PROJECTED_BREAKAGE'

    @property
    def is_overstock(self):
        return self.alert_type == 'OVERSTOCK'

    @property
    def is_no_movement(self):
        return self.alert_type == 'NO_MOVEMENT'

    @property
    def forces_buy(self):
        """Returns True if this alert should force a BUY decision."""
        return self.alert_type == 'BREAKAGE' and self.severity == 'HIGH'

    @property
    def forces_no_buy(self):
        """Returns True if this alert should force a NO_BUY decision."""
        return self.alert_type == 'OVERSTOCK' and self.severity in ('HIGH', 'MEDIUM')

    @property
    def forces_block(self):
        """Returns True if this alert should force a BLOCK decision."""
        return self.alert_type == 'NO_MOVEMENT' and self.severity in ('HIGH', 'MEDIUM')

    @property
    def is_slow_stock_eligible(self):
        """Returns True if this alert makes the SKU eligible for slow stock analysis."""
        return self.alert_type == 'NO_MOVEMENT'

    @property
    def is_redistribution_source(self):
        """Returns True if this alert marks the SKU as a redistribution source."""
        return self.alert_type == 'OVERSTOCK'

    @property
    def is_redistribution_destination(self):
        """Returns True if this alert marks the store as a redistribution priority destination."""
        return self.alert_type == 'BREAKAGE'


# =============================================================================
# Alert configuration and cache
# =============================================================================

ALERT_PARAMS = {
    'MIN_WOC': 1.5,
    'MAX_WOC': 6.0,
    'DEAD_DAYS_STORE': 60,
    'DEAD_DAYS_GLOBAL': 90,
    'BROKEN_STOCK_DAYS': 45,
    'RECENT_WINDOW_WEEKS': 4
}

_alerts_cache = {'data': None, 'time': 0}
ALERTS_CACHE_TTL = 45


# =============================================================================
# Slow Stock configuration
# =============================================================================

SLOW_STOCK_PARAMS = {
    'HISTORY_WINDOW_WEEKS': 12,
    'RECENT_WINDOW_WEEKS': 4,
    'DEAD_DAYS_STORE': 60,
    'DEAD_DAYS_GLOBAL': 90,
    'SLOW_MIN_DAYS_STORE': 21,
    'DEAD_PURCHASE_DAYS': 120,
    'SLOW_RATE_THRESHOLD': 0.3,
    'MIN_WOC': 1.5,
    'MAX_WOC': 6.0,
    'RECEIVER_MIN_RATE': 0.5,
    'RECEIVER_WOC_MIN': 1.5,
    'TARGET_RECEIVER_WOC': 2.5,
    'DONOR_FLOOR': 1,
    'MIN_TRANSFER_QTY': 2
}


# =============================================================================
# Store Health configuration
# =============================================================================

STORE_HEALTH_WEIGHTS = {
    'FILL_RATE': 0.30,
    'STOCKOUT_RATE': 0.30,
    'OVERSTOCK_RATE': 0.20,
    'SALES_VELOCITY': 0.20,
    'MAX_WOC': 8.0
}


# =============================================================================
# Helper: category list
# =============================================================================

def get_category_list():
    """Get list of distinct categories from Product table."""
    categories = (
        db.session.query(Product.category)
        .filter(Product.category.isnot(None))
        .filter(Product.category != '')
        .distinct()
        .order_by(Product.category)
        .all()
    )
    return [c[0] for c in categories]


# =============================================================================
# Alerts — compute_alerts, compute_alerts_normalized, helpers
# =============================================================================

def compute_alerts(params=None):
    """
    Compute dynamic alerts using Macro Sales (SalesWeeklyAgg) and lifecycle tables.
    Returns list of alert dicts sorted by severity (HIGH > MEDIUM > LOW).

    Alert types:
    - PROJECTED_STOCKOUT: Store has stock but low WOC
    - OVERSTOCK: Stock exceeds WOC threshold
    - SILENT_SKU: No sales for extended period (uses lifecycle)
    - BROKEN_STOCK: Store has zero stock but recent demand (uses lifecycle)
    """
    if params is None:
        params = ALERT_PARAMS.copy()

    today = date.today()
    alerts = []
    severity_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}

    products = {p.id: p for p in Product.query.all()}
    stores = {s.id: s for s in Store.query.all()}

    if not products or not stores:
        return alerts

    store_op = get_store_operational_stock_bulk()
    store_stock = {(pid, sid): qty for (sid, pid), qty in store_op.items()}

    cd_stock = get_cd_operational_stock_bulk()

    recent_window = params.get('RECENT_WINDOW_WEEKS', 4)
    cutoff_week = today - timedelta(weeks=recent_window)
    cutoff_week = cutoff_week - timedelta(days=cutoff_week.weekday())

    sales_query = db.session.query(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id,
        db.func.sum(SalesWeeklyAgg.units).label('total_units')
    ).filter(
        SalesWeeklyAgg.week_start >= cutoff_week
    ).group_by(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id
    ).all()

    sales_rate = {}
    for row in sales_query:
        weekly_rate = row.total_units / recent_window if recent_window > 0 else 0
        sales_rate[(row.product_id, row.store_id)] = weekly_rate

    last_sale_store = {}
    for lc in SkuStoreLifecycle.query.all():
        if lc.last_sale_date_store:
            last_sale_store[(lc.product_id, lc.store_id)] = lc.last_sale_date_store

    last_sale_global = {}
    for lc in SkuLifecycle.query.all():
        if lc.last_sale_date_global:
            last_sale_global[lc.product_id] = lc.last_sale_date_global

    min_woc = params.get('MIN_WOC', 1.5)
    max_woc = params.get('MAX_WOC', 6.0)
    dead_days_store = params.get('DEAD_DAYS_STORE', 60)
    dead_days_global = params.get('DEAD_DAYS_GLOBAL', 90)
    broken_stock_days = params.get('BROKEN_STOCK_DAYS', 45)

    for (pid, sid), qty in store_stock.items():
        if qty <= 0:
            continue

        product = products.get(pid)
        store = stores.get(sid)
        if not product or not store:
            continue

        rate = sales_rate.get((pid, sid), 0)
        woc = qty / rate if rate > 0 else 9999
        last_sale = last_sale_store.get((pid, sid))
        days_since = (today - last_sale).days if last_sale else 9999

        if rate > 0:
            if woc < 0.5:
                alerts.append({
                    'type': 'PROJECTED_STOCKOUT',
                    'severity': 'HIGH',
                    'sku': product.sku,
                    'product_name': product.name,
                    'category': product.category or '',
                    'location': store.name,
                    'location_type': 'store',
                    'woc': round(woc, 1),
                    'stock': qty,
                    'rate': round(rate, 2),
                    'reason': f'WOC {round(woc, 1)} sem < 0.5',
                    'action': 'Reponer urgente'
                })
            elif woc < min_woc:
                alerts.append({
                    'type': 'PROJECTED_STOCKOUT',
                    'severity': 'MEDIUM',
                    'sku': product.sku,
                    'product_name': product.name,
                    'category': product.category or '',
                    'location': store.name,
                    'location_type': 'store',
                    'woc': round(woc, 1),
                    'stock': qty,
                    'rate': round(rate, 2),
                    'reason': f'WOC {round(woc, 1)} sem < {min_woc}',
                    'action': 'Reponer'
                })

        if rate > 0:
            if woc > max_woc * 2:
                alerts.append({
                    'type': 'OVERSTOCK',
                    'severity': 'HIGH',
                    'sku': product.sku,
                    'product_name': product.name,
                    'category': product.category or '',
                    'location': store.name,
                    'location_type': 'store',
                    'woc': round(woc, 1) if woc < 9999 else None,
                    'stock': qty,
                    'rate': round(rate, 2),
                    'reason': f'WOC {round(woc, 1)} sem > {max_woc * 2}',
                    'action': 'Redistribuir'
                })
            elif woc > max_woc:
                alerts.append({
                    'type': 'OVERSTOCK',
                    'severity': 'MEDIUM',
                    'sku': product.sku,
                    'product_name': product.name,
                    'category': product.category or '',
                    'location': store.name,
                    'location_type': 'store',
                    'woc': round(woc, 1) if woc < 9999 else None,
                    'stock': qty,
                    'rate': round(rate, 2),
                    'reason': f'WOC {round(woc, 1)} sem > {max_woc}',
                    'action': 'Revisar inventario'
                })

        if days_since >= dead_days_store:
            if days_since >= dead_days_store * 2:
                severity = 'HIGH'
            elif days_since >= dead_days_store * 1.5:
                severity = 'MEDIUM'
            else:
                severity = 'LOW'
            alerts.append({
                'type': 'SILENT_SKU',
                'severity': severity,
                'sku': product.sku,
                'product_name': product.name,
                'category': product.category or '',
                'location': store.name,
                'location_type': 'store',
                'woc': round(woc, 1) if woc < 9999 else None,
                'stock': qty,
                'rate': round(rate, 2),
                'days_since_sale': days_since if days_since < 9999 else None,
                'reason': f'{days_since} días sin venta' if days_since < 9999 else 'Sin ventas registradas',
                'action': 'Liquidar' if severity == 'HIGH' else 'Revisar'
            })

    for (pid, sid), last_date in last_sale_store.items():
        stock_qty = store_stock.get((pid, sid), 0)
        if stock_qty > 0:
            continue

        product = products.get(pid)
        store = stores.get(sid)
        if not product or not store:
            continue

        days_since = (today - last_date).days if last_date else 9999
        if days_since <= broken_stock_days:
            rate = sales_rate.get((pid, sid), 0)
            if days_since <= 14:
                severity = 'HIGH'
            elif days_since <= 30:
                severity = 'MEDIUM'
            else:
                severity = 'LOW'
            alerts.append({
                'type': 'BROKEN_STOCK',
                'severity': severity,
                'sku': product.sku,
                'product_name': product.name,
                'category': product.category or '',
                'location': store.name,
                'location_type': 'store',
                'woc': None,
                'stock': 0,
                'rate': round(rate, 2) if rate else None,
                'days_since_sale': days_since,
                'reason': f'Quiebre: {days_since} días desde última venta',
                'action': 'Reponer'
            })

    for pid, qty in cd_stock.items():
        if qty <= 0:
            continue

        product = products.get(pid)
        if not product:
            continue

        global_rate = sum(sales_rate.get((pid, sid), 0) for sid in stores.keys())
        woc_cd = qty / global_rate if global_rate > 0 else 9999
        last_sale = last_sale_global.get(pid)
        days_since = (today - last_sale).days if last_sale else 9999

        if global_rate > 0 and woc_cd < 9999:
            if woc_cd > max_woc * 2:
                alerts.append({
                    'type': 'OVERSTOCK',
                    'severity': 'HIGH',
                    'sku': product.sku,
                    'product_name': product.name,
                    'category': product.category or '',
                    'location': 'Centro Distribución',
                    'location_type': 'cd',
                    'woc': round(woc_cd, 1),
                    'stock': qty,
                    'rate': round(global_rate, 2),
                    'reason': f'WOC CD {round(woc_cd, 1)} sem > {max_woc * 2}',
                    'action': 'Revisar compra'
                })
            elif woc_cd > max_woc:
                alerts.append({
                    'type': 'OVERSTOCK',
                    'severity': 'MEDIUM',
                    'sku': product.sku,
                    'product_name': product.name,
                    'category': product.category or '',
                    'location': 'Centro Distribución',
                    'location_type': 'cd',
                    'woc': round(woc_cd, 1),
                    'stock': qty,
                    'rate': round(global_rate, 2),
                    'reason': f'WOC CD {round(woc_cd, 1)} sem > {max_woc}',
                    'action': 'Revisar compra'
                })

        if days_since >= dead_days_global:
            if days_since >= dead_days_global * 2:
                severity = 'HIGH'
            elif days_since >= dead_days_global * 1.5:
                severity = 'MEDIUM'
            else:
                severity = 'LOW'
            alerts.append({
                'type': 'SILENT_SKU',
                'severity': severity,
                'sku': product.sku,
                'product_name': product.name,
                'category': product.category or '',
                'location': 'Centro Distribución',
                'location_type': 'cd',
                'woc': round(woc_cd, 1) if woc_cd < 9999 else None,
                'stock': qty,
                'rate': round(global_rate, 2),
                'days_since_sale': days_since if days_since < 9999 else None,
                'reason': f'{days_since} días sin venta global' if days_since < 9999 else 'Sin ventas registradas',
                'action': 'Liquidar' if severity == 'HIGH' else 'Revisar'
            })

    alerts.sort(key=lambda x: (severity_order.get(x['severity'], 99), x['sku']))

    return alerts


def compute_alerts_normalized(params=None):
    """
    Compute normalized AlertRecord objects for operational decision layer.

    This function generates alerts using the same logic as compute_alerts but
    returns AlertRecord objects with standardized fields for integration with
    Forecast, Slow Stock, and Redistribution modules.

    Alert Type Mapping:
        - BROKEN_STOCK → BREAKAGE
        - PROJECTED_STOCKOUT → PROJECTED_BREAKAGE
        - OVERSTOCK → OVERSTOCK
        - SILENT_SKU → NO_MOVEMENT

    Action Hint Rules:
        - BREAKAGE (HIGH) → BUY
        - PROJECTED_BREAKAGE → BUY
        - OVERSTOCK → REDISTRIBUTE
        - NO_MOVEMENT (MEDIUM/HIGH) → BLOCK
        - NO_MOVEMENT (LOW) → NONE
    """
    if params is None:
        params = ALERT_PARAMS.copy()

    today = date.today()
    alerts = []
    severity_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}

    products = {p.id: p for p in Product.query.all()}
    stores = {s.id: s for s in Store.query.all()}

    if not products or not stores:
        return alerts

    store_op = get_store_operational_stock_bulk()
    store_stock = {(pid, sid): qty for (sid, pid), qty in store_op.items()}

    cd_stock = get_cd_operational_stock_bulk()

    recent_window = params.get('RECENT_WINDOW_WEEKS', 4)
    cutoff_week = today - timedelta(weeks=recent_window)
    cutoff_week = cutoff_week - timedelta(days=cutoff_week.weekday())

    sales_query = db.session.query(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id,
        db.func.sum(SalesWeeklyAgg.units).label('total_units')
    ).filter(
        SalesWeeklyAgg.week_start >= cutoff_week
    ).group_by(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id
    ).all()

    sales_rate = {}
    for row in sales_query:
        weekly_rate = row.total_units / recent_window if recent_window > 0 else 0
        sales_rate[(row.product_id, row.store_id)] = weekly_rate

    last_sale_store = {}
    for lc in SkuStoreLifecycle.query.all():
        if lc.last_sale_date_store:
            last_sale_store[(lc.product_id, lc.store_id)] = lc.last_sale_date_store

    last_sale_global = {}
    for lc in SkuLifecycle.query.all():
        if lc.last_sale_date_global:
            last_sale_global[lc.product_id] = lc.last_sale_date_global

    min_woc = params.get('MIN_WOC', 1.5)
    max_woc = params.get('MAX_WOC', 6.0)
    dead_days_store = params.get('DEAD_DAYS_STORE', 60)
    dead_days_global = params.get('DEAD_DAYS_GLOBAL', 90)
    broken_stock_days = params.get('BROKEN_STOCK_DAYS', 45)

    for (pid, sid), qty in store_stock.items():
        if qty <= 0:
            continue

        product = products.get(pid)
        store = stores.get(sid)
        if not product or not store:
            continue

        rate = sales_rate.get((pid, sid), 0)
        woc = qty / rate if rate > 0 else 9999
        last_sale = last_sale_store.get((pid, sid))
        days_since = (today - last_sale).days if last_sale else 9999

        if rate > 0:
            if woc < 0.5:
                alerts.append(AlertRecord(
                    alert_type='PROJECTED_BREAKAGE',
                    severity='HIGH',
                    sku_id=product.sku,
                    product_id=pid,
                    store_id=sid,
                    action_hint='BUY',
                    woc=round(woc, 1),
                    stock=qty,
                    rate=round(rate, 2),
                    location_name=store.name,
                    location_type='store',
                    reason=f'WOC {round(woc, 1)} sem < 0.5',
                    category=product.category or ''
                ))
            elif woc < min_woc:
                alerts.append(AlertRecord(
                    alert_type='PROJECTED_BREAKAGE',
                    severity='MEDIUM',
                    sku_id=product.sku,
                    product_id=pid,
                    store_id=sid,
                    action_hint='BUY',
                    woc=round(woc, 1),
                    stock=qty,
                    rate=round(rate, 2),
                    location_name=store.name,
                    location_type='store',
                    reason=f'WOC {round(woc, 1)} sem < {min_woc}',
                    category=product.category or ''
                ))

        if rate > 0:
            if woc > max_woc * 2:
                alerts.append(AlertRecord(
                    alert_type='OVERSTOCK',
                    severity='HIGH',
                    sku_id=product.sku,
                    product_id=pid,
                    store_id=sid,
                    action_hint='REDISTRIBUTE',
                    woc=round(woc, 1) if woc < 9999 else None,
                    stock=qty,
                    rate=round(rate, 2),
                    location_name=store.name,
                    location_type='store',
                    reason=f'WOC {round(woc, 1)} sem > {max_woc * 2}',
                    category=product.category or ''
                ))
            elif woc > max_woc:
                alerts.append(AlertRecord(
                    alert_type='OVERSTOCK',
                    severity='MEDIUM',
                    sku_id=product.sku,
                    product_id=pid,
                    store_id=sid,
                    action_hint='REDISTRIBUTE',
                    woc=round(woc, 1) if woc < 9999 else None,
                    stock=qty,
                    rate=round(rate, 2),
                    location_name=store.name,
                    location_type='store',
                    reason=f'WOC {round(woc, 1)} sem > {max_woc}',
                    category=product.category or ''
                ))

        if days_since >= dead_days_store:
            if days_since >= dead_days_store * 2:
                severity = 'HIGH'
                action_hint = 'BLOCK'
            elif days_since >= dead_days_store * 1.5:
                severity = 'MEDIUM'
                action_hint = 'BLOCK'
            else:
                severity = 'LOW'
                action_hint = 'NONE'
            alerts.append(AlertRecord(
                alert_type='NO_MOVEMENT',
                severity=severity,
                sku_id=product.sku,
                product_id=pid,
                store_id=sid,
                action_hint=action_hint,
                woc=round(woc, 1) if woc < 9999 else None,
                stock=qty,
                rate=round(rate, 2),
                days_since_sale=days_since if days_since < 9999 else None,
                location_name=store.name,
                location_type='store',
                reason=f'{days_since} días sin venta' if days_since < 9999 else 'Sin ventas registradas',
                category=product.category or ''
            ))

    for (pid, sid), last_date in last_sale_store.items():
        stock_qty = store_stock.get((pid, sid), 0)
        if stock_qty > 0:
            continue

        product = products.get(pid)
        store = stores.get(sid)
        if not product or not store:
            continue

        days_since = (today - last_date).days if last_date else 9999
        if days_since <= broken_stock_days:
            rate = sales_rate.get((pid, sid), 0)
            if days_since <= 14:
                severity = 'HIGH'
            elif days_since <= 30:
                severity = 'MEDIUM'
            else:
                severity = 'LOW'
            alerts.append(AlertRecord(
                alert_type='BREAKAGE',
                severity=severity,
                sku_id=product.sku,
                product_id=pid,
                store_id=sid,
                action_hint='BUY' if severity == 'HIGH' else 'NONE',
                woc=None,
                stock=0,
                rate=round(rate, 2) if rate else 0.0,
                days_since_sale=days_since,
                location_name=store.name,
                location_type='store',
                reason=f'Quiebre: {days_since} días desde última venta',
                category=product.category or ''
            ))

    for pid, qty in cd_stock.items():
        if qty <= 0:
            continue

        product = products.get(pid)
        if not product:
            continue

        global_rate = sum(sales_rate.get((pid, sid), 0) for sid in stores.keys())
        woc_cd = qty / global_rate if global_rate > 0 else 9999
        last_sale = last_sale_global.get(pid)
        days_since = (today - last_sale).days if last_sale else 9999

        if global_rate > 0 and woc_cd < 9999:
            if woc_cd > max_woc * 2:
                alerts.append(AlertRecord(
                    alert_type='OVERSTOCK',
                    severity='HIGH',
                    sku_id=product.sku,
                    product_id=pid,
                    store_id=None,
                    action_hint='REDISTRIBUTE',
                    woc=round(woc_cd, 1),
                    stock=qty,
                    rate=round(global_rate, 2),
                    location_name='Centro Distribución',
                    location_type='cd',
                    reason=f'WOC CD {round(woc_cd, 1)} sem > {max_woc * 2}',
                    category=product.category or ''
                ))
            elif woc_cd > max_woc:
                alerts.append(AlertRecord(
                    alert_type='OVERSTOCK',
                    severity='MEDIUM',
                    sku_id=product.sku,
                    product_id=pid,
                    store_id=None,
                    action_hint='REDISTRIBUTE',
                    woc=round(woc_cd, 1),
                    stock=qty,
                    rate=round(global_rate, 2),
                    location_name='Centro Distribución',
                    location_type='cd',
                    reason=f'WOC CD {round(woc_cd, 1)} sem > {max_woc}',
                    category=product.category or ''
                ))

        if days_since >= dead_days_global:
            if days_since >= dead_days_global * 2:
                severity = 'HIGH'
                action_hint = 'BLOCK'
            elif days_since >= dead_days_global * 1.5:
                severity = 'MEDIUM'
                action_hint = 'BLOCK'
            else:
                severity = 'LOW'
                action_hint = 'NONE'
            alerts.append(AlertRecord(
                alert_type='NO_MOVEMENT',
                severity=severity,
                sku_id=product.sku,
                product_id=pid,
                store_id=None,
                action_hint=action_hint,
                woc=round(woc_cd, 1) if woc_cd < 9999 else None,
                stock=qty,
                rate=round(global_rate, 2),
                days_since_sale=days_since if days_since < 9999 else None,
                location_name='Centro Distribución',
                location_type='cd',
                reason=f'{days_since} días sin venta global' if days_since < 9999 else 'Sin ventas registradas',
                category=product.category or ''
            ))

    alerts.sort(key=lambda x: (severity_order.get(x.severity, 99), x.sku_id))

    return alerts


def get_redistribution_candidates(alerts_list=None):
    """
    Get redistribution candidates and destinations from alerts.

    Returns:
        dict with keys:
            - sources: List of dicts for OVERSTOCK alerts
            - destinations: List of dicts for BREAKAGE alerts
    """
    if alerts_list is None:
        alerts_list = compute_alerts_normalized()

    sources = []
    destinations = []

    for alert in alerts_list:
        if alert.is_redistribution_source and alert.store_id:
            sources.append({
                'sku': alert.sku_id,
                'product_id': alert.product_id,
                'store_id': alert.store_id,
                'stock': alert.stock,
                'woc': alert.woc,
                'severity': alert.severity
            })

        if alert.is_redistribution_destination and alert.store_id:
            destinations.append({
                'sku': alert.sku_id,
                'product_id': alert.product_id,
                'store_id': alert.store_id,
                'rate': alert.rate,
                'days_since_sale': alert.days_since_sale,
                'severity': alert.severity
            })

    return {'sources': sources, 'destinations': destinations}


def get_slow_stock_eligible_skus(alerts_list=None):
    """
    Get set of SKUs that are eligible for slow stock analysis based on NO_MOVEMENT alerts.

    Returns:
        Set of SKU identifiers
    """
    if alerts_list is None:
        alerts_list = compute_alerts_normalized()

    return {a.sku_id for a in alerts_list if a.is_slow_stock_eligible}


# =============================================================================
# Slow Stock analysis
# =============================================================================

def compute_slow_stock_analysis(params=None):
    """
    Compute slow/dead stock analysis for stores and CD.

    Integrates with Operational Alerts Layer:
    - SKUs with NO_MOVEMENT alerts are automatically eligible for slow stock analysis
    - Alert-driven eligibility is merged with computed analysis

    Returns dict with store_analysis, cd_analysis, and transfer_suggestions.
    """
    if params is None:
        params = SLOW_STOCK_PARAMS.copy()

    today = date.today()

    alert_eligible_skus = get_slow_stock_eligible_skus()
    alerts_logger.info(f"Slow Stock Analysis: {len(alert_eligible_skus)} SKUs eligible via NO_MOVEMENT alerts")

    # Use analysis end date from macro sales instead of today
    analysis_end = get_analysis_end_date()

    # Build product and store lookups
    products = {p.id: p for p in Product.query.all()}
    stores = {s.id: s for s in Store.query.all()}

    # Get store stock (operational)
    op_store_stock = get_store_operational_stock_bulk()
    # Get CD stock (operational)
    cd_stock = get_cd_operational_stock_bulk()

    if not op_store_stock and not cd_stock:
        return {'store_analysis': [], 'cd_analysis': [], 'transfers': [], 'error': 'No stock data available'}

    store_stock = {}
    for (sid, pid), qty in op_store_stock.items():
        store_stock[(pid, sid)] = qty

    # Get lifecycle data
    lifecycle_global = {lc.product_id: lc for lc in SkuLifecycle.query.all()}
    lifecycle_store = {}
    for lcs in SkuStoreLifecycle.query.all():
        lifecycle_store[(lcs.product_id, lcs.store_id)] = lcs

    # Compute sales rates from SalesWeeklyAgg (Macro Sales)
    recent_window = params['RECENT_WINDOW_WEEKS']
    window_start_week = analysis_end - timedelta(weeks=recent_window)
    window_start_week = window_start_week - timedelta(days=window_start_week.weekday())

    current_app.logger.info(f"Slow Stock using SalesWeeklyAgg from {window_start_week} to {analysis_end}")

    # Sales rate per SKU-store from SalesWeeklyAgg
    sales_query = db.session.query(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id,
        db.func.sum(SalesWeeklyAgg.units).label('total_units'),
        db.func.count(db.func.distinct(SalesWeeklyAgg.week_start)).label('weeks_count')
    ).filter(
        SalesWeeklyAgg.week_start >= window_start_week
    ).group_by(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id
    ).all()

    sales_rate = {}
    for row in sales_query:
        weekly_rate = row.total_units / max(row.weeks_count, 1)
        sales_rate[(row.product_id, row.store_id)] = weekly_rate

    # Compute last sale from SalesWeeklyAgg max week with units>0 if not in lifecycle
    last_sale_agg = db.session.query(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id,
        db.func.max(SalesWeeklyAgg.week_start).label('last_week')
    ).filter(
        SalesWeeklyAgg.units > 0
    ).group_by(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id
    ).all()

    last_sale_store_fallback = {}
    last_sale_global_fallback = {}
    for row in last_sale_agg:
        last_week = row.last_week
        if last_week:
            last_sale_store_fallback[(row.product_id, row.store_id)] = last_week
            if row.product_id not in last_sale_global_fallback or last_week > last_sale_global_fallback[row.product_id]:
                last_sale_global_fallback[row.product_id] = last_week

    # Classify store-level status
    store_analysis = []
    donors = {}  # product_id -> list of (store_id, status, stock)

    for (pid, sid), qty in store_stock.items():
        if qty <= 0:
            continue

        product = products.get(pid)
        store = stores.get(sid)
        if not product or not store:
            continue

        # Get last sale date for this SKU-store
        lcs = lifecycle_store.get((pid, sid))
        if lcs and lcs.last_sale_date_store:
            last_sale = lcs.last_sale_date_store
        else:
            last_sale = last_sale_store_fallback.get((pid, sid))

        days_since_last_sale = (today - last_sale).days if last_sale else 9999
        rate = sales_rate.get((pid, sid), 0)

        # Calculate weeks of coverage (WOC)
        woc = qty / max(rate, 0.01) if rate > 0 else 9999

        # Classification: DEAD_STORE, SLOW_STORE, LOW_STOCK, HEALTHY_STORE
        # Priority: DEAD > SLOW > LOW_STOCK > HEALTHY
        if days_since_last_sale >= params['DEAD_DAYS_STORE']:
            status = 'DEAD_STORE'
        elif rate <= params['SLOW_RATE_THRESHOLD']:
            # Low sales rate means SLOW regardless of days
            status = 'SLOW_STORE'
        elif woc > params['MAX_WOC']:
            # Overstock (high WOC) is also SLOW
            status = 'SLOW_STORE'
        elif rate > params['SLOW_RATE_THRESHOLD'] and woc < params['MIN_WOC']:
            # Active sales (above slow threshold) but low coverage
            status = 'LOW_STOCK'
        else:
            status = 'HEALTHY_STORE'

        alert_flagged = product.sku in alert_eligible_skus

        if alert_flagged and status == 'HEALTHY_STORE':
            status = 'SLOW_STORE'
            alerts_logger.info(f"[{product.sku}] Slow Stock: Alert flag overrides HEALTHY -> SLOW_STORE")

        store_analysis.append({
            'sku': product.sku,
            'product_name': product.name,
            'store': store.name,
            'stock': qty,
            'days_since_last_sale': days_since_last_sale,
            'sales_rate': round(rate, 2),
            'coverage_weeks': round(woc, 1) if woc < 9999 else None,
            'status': status,
            'product_id': pid,
            'store_id': sid,
            'alert_flagged': alert_flagged
        })

        # Track donors (DEAD or SLOW only)
        if status in ['DEAD_STORE', 'SLOW_STORE']:
            if pid not in donors:
                donors[pid] = []
            donors[pid].append((sid, status, qty))

    # Classify CD-level status
    cd_analysis = []
    for pid, qty in cd_stock.items():
        if qty <= 0:
            continue

        product = products.get(pid)
        if not product:
            continue

        # Get global lifecycle data
        lc = lifecycle_global.get(pid)
        last_sale_global = lc.last_sale_date_global if lc and lc.last_sale_date_global else last_sale_global_fallback.get(pid)
        last_purchase = lc.last_purchase_date if lc else None

        days_since_last_sale_global = (today - last_sale_global).days if last_sale_global else 9999
        days_since_last_purchase = (today - last_purchase).days if last_purchase else 9999

        # Calculate CD WOC for this SKU (CD stock only, not total stock)
        global_rate = sum(sales_rate.get((pid, sid), 0) for sid in stores.keys())
        woc_cd = qty / max(global_rate, 0.01) if global_rate > 0 else 9999

        # Classification: DEAD_CD, SLOW_CD, HEALTHY_CD
        if days_since_last_sale_global >= params['DEAD_DAYS_GLOBAL'] or days_since_last_purchase >= params.get('DEAD_PURCHASE_DAYS', 120):
            status = 'DEAD_CD'
        elif global_rate <= params['SLOW_RATE_THRESHOLD'] or woc_cd > params['MAX_WOC']:
            status = 'SLOW_CD'
        else:
            status = 'HEALTHY_CD'

        # Check if there are active receivers for this SKU
        has_receivers = any(
            sales_rate.get((pid, sid), 0) >= params['RECEIVER_MIN_RATE']
            for sid in stores.keys()
        )

        recommendation = ''
        if status == 'DEAD_CD':
            if has_receivers:
                recommendation = 'Redistribuir a tiendas'
            else:
                recommendation = 'Considerar liquidación'
        elif status == 'SLOW_CD':
            recommendation = 'Revisar movimiento'

        # Only add non-healthy CD entries (DEAD_CD, SLOW_CD)
        if status in ['DEAD_CD', 'SLOW_CD']:
            cd_analysis.append({
                'sku': product.sku,
                'product_name': product.name,
                'stock_cd': qty,
                'days_since_last_sale_global': days_since_last_sale_global if days_since_last_sale_global < 9999 else None,
                'days_since_last_purchase': days_since_last_purchase if days_since_last_purchase < 9999 else None,
                'global_rate': round(global_rate, 2),
                'woc_cd': round(woc_cd, 1) if woc_cd < 9999 else None,
                'status': status,
                'recommendation': recommendation,
                'product_id': pid
            })

    # Generate transfer suggestions
    transfers = []

    for pid, donor_list in donors.items():
        product = products.get(pid)
        if not product:
            continue

        # Find receivers for this SKU
        receivers = []
        for sid in stores.keys():
            rate = sales_rate.get((pid, sid), 0)
            stock = store_stock.get((pid, sid), 0)
            woc = stock / max(rate, 0.01)

            # Qualify as receiver
            if rate >= params['RECEIVER_MIN_RATE'] or (rate > 0 and woc < params['RECEIVER_WOC_MIN']):
                need = max(int(params['TARGET_RECEIVER_WOC'] * rate) - stock, 0)
                if need > 0:
                    receivers.append((sid, rate, stock, woc, need))

        # Sort receivers by sales rate descending
        receivers.sort(key=lambda x: -x[1])

        # Sort donors by available qty descending
        donor_list.sort(key=lambda x: -x[2])

        for donor_sid, donor_status, donor_stock in donor_list:
            available = max(donor_stock - params['DONOR_FLOOR'], 0)
            if available < params['MIN_TRANSFER_QTY']:
                continue

            for i, (recv_sid, recv_rate, recv_stock, recv_woc, recv_need) in enumerate(receivers):
                if available <= 0:
                    break
                if recv_need <= 0:
                    continue
                if recv_sid == donor_sid:
                    continue

                # Determine transfer qty
                transfer_qty = min(available, recv_need)
                if transfer_qty < params['MIN_TRANSFER_QTY']:
                    # Allow qty 1 if receiver has 0 stock and has sales history
                    if recv_stock == 0 and recv_rate > 0:
                        transfer_qty = min(available, recv_need, 1) if transfer_qty >= 1 else 0
                    else:
                        continue

                if transfer_qty > 0:
                    transfers.append({
                        'sku': product.sku,
                        'product_name': product.name,
                        'from_store': stores[donor_sid].name,
                        'to_store': stores[recv_sid].name,
                        'qty': transfer_qty,
                        'donor_status': donor_status,
                        'receiver_sales_rate': round(recv_rate, 2),
                        'receiver_woc': round(recv_woc, 2),
                        'reason': f'{donor_status} → demanda activa',
                        'product_id': pid,
                        'from_store_id': donor_sid,
                        'to_store_id': recv_sid
                    })

                    available -= transfer_qty
                    receivers[i] = (recv_sid, recv_rate, recv_stock + transfer_qty,
                                    (recv_stock + transfer_qty) / max(recv_rate, 0.01),
                                    max(recv_need - transfer_qty, 0))

    # Build global-level analysis (aggregated per SKU)
    global_analysis = []
    sku_global_data = {}

    # Get all unique product IDs from both store_stock and cd_stock
    all_pids = set()
    for (pid, sid) in store_stock.keys():
        all_pids.add(pid)
    for pid in cd_stock.keys():
        all_pids.add(pid)

    # Aggregate store stock and sales per SKU
    for (pid, sid), qty in store_stock.items():
        if pid not in sku_global_data:
            sku_global_data[pid] = {'store_stock': 0, 'total_sales_rate': 0}
        sku_global_data[pid]['store_stock'] += qty
        sku_global_data[pid]['total_sales_rate'] += sales_rate.get((pid, sid), 0)

    # Ensure CD-only SKUs are included in global data
    for pid in all_pids:
        if pid not in sku_global_data:
            sku_global_data[pid] = {'store_stock': 0, 'total_sales_rate': 0}

    for pid, data in sku_global_data.items():
        product = products.get(pid)
        if not product:
            continue

        cd_qty = cd_stock.get(pid, 0)
        total_stock = data['store_stock'] + cd_qty
        total_rate = data['total_sales_rate']

        if total_stock <= 0:
            continue

        last_sale_global = last_sale_global_fallback.get(pid)
        days_since_last_sale = (today - last_sale_global).days if last_sale_global else 9999
        woc = total_stock / max(total_rate, 0.01) if total_rate > 0 else 9999

        # Global classification
        status = 'HEALTHY'
        if days_since_last_sale >= params['DEAD_DAYS_GLOBAL']:
            status = 'DEAD'
        elif woc > params['MAX_WOC']:
            status = 'SLOW'
        elif total_rate <= 0:
            status = 'DEAD'

        global_analysis.append({
            'sku': product.sku,
            'product_name': product.name,
            'store': 'GLOBAL',
            'stock': total_stock,
            'stock_cd': cd_qty,
            'stock_stores': data['store_stock'],
            'days_since_last_sale': days_since_last_sale if days_since_last_sale < 9999 else None,
            'sales_rate': round(total_rate, 2),
            'coverage_weeks': round(woc, 1) if woc < 9999 else None,
            'status': status,
            'product_id': pid
        })

    return {
        'store_analysis': store_analysis,
        'cd_analysis': cd_analysis,
        'transfers': transfers,
        'global_analysis': global_analysis
    }


# =============================================================================
# Store Health analysis
# =============================================================================

def compute_store_health_index(weights=None, sku_scope='core', category_filter=None, time_window=8, active_only=True):
    """
    Compute a health score (0-100) for each store based on weighted metrics.

    Parameters:
    - category_filter: Restrict SKUs to a specific category (None = all categories)
    - time_window: Weeks to analyze (default 8)
    - active_only: Only include SKUs with sales in window (default True)

    Metrics (demand-weighted for accuracy):
    - Fill Rate: Weighted coverage vs target WOC
    - Break Rate: Weighted share of demand in stockout SKUs
    - Overstock Rate: Weighted share of demand in overstocked SKUs
    - No-Movement Rate: Share of stock in zero-sales SKUs

    Health Score = 100 - 45*break_rate - 25*(1-fill_rate) - 20*overstock_rate - 10*no_movement_rate
    """
    if weights is None:
        weights = STORE_HEALTH_WEIGHTS.copy()

    target_woc = weights.get('TARGET_WOC', 1.0)
    max_woc = weights.get('MAX_WOC', 8.0)

    stores = {s.id: s for s in Store.query.all()}

    product_query = Product.query
    if category_filter:
        product_query = product_query.filter(Product.category == category_filter)
    all_products = {p.id: p for p in product_query.all()}

    # Get flagged products (excluded from distribution) - exclude from health metrics
    flagged_product_ids = {p.id for p in Product.query.filter(Product.eligible_for_distribution == False).all()}

    if not stores or not all_products:
        return {'error': 'Sin tiendas o productos registrados', 'stores': []}

    # Build SKU scope based on selected mode
    # Use analysis end date from macro sales instead of today
    analysis_end = get_analysis_end_date()
    scope_window_days = 90
    scope_runs_count = 5

    # Get SKUs with global sales in last N days - prefer SalesWeeklyAgg (macro layer) if available
    sales_cutoff = analysis_end - timedelta(days=scope_window_days)
    skus_with_sales = set()

    macro_count = db.session.query(func.count(SalesWeeklyAgg.id)).scalar() or 0
    if macro_count > 0:
        sales_query = db.session.query(SalesWeeklyAgg.product_id.distinct()).filter(
            SalesWeeklyAgg.week_start >= sales_cutoff
        ).all()
    else:
        sales_query = db.session.query(DistributionRecord.product_id.distinct()).filter(
            DistributionRecord.event_date >= sales_cutoff
        ).all()
    skus_with_sales = {r[0] for r in sales_query}

    # Get SKUs that appeared in recent distribution runs
    skus_in_runs = set()
    recent_runs = (
        Run.query
        .filter(Run.run_type == 'distribution')
        .order_by(Run.created_at.desc())
        .limit(scope_runs_count)
        .all()
    )
    if recent_runs:
        run_ids = [r.run_id for r in recent_runs]
        run_skus = db.session.query(Prediction.product_id.distinct()).filter(
            Prediction.run_id.in_(run_ids)
        ).all()
        skus_in_runs = {r[0] for r in run_skus}

    # Get SKUs with stock > 0 in any store (exclude CD) - via operational stock
    skus_with_store_stock = set()
    op_store_stock_health = get_store_operational_stock_bulk(store_ids=list(stores.keys()))
    for (sid, pid), qty in op_store_stock_health.items():
        if qty > 0:
            skus_with_store_stock.add(pid)

    # Build scope set based on mode
    all_product_ids = set(all_products.keys())

    if sku_scope == 'full':
        scope_skus = all_product_ids
    elif sku_scope == 'runs':
        scope_skus = skus_in_runs if skus_in_runs else all_product_ids
    else:  # 'core' - default
        scope_skus = skus_with_sales | skus_in_runs | skus_with_store_stock
        if not scope_skus:
            scope_skus = all_product_ids

    # Exclude flagged products from scope (flagged = managed by Slow Stock)
    scope_skus = scope_skus - flagged_product_ids

    # Compute exclusion stats
    excluded_skus = all_product_ids - scope_skus

    # Categorize excluded SKUs
    cd_only_no_sales = 0
    not_in_stores = 0
    not_in_runs = 0

    for pid in excluded_skus:
        has_store_stock = pid in skus_with_store_stock
        has_sales = pid in skus_with_sales
        has_runs = pid in skus_in_runs

        if not has_store_stock and not has_sales:
            cd_only_no_sales += 1
        if not has_store_stock:
            not_in_stores += 1
        if not has_runs:
            not_in_runs += 1

    scope_info = {
        'mode': sku_scope,
        'mode_label': {'core': 'Surtido Activo', 'runs': 'SKUs en Corridas', 'full': 'Catálogo Completo'}.get(sku_scope, sku_scope),
        'total_catalog': len(all_product_ids),
        'skus_in_scope': len(scope_skus),
        'skus_excluded': len(excluded_skus),
        'excluded_cd_only': cd_only_no_sales,
        'excluded_no_store_stock': not_in_stores,
        'excluded_no_runs': not_in_runs,
        'skus_with_sales': len(skus_with_sales),
        'skus_in_runs': len(skus_in_runs),
        'skus_with_stock': len(skus_with_store_stock)
    }

    # Filter products to scope
    products = {pid: all_products[pid] for pid in scope_skus if pid in all_products}
    total_skus = len(products)
    max_woc = weights.get('MAX_WOC', 8.0)

    # Get latest stock via operational stock helper
    op_store_stock_data = get_store_operational_stock_bulk(store_ids=list(stores.keys()))

    store_stock = {}
    for (sid, pid), qty in op_store_stock_data.items():
        if sid not in store_stock:
            store_stock[sid] = {}
        store_stock[sid][pid] = qty

    # Use analysis_end (already set above) for sales window
    cutoff_week = analysis_end - timedelta(weeks=time_window)
    cutoff_week = cutoff_week - timedelta(days=cutoff_week.weekday())

    current_app.logger.info(f"Store Health using SalesWeeklyAgg from {cutoff_week} to {analysis_end}")

    sales_base_query = db.session.query(
        SalesWeeklyAgg.store_id,
        SalesWeeklyAgg.product_id,
        db.func.sum(SalesWeeklyAgg.units).label('total_units')
    ).filter(
        SalesWeeklyAgg.week_start >= cutoff_week
    )
    if category_filter:
        sales_base_query = sales_base_query.filter(SalesWeeklyAgg.category == category_filter)

    sales_query = sales_base_query.group_by(
        SalesWeeklyAgg.store_id,
        SalesWeeklyAgg.product_id
    ).all()

    sales_rate = {}
    store_total_sales = {}
    active_product_ids = set()
    for row in sales_query:
        weekly_rate = row.total_units / time_window if time_window > 0 else 0
        active_product_ids.add(row.product_id)
        if row.store_id not in sales_rate:
            sales_rate[row.store_id] = {}
            store_total_sales[row.store_id] = 0
        sales_rate[row.store_id][row.product_id] = weekly_rate
        store_total_sales[row.store_id] += weekly_rate

    if active_only and active_product_ids:
        products = {pid: p for pid, p in products.items() if pid in active_product_ids}
        total_skus = len(products)

    redistribution_count = {}
    try:
        transfers = SlowStockSuggestion.query.all()
        for t in transfers:
            if t.to_store_id not in redistribution_count:
                redistribution_count[t.to_store_id] = set()
            redistribution_count[t.to_store_id].add(t.product_id)
    except Exception:
        pass

    max_sales = max(store_total_sales.values()) if store_total_sales else 0
    has_sales_data = max_sales > 0

    store_results = []

    for sid, store in stores.items():
        stock_data = store_stock.get(sid, {})
        store_sales = sales_rate.get(sid, {})

        total_demand = 0
        covered_demand = 0
        break_demand = 0
        overstock_demand = 0
        no_movement_stock = 0
        total_stock_value = 0

        break_skus = []
        overstock_skus = []
        no_movement_skus = []

        for pid in products.keys():
            demand = store_sales.get(pid, 0)
            stock = stock_data.get(pid, 0)
            product = products[pid]
            total_demand += demand
            total_stock_value += stock

            if demand > 0:
                woc = stock / demand if stock > 0 else 0
                coverage = min(woc / target_woc, 1.0) if target_woc > 0 else (1 if stock > 0 else 0)
                covered_demand += demand * coverage

                if stock == 0:
                    break_demand += demand
                    break_skus.append({
                        'product_id': pid,
                        'sku': product.sku,
                        'name': product.name[:40],
                        'category': product.category,
                        'demand_weekly': round(demand, 2),
                        'stock': 0
                    })
                elif woc > max_woc:
                    overstock_demand += demand
                    overstock_skus.append({
                        'product_id': pid,
                        'sku': product.sku,
                        'name': product.name[:40],
                        'category': product.category,
                        'stock': stock,
                        'woc': round(woc, 1),
                        'demand_weekly': round(demand, 2)
                    })
            elif stock > 0:
                no_movement_stock += stock
                no_movement_skus.append({
                    'product_id': pid,
                    'sku': product.sku,
                    'name': product.name[:40],
                    'category': product.category,
                    'stock': stock,
                    'demand_weekly': 0
                })

        fill_rate = (covered_demand / total_demand * 100) if total_demand > 0 else 100
        break_rate = (break_demand / total_demand * 100) if total_demand > 0 else 0
        overstock_rate = (overstock_demand / total_demand * 100) if total_demand > 0 else 0
        no_movement_rate = (no_movement_stock / total_stock_value * 100) if total_stock_value > 0 else 0

        avg_weekly_sales = store_total_sales.get(sid, 0)
        velocity_score = min((avg_weekly_sales / max_sales * 100), 100) if max_sales > 0 else 0

        redist_skus = len(redistribution_count.get(sid, set()))

        w_fill = weights.get('FILL_RATE', 0.30)
        w_stockout = weights.get('STOCKOUT_RATE', 0.30)
        w_overstock = weights.get('OVERSTOCK_RATE', 0.20)
        w_velocity = weights.get('SALES_VELOCITY', 0.20)
        weights_sum = w_fill + w_stockout + w_overstock + w_velocity or 1.0

        health_score = (
            w_fill * fill_rate
            + w_stockout * (100 - break_rate)
            + w_overstock * (100 - overstock_rate)
            + w_velocity * velocity_score
        ) / weights_sum
        health_score = max(0, min(100, round(health_score, 1)))

        no_history = (total_demand == 0 and total_stock_value == 0)
        if no_history:
            status = 'NO_DATA'
            health_score = None
            fill_rate = 0
        elif health_score >= 70:
            status = 'HEALTHY'
        elif health_score >= 45:
            status = 'WARNING'
        else:
            status = 'CRITICAL'

        break_skus.sort(key=lambda x: x['demand_weekly'], reverse=True)
        overstock_skus.sort(key=lambda x: x['woc'], reverse=True)
        no_movement_skus.sort(key=lambda x: x['stock'], reverse=True)

        suggestions = []
        if break_rate > 10 or len(break_skus) >= 3:
            action_params = f'dest_store={store.name}'
            if category_filter:
                action_params += f'&category={category_filter}'
            action_params += '&mode=auto'
            suggestions.append({
                'type': 'REPLENISH',
                'priority': 1,
                'title': 'Reabastecer / Distribuir',
                'description': f'{len(break_skus)} SKUs sin stock con demanda activa',
                'skus': break_skus[:5],
                'action_url': f'/rebalancing?{action_params}'
            })
        if overstock_rate > 15 or len(overstock_skus) >= 5:
            action_params = f'from_store={store.name}'
            if category_filter:
                action_params += f'&category={category_filter}'
            action_params += '&mode=auto'
            suggestions.append({
                'type': 'REDISTRIBUTE',
                'priority': 2,
                'title': 'Redistribuir (tienda donante)',
                'description': f'{len(overstock_skus)} SKUs con sobrestock',
                'skus': overstock_skus[:5],
                'action_url': f'/rebalancing?{action_params}'
            })
        if no_movement_rate > 20 or len(no_movement_skus) >= 10:
            action_params = f'store={store.name}'
            if category_filter:
                action_params += f'&category={category_filter}'
            action_params += '&flag=no_movement'
            suggestions.append({
                'type': 'SLOW_STOCK',
                'priority': 3,
                'title': 'Revisar stock sin movimiento',
                'description': f'{len(no_movement_skus)} SKUs con stock pero sin ventas',
                'skus': no_movement_skus[:10],
                'action_url': f'/slow_stock?{action_params}'
            })

        suggestions.sort(key=lambda x: x['priority'])

        store_results.append({
            'store_id': sid,
            'store_name': store.name,
            'health_score': health_score,
            'status': status,
            'fill_rate': round(fill_rate, 1),
            'break_rate': round(break_rate, 1),
            'stockout_rate': round(break_rate, 1),
            'overstock_rate': round(overstock_rate, 1),
            'no_movement_rate': round(no_movement_rate, 1),
            'avg_weekly_sales': round(avg_weekly_sales, 1),
            'velocity_score': round(velocity_score, 1),
            'redist_dependency': redist_skus,
            'break_skus': break_skus[:10],
            'overstock_skus': overstock_skus[:10],
            'no_movement_skus': no_movement_skus[:10],
            'suggestions': suggestions[:3],
            'total_demand': round(total_demand, 1),
            'break_count': len(break_skus),
            'overstock_count': len(overstock_skus),
            'no_movement_count': len(no_movement_skus)
        })

    store_results.sort(key=lambda x: (-1 if x['health_score'] is None else x['health_score']), reverse=True)

    scored_stores = [s for s in store_results if s['health_score'] is not None]
    no_data_count = len(store_results) - len(scored_stores)

    healthy_count = sum(1 for s in store_results if s['status'] == 'HEALTHY')
    warning_count = sum(1 for s in store_results if s['status'] == 'WARNING')
    critical_count = sum(1 for s in store_results if s['status'] == 'CRITICAL')
    avg_score = round(sum(s['health_score'] for s in scored_stores) / len(scored_stores), 1) if scored_stores else 0

    avg_fill = round(sum(s['fill_rate'] for s in scored_stores) / len(scored_stores), 1) if scored_stores else 0
    avg_break = round(sum(s['break_rate'] for s in scored_stores) / len(scored_stores), 1) if scored_stores else 0

    return {
        'stores': store_results,
        'summary': {
            'total_stores': len(store_results),
            'healthy_count': healthy_count,
            'warning_count': warning_count,
            'critical_count': critical_count,
            'no_data_count': no_data_count,
            'healthy_pct': round(healthy_count / len(scored_stores) * 100, 1) if scored_stores else 0,
            'warning_pct': round(warning_count / len(scored_stores) * 100, 1) if scored_stores else 0,
            'critical_pct': round(critical_count / len(scored_stores) * 100, 1) if scored_stores else 0,
            'avg_score': avg_score,
            'avg_fill_rate': avg_fill,
            'avg_break_rate': avg_break,
            'has_sales_data': has_sales_data
        },
        'weights': weights,
        'scope_info': scope_info,
        'category_filter': category_filter,
        'time_window': time_window
    }


# =============================================================================
# Routes — Slow Stock
# =============================================================================

@bp.route('/slow_stock', methods=['GET', 'POST'])
@login_required
@require_permission('slow_stock:view')
def slow_stock():
    """Slow Stock & Smart Reallocation module."""
    products = Product.query.order_by(Product.sku).all()
    stores = Store.query.order_by(Store.name).all()

    # Get latest run
    latest_run = SlowStockRun.query.order_by(SlowStockRun.created_at.desc()).first()

    results = None
    run_info = None

    if request.method == 'POST' and current_user.has_permission('slow_stock:run'):
        # Get parameters from form
        params = SLOW_STOCK_PARAMS.copy()
        try:
            params['HISTORY_WINDOW_WEEKS'] = int(request.form.get('history_window_weeks', 12))
            params['RECENT_WINDOW_WEEKS'] = int(request.form.get('recent_window_weeks', 4))
            params['DEAD_DAYS_STORE'] = int(request.form.get('dead_days_store', 60))
            params['DEAD_DAYS_GLOBAL'] = int(request.form.get('dead_days_global', 90))
            params['DEAD_PURCHASE_DAYS'] = int(request.form.get('dead_purchase_days', 120))
            params['SLOW_MIN_DAYS_STORE'] = int(request.form.get('slow_min_days_store', 21))
            params['SLOW_RATE_THRESHOLD'] = float(request.form.get('slow_rate_threshold', 0.3))
            params['MIN_WOC'] = float(request.form.get('min_woc', 1.5))
            params['MAX_WOC'] = float(request.form.get('max_woc', 6.0))
            params['RECEIVER_MIN_RATE'] = float(request.form.get('receiver_min_rate', 0.5))
            params['TARGET_RECEIVER_WOC'] = float(request.form.get('target_receiver_woc', 2.5))
        except ValueError:
            flash('Parámetros inválidos.', 'warning')
            return redirect(url_for('inventory.slow_stock'))

        # Run analysis
        results = compute_slow_stock_analysis(params)

        if 'error' in results:
            flash(results['error'], 'warning')
            return redirect(url_for('inventory.slow_stock'))

        # Save run
        run_id = str(uuid.uuid4())
        new_run = SlowStockRun(
            run_id=run_id,
            created_by_user_id=current_user.id,
            params_json=json.dumps(params),
            dead_store_count=len([r for r in results['store_analysis'] if r['status'] == 'DEAD_STORE']),
            slow_store_count=len([r for r in results['store_analysis'] if r['status'] == 'SLOW_STORE']),
            transfer_count=len(results['transfers']),
            dead_cd_count=len(results['cd_analysis'])
        )
        db.session.add(new_run)

        # Save suggestions
        for t in results['transfers']:
            sug = SlowStockSuggestion(
                run_id=run_id,
                product_id=t['product_id'],
                from_store_id=t['from_store_id'],
                to_store_id=t['to_store_id'],
                qty=t['qty'],
                donor_status=t['donor_status'],
                receiver_sales_rate=t['receiver_sales_rate'],
                receiver_woc=t['receiver_woc'],
                reason=t['reason']
            )
            db.session.add(sug)

        db.session.commit()

        log_audit(
            action='slow_stock.run',
            status='success',
            message=f'Analysis completed: {new_run.dead_store_count} dead, {new_run.slow_store_count} slow, {new_run.transfer_count} transfers',
            run_id=run_id,
            metadata=params
        )

        run_info = {
            'run_id': run_id,
            'created_at': new_run.created_at,
            'params': params
        }

        flash(f'Análisis completado. {new_run.dead_store_count} muerto(s), {new_run.slow_store_count} lento(s), {new_run.transfer_count} transferencia(s).', 'success')

    elif latest_run:
        # Load latest run results
        params = latest_run.get_params() or SLOW_STOCK_PARAMS.copy()
        results = compute_slow_stock_analysis(params)
        run_info = {
            'run_id': latest_run.run_id,
            'created_at': latest_run.created_at,
            'params': params
        }

    # Filter parameters
    sku_search = request.args.get('sku_search', '').strip()
    store_filter = request.args.get('store_filter', '').strip()
    status_filter = request.args.get('status_filter', '').strip()
    flagged_only = request.args.get('flagged', '').strip() == '1'
    category_filter = request.args.get('category', '').strip()

    # Pagination parameters
    page_size = request.args.get('page_size', 10, type=int)
    if page_size not in (10, 25, 50):
        page_size = 10
    slow_page = request.args.get('slow_page', 1, type=int)
    sug_page = request.args.get('sug_page', 1, type=int)
    cd_page = request.args.get('cd_page', 1, type=int)
    global_page = request.args.get('global_page', 1, type=int)

    # Paginate results with filters
    slow_pag = None
    sug_pag = None
    cd_pag = None
    global_pag = None

    # Build flagged product lookup if flagged filter is active
    flagged_product_ids = set()
    if flagged_only:
        flagged_prods = Product.query.filter(Product.eligible_for_distribution == False).all()
        flagged_product_ids = {p.id for p in flagged_prods}

    # Build category product lookup if category filter is active
    category_product_ids = set()
    if category_filter:
        cat_prods = Product.query.filter(Product.category == category_filter).all()
        category_product_ids = {p.id for p in cat_prods}

    if results:
        # Apply filters to store analysis
        store_data = results.get('store_analysis', [])
        if sku_search:
            store_data = [r for r in store_data if sku_search.lower() in r['sku'].lower() or sku_search.lower() in r['product_name'].lower()]
        if store_filter:
            store_data = [r for r in store_data if r['store'] == store_filter]
        if status_filter:
            store_data = [r for r in store_data if r['status'] == status_filter]
        if flagged_only:
            store_data = [r for r in store_data if r.get('product_id') in flagged_product_ids]
        if category_filter:
            store_data = [r for r in store_data if r.get('product_id') in category_product_ids]

        slow_pag = paginate_list(store_data, slow_page, page_size)
        sug_pag = paginate_list(results.get('transfers', []), sug_page, page_size)
        cd_pag = paginate_list(results.get('cd_analysis', []), cd_page, page_size)

        # Apply filters to global analysis
        global_data = results.get('global_analysis', [])
        if sku_search:
            global_data = [r for r in global_data if sku_search.lower() in r['sku'].lower() or sku_search.lower() in r['product_name'].lower()]
        if status_filter:
            # Normalize filter values: DEAD_STORE/DEAD_CD -> DEAD, SLOW_STORE -> SLOW
            global_status_map = {'DEAD_STORE': 'DEAD', 'DEAD_CD': 'DEAD', 'SLOW_STORE': 'SLOW', 'HEALTHY': 'HEALTHY', 'DEAD': 'DEAD', 'SLOW': 'SLOW'}
            normalized_status = global_status_map.get(status_filter, status_filter)
            global_data = [r for r in global_data if r['status'] == normalized_status]
        if flagged_only:
            global_data = [r for r in global_data if r.get('product_id') in flagged_product_ids]
        if category_filter:
            global_data = [r for r in global_data if r.get('product_id') in category_product_ids]

        global_pag = paginate_list(global_data, global_page, page_size)

    # Get flagged products for display
    flagged_products = Product.query.filter(Product.eligible_for_distribution == False).order_by(Product.sku).all()

    # Get distinct categories for filter dropdown (using SQL distinct for performance)
    categories_query = db.session.query(Product.category).filter(
        Product.category.isnot(None),
        Product.category != ''
    ).distinct().order_by(Product.category).all()
    categories = [c[0] for c in categories_query]

    return render_template('slow_stock.html',
                           products=products,
                           stores=stores,
                           results=results,
                           run_info=run_info,
                           default_params=SLOW_STOCK_PARAMS,
                           slow_pag=slow_pag,
                           sug_pag=sug_pag,
                           cd_pag=cd_pag,
                           global_pag=global_pag,
                           slow_page=slow_page,
                           sug_page=sug_page,
                           cd_page=cd_page,
                           global_page=global_page,
                           sku_search=sku_search,
                           store_filter=store_filter,
                           status_filter=status_filter,
                           flagged_only=flagged_only,
                           category_filter=category_filter,
                           flagged_products=flagged_products,
                           categories=categories,
                           page_size=page_size)


@bp.route('/slow_stock/upload_lifecycle', methods=['POST'])
@login_required
@require_permission('slow_stock:run')
def upload_lifecycle():
    """Upload lifecycle data (last purchase/sale dates)."""
    if 'file' not in request.files:
        flash('No se seleccionó archivo.', 'warning')
        return redirect(url_for('inventory.slow_stock'))

    file = request.files['file']
    if file.filename == '':
        flash('No se seleccionó archivo.', 'warning')
        return redirect(url_for('inventory.slow_stock'))

    upload_type = request.form.get('upload_type', 'global')  # 'global' or 'store'

    try:
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file, dtype={'sku': str})
        else:
            df = pd.read_excel(file, dtype={'sku': str})

        df.columns = [c.strip().lower() for c in df.columns]

        if 'sku' not in df.columns:
            flash('El archivo debe contener la columna "sku".', 'warning')
            return redirect(url_for('inventory.slow_stock'))

        # Build product lookup
        products = {p.sku: p.id for p in Product.query.all()}
        stores_lookup = {s.name: s.id for s in Store.query.all()}

        updated = 0

        if upload_type == 'global':
            # Global lifecycle: sku, last_purchase_date, last_sale_date_global
            for _, row in df.iterrows():
                sku = str(row['sku']).strip()
                if sku not in products:
                    continue

                pid = products[sku]

                lc = SkuLifecycle.query.filter_by(product_id=pid).first()
                if not lc:
                    lc = SkuLifecycle(product_id=pid)
                    db.session.add(lc)

                if 'last_purchase_date' in df.columns and pd.notna(row['last_purchase_date']):
                    lc.last_purchase_date = pd.to_datetime(row['last_purchase_date']).date()
                if 'last_sale_date_global' in df.columns and pd.notna(row['last_sale_date_global']):
                    lc.last_sale_date_global = pd.to_datetime(row['last_sale_date_global']).date()

                updated += 1

        else:
            # Store-level: sku, store, last_sale_date_store
            if 'store' not in df.columns:
                flash('El archivo debe contener la columna "store".', 'warning')
                return redirect(url_for('inventory.slow_stock'))

            for _, row in df.iterrows():
                sku = str(row['sku']).strip()
                store_name = str(row['store']).strip()

                if sku not in products or store_name not in stores_lookup:
                    continue

                pid = products[sku]
                sid = stores_lookup[store_name]

                lcs = SkuStoreLifecycle.query.filter_by(product_id=pid, store_id=sid).first()
                if not lcs:
                    lcs = SkuStoreLifecycle(product_id=pid, store_id=sid)
                    db.session.add(lcs)

                if 'last_sale_date_store' in df.columns and pd.notna(row['last_sale_date_store']):
                    lcs.last_sale_date_store = pd.to_datetime(row['last_sale_date_store']).date()

                updated += 1

        db.session.commit()

        log_audit(
            action='slow_stock.lifecycle_upload',
            status='success',
            message=f'Uploaded {upload_type} lifecycle data: {updated} records',
            metadata={'upload_type': upload_type, 'records': updated}
        )

        flash(f'Datos de ciclo de vida cargados: {updated} registros.', 'success')

    except Exception as e:
        db.session.rollback()
        flash(f'Error al procesar archivo: {str(e)}', 'danger')
        log_audit(
            action='slow_stock.lifecycle_upload',
            status='fail',
            message=str(e)
        )

    return redirect(url_for('inventory.slow_stock'))


@bp.route('/export_slow_stock/<export_type>')
@login_required
@require_permission('slow_stock:view')
def export_slow_stock(export_type):
    """Export slow stock analysis results using the same params as the view."""
    params = SLOW_STOCK_PARAMS.copy()
    try:
        params['HISTORY_WINDOW_WEEKS'] = int(request.args.get('history_window_weeks', params['HISTORY_WINDOW_WEEKS']))
        params['RECENT_WINDOW_WEEKS'] = int(request.args.get('recent_window_weeks', params['RECENT_WINDOW_WEEKS']))
        params['DEAD_DAYS_STORE'] = int(request.args.get('dead_days_store', params['DEAD_DAYS_STORE']))
        params['DEAD_DAYS_GLOBAL'] = int(request.args.get('dead_days_global', params['DEAD_DAYS_GLOBAL']))
        params['DEAD_PURCHASE_DAYS'] = int(request.args.get('dead_purchase_days', params['DEAD_PURCHASE_DAYS']))
        params['SLOW_MIN_DAYS_STORE'] = int(request.args.get('slow_min_days_store', params['SLOW_MIN_DAYS_STORE']))
        params['SLOW_RATE_THRESHOLD'] = float(request.args.get('slow_rate_threshold', params['SLOW_RATE_THRESHOLD']))
        params['MIN_WOC'] = float(request.args.get('min_woc', params['MIN_WOC']))
        params['MAX_WOC'] = float(request.args.get('max_woc', params['MAX_WOC']))
        params['RECEIVER_MIN_RATE'] = float(request.args.get('receiver_min_rate', params['RECEIVER_MIN_RATE']))
        params['TARGET_RECEIVER_WOC'] = float(request.args.get('target_receiver_woc', params['TARGET_RECEIVER_WOC']))
    except (ValueError, TypeError):
        pass
    results = compute_slow_stock_analysis(params)

    if 'error' in results:
        flash(results['error'], 'warning')
        return redirect(url_for('inventory.slow_stock'))

    if export_type == 'store':
        data = results['store_analysis']
        filename = f'stock_lento_tiendas_{date.today().isoformat()}.xlsx'
        sheet_name = 'Stock Lento Tiendas'
    elif export_type == 'transfers':
        data = results['transfers']
        filename = f'sugerencias_transferencia_{date.today().isoformat()}.xlsx'
        sheet_name = 'Transferencias'
    elif export_type == 'cd':
        data = results['cd_analysis']
        filename = f'stock_muerto_cd_{date.today().isoformat()}.xlsx'
        sheet_name = 'Stock CD'
    else:
        flash('Tipo de exportación no válido.', 'warning')
        return redirect(url_for('inventory.slow_stock'))

    # Remove internal IDs from export
    export_data = []
    for row in data:
        clean_row = {k: v for k, v in row.items() if not k.endswith('_id')}
        export_data.append(clean_row)

    df = pd.DataFrame(export_data)

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    output.seek(0)

    log_audit(
        action='slow_stock.export',
        status='success',
        message=f'Exported {export_type}: {len(data)} rows',
        metadata={'export_type': export_type, 'rows': len(data)}
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


@bp.route('/slow_stock/flag', methods=['POST'])
@login_required
@require_permission('slow_stock:run')
def flag_slow_stock():
    """Flag a product as managed by Slow Stock (exclude from distribution)."""
    sku = request.form.get('sku', '').strip()
    product_id = request.form.get('product_id')

    # Find product
    product = None
    if product_id:
        product = db.session.get(Product, int(product_id))
    elif sku:
        product = Product.query.filter_by(sku=sku).first()

    if not product:
        flash('Producto no encontrado.', 'warning')
        return redirect(request.referrer or url_for('inventory.slow_stock'))

    # Store previous state for audit
    prev_eligible = product.eligible_for_distribution

    # Compute risk score
    risk_score, risk_reason = compute_risk_score(product.id)

    # Update product
    product.eligible_for_distribution = False
    product.risk_score = risk_score
    product.risk_reason = risk_reason

    try:
        db.session.commit()

        log_audit(
            action='slow_stock.flag',
            status='success',
            message=f'SKU {product.sku} flagged for slow stock management',
            entity_type='Product',
            entity_id=product.id,
            metadata={
                'sku': product.sku,
                'risk_score': risk_score,
                'risk_reason': risk_reason,
                'prev_eligible_for_distribution': prev_eligible,
                'new_eligible_for_distribution': False
            }
        )

        flash(f'SKU {product.sku} marcado para gestión de stock lento (Riesgo: {risk_score}).', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al marcar producto: {str(e)}', 'danger')
        log_audit(
            action='slow_stock.flag',
            status='fail',
            message=str(e),
            entity_type='Product',
            entity_id=product.id
        )

    return redirect(request.referrer or url_for('inventory.slow_stock'))


@bp.route('/slow_stock/flag_bulk', methods=['POST'])
@login_required
@require_permission('slow_stock:run')
def flag_slow_stock_bulk():
    """Bulk flag products as managed by Slow Stock."""
    skus = request.form.getlist('skus')
    product_ids_raw = request.form.get('product_ids', '')

    # Parse comma-separated product IDs
    product_ids = []
    if product_ids_raw:
        product_ids = [pid.strip() for pid in product_ids_raw.split(',') if pid.strip()]

    # Collect products
    products = []
    if product_ids:
        for pid in product_ids:
            try:
                p = db.session.get(Product, int(pid))
                if p:
                    products.append(p)
            except (ValueError, TypeError):
                continue
    elif skus:
        for sku in skus:
            p = Product.query.filter_by(sku=sku.strip()).first()
            if p:
                products.append(p)

    if not products:
        flash('No se encontraron productos para marcar.', 'warning')
        return redirect(request.referrer or url_for('inventory.slow_stock'))

    flagged = 0
    for product in products:
        prev_eligible = product.eligible_for_distribution
        risk_score, risk_reason = compute_risk_score(product.id)

        product.eligible_for_distribution = False
        product.risk_score = risk_score
        product.risk_reason = risk_reason
        flagged += 1

    try:
        db.session.commit()

        log_audit(
            action='slow_stock.flag_bulk',
            status='success',
            message=f'Bulk flagged {flagged} products for slow stock management',
            metadata={
                'count': flagged,
                'skus': [p.sku for p in products]
            }
        )

        flash(f'{flagged} SKUs marcados para gestión de stock lento.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al marcar productos: {str(e)}', 'danger')
        log_audit(
            action='slow_stock.flag_bulk',
            status='fail',
            message=str(e)
        )

    return_url = request.form.get('return_url')
    return redirect(return_url or request.referrer or url_for('inventory.slow_stock'))


@bp.route('/slow_stock/unflag', methods=['POST'])
@login_required
@require_permission('slow_stock:run')
def unflag_slow_stock():
    """Unflag a product (re-enable for distribution)."""
    sku = request.form.get('sku', '').strip()
    product_id = request.form.get('product_id')

    product = None
    if product_id:
        product = db.session.get(Product, int(product_id))
    elif sku:
        product = Product.query.filter_by(sku=sku).first()

    if not product:
        flash('Producto no encontrado.', 'warning')
        return redirect(request.referrer or url_for('inventory.slow_stock'))

    prev_eligible = product.eligible_for_distribution
    prev_score = product.risk_score

    product.eligible_for_distribution = True
    product.risk_score = None
    product.risk_reason = None

    try:
        db.session.commit()

        log_audit(
            action='slow_stock.unflag',
            status='success',
            message=f'SKU {product.sku} unflagged from slow stock management',
            entity_type='Product',
            entity_id=product.id,
            metadata={
                'sku': product.sku,
                'prev_risk_score': prev_score,
                'prev_eligible_for_distribution': prev_eligible
            }
        )

        flash(f'SKU {product.sku} rehabilitado para distribución.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al rehabilitar producto: {str(e)}', 'danger')

    return redirect(request.referrer or url_for('inventory.slow_stock'))


# =============================================================================
# Routes — Store Health
# =============================================================================

@bp.route('/store_health')
@login_required
@require_permission('store_health:view')
def store_health():
    """Store Health Index diagnostic module with category-aware analysis."""
    weights = STORE_HEALTH_WEIGHTS.copy()

    category_filter = request.args.get('category', '').strip() or None
    time_window = request.args.get('window', 8, type=int)
    if time_window not in (4, 8, 12, 26):
        time_window = 8
    active_only = request.args.get('active', '1') != '0'

    categories = get_category_list()

    w_fill = request.args.get('w_fill', type=float)
    w_stockout = request.args.get('w_stockout', type=float)
    w_overstock = request.args.get('w_overstock', type=float)
    w_velocity = request.args.get('w_velocity', type=float)

    if w_fill is not None:
        weights['FILL_RATE'] = w_fill / 100
    if w_stockout is not None:
        weights['STOCKOUT_RATE'] = w_stockout / 100
    if w_overstock is not None:
        weights['OVERSTOCK_RATE'] = w_overstock / 100
    if w_velocity is not None:
        weights['SALES_VELOCITY'] = w_velocity / 100

    sku_scope = request.args.get('scope', 'core')
    if sku_scope not in ('core', 'runs', 'full'):
        sku_scope = 'core'

    store_filter = request.args.get('store', '').strip() or None

    results = compute_store_health_index(
        weights=weights,
        sku_scope=sku_scope,
        category_filter=category_filter,
        time_window=time_window,
        active_only=active_only
    )

    sort_by = request.args.get('sort', 'score')
    sort_order = request.args.get('order', 'asc')

    stores_data = results.get('stores', [])

    if store_filter:
        stores_data = [s for s in stores_data if s['store_name'] == store_filter]

    if sort_by == 'name':
        stores_data.sort(key=lambda x: x['store_name'], reverse=(sort_order == 'desc'))
    elif sort_by == 'fill':
        stores_data.sort(key=lambda x: x['fill_rate'], reverse=(sort_order == 'desc'))
    elif sort_by == 'break':
        stores_data.sort(key=lambda x: x['break_rate'], reverse=(sort_order == 'desc'))
    elif sort_by == 'stockout':
        stores_data.sort(key=lambda x: x['stockout_rate'], reverse=(sort_order == 'desc'))
    else:
        stores_data.sort(key=lambda x: (-1 if x['health_score'] is None else x['health_score']), reverse=(sort_order == 'desc'))

    page = request.args.get('page', 1, type=int)
    pag = paginate_list(stores_data, page, 10)

    all_stores = Store.query.order_by(Store.name.asc()).all()

    return render_template('store_health.html',
                           results=results,
                           pag=pag,
                           page=page,
                           sort_by=sort_by,
                           sort_order=sort_order,
                           weights=weights,
                           default_weights=STORE_HEALTH_WEIGHTS,
                           sku_scope=sku_scope,
                           category_filter=category_filter,
                           categories=categories,
                           time_window=time_window,
                           active_only=active_only,
                           store_filter=store_filter,
                           all_stores=all_stores)


@bp.route('/export_store_health')
@login_required
@require_permission('store_health:view')
def export_store_health():
    """Export store health index results."""
    sku_scope = request.args.get('scope', 'core')
    if sku_scope not in ('core', 'runs', 'full'):
        sku_scope = 'core'

    results = compute_store_health_index(sku_scope=sku_scope)

    if 'error' in results:
        flash(results['error'], 'warning')
        return redirect(url_for('inventory.store_health'))

    export_data = []
    for row in results['stores']:
        export_data.append({
            'Tienda': row['store_name'],
            'Puntaje Salud': row['health_score'],
            'Estado': row['status'],
            'Fill Rate (%)': row['fill_rate'],
            'Quiebres (%)': row['stockout_rate'],
            'Sobrestock (%)': row['overstock_rate'],
            'Venta Sem': row['avg_weekly_sales'],
            'SKUs Redistribuidos': row['redist_dependency'],
            'Alertas': row.get('alerts', '')
        })

    df = pd.DataFrame(export_data)

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Índice Salud Tiendas')
    output.seek(0)

    log_audit(
        action='store_health.export',
        status='success',
        message=f'Exported store health index: {len(export_data)} stores',
        metadata={'stores': len(export_data)}
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=f'indice_salud_tiendas_{date.today().isoformat()}.xlsx',
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


# =============================================================================
# Routes — Alerts
# =============================================================================

@bp.route('/alerts')
@login_required
@require_permission('alerts:view')
def alerts_page():
    """Alerts module - dynamic alerts based on stock and sales velocity.
    Supports multi-value filters via comma-separated query params:
      severity=HIGH,MEDIUM
      type=PROJECTED_STOCKOUT,OVERSTOCK
    """
    severity_param = request.args.get('severity', '').strip()
    type_param = request.args.get('type', '').strip()
    store_filter = request.args.get('store', '').strip()
    sku_filter = request.args.get('sku', '').strip().lower()
    category_filter = request.args.get('category', '').strip()

    selected_severities = [s.strip().upper() for s in severity_param.split(',') if s.strip()]
    selected_types = [t.strip().upper() for t in type_param.split(',') if t.strip()]

    page = request.args.get('page', 1, type=int)
    per_page = 10

    stores = Store.query.order_by(Store.name).all()
    categories = db.session.query(Product.category).filter(
        Product.category.isnot(None)
    ).distinct().order_by(Product.category).all()
    categories = [c[0] for c in categories if c[0]]

    _now = _time.time()
    if _alerts_cache['data'] is None or (_now - _alerts_cache['time']) >= ALERTS_CACHE_TTL:
        try:
            _alerts_cache['data'] = compute_alerts()
            _alerts_cache['time'] = _now
        except Exception:
            _alerts_cache['data'] = []
            _alerts_cache['time'] = _now
    all_alerts_unfiltered = _alerts_cache['data']

    count_by_severity = {'HIGH': 0, 'MEDIUM': 0, 'LOW': 0}
    count_by_type = {'PROJECTED_STOCKOUT': 0, 'OVERSTOCK': 0, 'SILENT_SKU': 0, 'BROKEN_STOCK': 0}
    for a in all_alerts_unfiltered:
        sev = a.get('severity', '')
        typ = a.get('type', '')
        if sev in count_by_severity:
            count_by_severity[sev] += 1
        if typ in count_by_type:
            count_by_type[typ] += 1

    all_alerts = all_alerts_unfiltered
    if selected_severities:
        all_alerts = [a for a in all_alerts if a['severity'] in selected_severities]
    if selected_types:
        all_alerts = [a for a in all_alerts if a['type'] in selected_types]
    if store_filter:
        all_alerts = [a for a in all_alerts if a['location'] == store_filter]
    if sku_filter:
        all_alerts = [a for a in all_alerts if sku_filter in a['sku'].lower() or sku_filter in a['product_name'].lower()]
    if category_filter:
        all_alerts = [a for a in all_alerts if a.get('category', '') == category_filter]

    total = len(all_alerts)
    start = (page - 1) * per_page
    end = start + per_page
    alerts = all_alerts[start:end]

    total_pages = (total + per_page - 1) // per_page if total > 0 else 1

    kpi_high = sum(1 for a in all_alerts if a['severity'] == 'HIGH')
    kpi_medium = sum(1 for a in all_alerts if a['severity'] == 'MEDIUM')
    kpi_low = sum(1 for a in all_alerts if a['severity'] == 'LOW')
    kpi_stockout = sum(1 for a in all_alerts if a['type'] == 'PROJECTED_STOCKOUT')
    kpi_overstock = sum(1 for a in all_alerts if a['type'] == 'OVERSTOCK')
    kpi_silent = sum(1 for a in all_alerts if a['type'] == 'SILENT_SKU')
    kpi_broken = sum(1 for a in all_alerts if a['type'] == 'BROKEN_STOCK')

    return render_template(
        'alerts.html',
        alerts=alerts,
        stores=stores,
        categories=categories,
        selected_severities=selected_severities,
        selected_types=selected_types,
        store_filter=store_filter,
        sku_filter=sku_filter,
        category_filter=category_filter,
        page=page,
        total_pages=total_pages,
        total=total,
        kpi_high=kpi_high,
        kpi_medium=kpi_medium,
        kpi_low=kpi_low,
        kpi_stockout=kpi_stockout,
        kpi_overstock=kpi_overstock,
        kpi_silent=kpi_silent,
        kpi_broken=kpi_broken,
        count_by_severity=count_by_severity,
        count_by_type=count_by_type
    )


# =============================================================================
# Routes — Purchase Projection
# =============================================================================

@bp.route('/purchase_projection', methods=['GET', 'POST'])
@login_required
@require_permission('forecast_v2:view')
def purchase_projection():
    # Parámetros por defecto
    lead_time_w = 2
    safety_pct = 0

    if request.method == 'POST':
        try:
            lead_time_w = max(int(request.form.get('lead_time_w', 2)), 0)
        except Exception:
            lead_time_w = 2
        try:
            safety_pct = max(float(request.form.get('safety_pct', 0)), 0.0)
        except Exception:
            safety_pct = 0.0

    # Última semana objetivo con predicciones
    latest_week = db.session.query(func.max(Prediction.target_period_start)).scalar()
    preview = []
    if not latest_week:
        return render_template('purchase_projection.html',
                               latest_week=None, preview=preview,
                               lead_time_w=lead_time_w, safety_pct=safety_pct)

    # Demanda total por SKU (sumando todas las tiendas) de la última corrida
    preds = (
        db.session.query(Product.id, Product.sku, Product.name, func.sum(Prediction.quantity).label('demand'))
        .join(Product, Prediction.product_id == Product.id)
        .filter(Prediction.target_period_start == latest_week)
        .group_by(Product.id, Product.sku, Product.name)
        .order_by(Product.sku.asc())
        .all()
    )

    # Stock CD operacional (ledger: snapshot + InventoryEvent)
    cd_map = get_cd_operational_stock_bulk(product_ids=[pid for pid, *_ in preds])

    # Cálculo:
    # necesidad = max(demanda * (lead_time + 1) * (1 + safety) - stock_cd, 0)
    result = []
    for pid, sku, name, demand in preds:
        demand = int(demand or 0)
        stock_cd = int(cd_map.get(pid, 0))
        mult = (lead_time_w + 1)  # demanda de horizonte: esta semana + LT semanas
        safety_factor = 1.0 + (safety_pct / 100.0)
        need = max(int(round(demand * mult * safety_factor)) - stock_cd, 0)

        result.append({
            "product_id": pid,
            "SKU": str(sku),
            "Producto": name,
            "Demanda base (últ. dist.)": demand,
            "Stock CD hoy": stock_cd,
            "Lead time (sem)": lead_time_w,
            "Colchón (%)": safety_pct,
            "Necesidad Neta": need,
        })

    # Preview top 20 con necesidad > 0
    result_sorted = sorted(result, key=lambda x: x["Necesidad Neta"], reverse=True)
    preview = [r for r in result_sorted if r["Necesidad Neta"] > 0][:20]

    return render_template('purchase_projection.html',
                           latest_week=latest_week,
                           preview=preview,
                           lead_time_w=lead_time_w,
                           safety_pct=safety_pct)


@bp.route('/export_purchase_projection', methods=['POST'])
@login_required
@require_permission('forecast_v2:run')
def export_purchase_projection():
    try:
        lead_time_w = max(int(request.form.get('lead_time_w', 2)), 0)
    except Exception:
        lead_time_w = 2
    try:
        safety_pct = max(float(request.form.get('safety_pct', 0)), 0.0)
    except Exception:
        safety_pct = 0.0

    latest_week = db.session.query(func.max(Prediction.target_period_start)).scalar()
    if not latest_week:
        flash('No hay distribución reciente para proyectar.', 'warning')
        return redirect(url_for('inventory.purchase_projection'))

    preds = (
        db.session.query(Product.id, Product.sku, Product.name, func.sum(Prediction.quantity).label('demand'))
        .join(Product, Prediction.product_id == Product.id)
        .filter(Prediction.target_period_start == latest_week)
        .group_by(Product.id, Product.sku, Product.name)
        .order_by(Product.sku.asc())
        .all()
    )

    latest_cd_date = db.session.query(func.max(StockCD.as_of_date)).scalar()
    cd_map = get_cd_operational_stock_bulk(product_ids=[pid for pid, *_ in preds])

    rows = []
    for pid, sku, name, demand in preds:
        demand = int(demand or 0)
        stock_cd = int(cd_map.get(pid, 0))
        mult = (lead_time_w + 1)
        safety_factor = 1.0 + (safety_pct / 100.0)
        need = max(int(round(demand * mult * safety_factor)) - stock_cd, 0)

        rows.append({
            "SKU": str(sku),
            "Producto": name,
            "Demanda base (últ. dist.)": demand,
            "Stock CD hoy": stock_cd,
            "Lead time (sem)": lead_time_w,
            "Colchón (%)": safety_pct,
            "Necesidad Neta": need,
            "Semana objetivo": latest_week.strftime("%Y-%m-%d"),
            "Fecha stock CD": latest_cd_date.strftime("%Y-%m-%d") if latest_cd_date else "N/A",
        })

    # Excel (SKU como texto)
    output = io.BytesIO()
    df = pd.DataFrame(rows)
    df["SKU"] = df["SKU"].astype(str)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Proyeccion")
        ws = writer.sheets["Proyeccion"]
        for cell in ws["A"]:
            cell.number_format = "@"
    output.seek(0)

    fname = f"proyeccion_compra_{date.today().strftime('%Y%m%d')}.xlsx"
    return send_file(
        output,
        as_attachment=True,
        download_name=fname,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
