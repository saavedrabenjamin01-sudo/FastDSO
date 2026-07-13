"""Blueprint forecast FastDSO — purchase forecast V2, batch, category, exports."""
import io
import json
import logging
import math
import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta

import pandas as pd
from flask import (Blueprint, flash, jsonify, redirect, render_template,
                   request, send_file, url_for)
from flask_login import current_user, login_required
from sqlalchemy import func

from extensions import db
from models import (DistributionRecord, ForecastBatchItem, ForecastBatchRun,
                    Prediction, PredictionRun, Product,
                    SalesWeeklyAgg, Store)
from utils import (get_cd_operational_stock, get_cd_operational_stock_bulk,
                   get_cd_stock_map, log_audit, normalize_sku,
                   get_store_operational_stock, get_store_operational_stock_bulk,
                   require_permission)
from blueprints.inventory import (AlertRecord, compute_alerts,
                                   compute_alerts_normalized,
                                   get_redistribution_candidates,
                                   get_slow_stock_eligible_skus)

bp = Blueprint('forecast', __name__)

forecast_logger = logging.getLogger('forecast_engine')


# =============================================================================
# Lifecycle helpers
# =============================================================================

def classify_sku_lifecycle(sales_30d_map, sales_90d_map, sales_ever_map, product_ids):
    """Classify SKUs: ACTIVE / SLOW / DEAD / NEW based on SalesWeeklyAgg windows."""
    lifecycle = {}
    for pid in product_ids:
        sales_30 = sales_30d_map.get(pid, 0)
        sales_90 = sales_90d_map.get(pid, 0)
        sales_ever = sales_ever_map.get(pid, 0)
        if sales_30 > 0:
            lifecycle[pid] = 'ACTIVE'
        elif sales_90 > 0:
            lifecycle[pid] = 'SLOW'
        elif sales_ever > 0:
            lifecycle[pid] = 'DEAD'
        else:
            lifecycle[pid] = 'NEW'
    return lifecycle


def get_lifecycle_sales_maps(store_id_filter=None):
    """Return (sales_30d_map, sales_90d_map, sales_ever_map) dicts {product_id: units}."""
    today = date.today()
    cutoff_30d = today - timedelta(days=30)
    cutoff_90d = today - timedelta(days=90)

    def _q(extra_filter=None):
        q = db.session.query(
            SalesWeeklyAgg.product_id,
            db.func.sum(SalesWeeklyAgg.units).label('total_units')
        )
        if store_id_filter:
            q = q.filter(SalesWeeklyAgg.store_id == store_id_filter)
        if extra_filter is not None:
            q = q.filter(extra_filter)
        return {r.product_id: int(r.total_units) for r in q.group_by(SalesWeeklyAgg.product_id).all()}

    sales_30d_map = _q(SalesWeeklyAgg.week_start >= cutoff_30d)
    sales_90d_map = _q(
        (SalesWeeklyAgg.week_start >= cutoff_90d) & (SalesWeeklyAgg.week_start < cutoff_30d)
    )
    sales_ever_map = _q()
    return sales_30d_map, sales_90d_map, sales_ever_map


def get_category_avg_demand(category, store_id_filter=None, weeks=4):
    """Average weekly demand per SKU in a category (cold-start fallback)."""
    today = date.today()
    cutoff = today - timedelta(days=weeks * 7)
    q = db.session.query(
        db.func.sum(SalesWeeklyAgg.units).label('total'),
        db.func.count(db.func.distinct(SalesWeeklyAgg.product_id)).label('sku_count')
    ).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.week_start >= cutoff
    )
    if store_id_filter:
        q = q.filter(SalesWeeklyAgg.store_id == store_id_filter)
    result = q.first()
    if result and result.total and result.sku_count > 0:
        return float(result.total) / float(result.sku_count) / float(weeks)
    return 0.0


def estimate_weekly_demand(weekly_units, outlier_cap_multiplier=2.5):
    """
    Media móvil ponderada de unidades semanales, robusta a outliers.
    Pondera semanas más recientes con mayor peso (rampa lineal) y aplica una
    winsorización (cap a `outlier_cap_multiplier` × mediana) para evitar que una
    semana atípica (ej. una promoción puntual) distorsione el pronóstico.
    `weekly_units` debe venir en orden cronológico (más antigua -> más reciente).
    """
    values = [max(0.0, float(u)) for u in weekly_units if u is not None]
    if not values:
        return 0.0
    n = len(values)
    if n == 1:
        return values[0]

    sorted_vals = sorted(values)
    mid = n // 2
    median = sorted_vals[mid] if n % 2 == 1 else (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0

    if median > 0:
        cap = median * outlier_cap_multiplier
        capped_values = [min(v, cap) for v in values]
    else:
        capped_values = values

    weights = list(range(1, n + 1))
    weight_total = sum(weights)
    weighted_sum = sum(v * w for v, w in zip(capped_values, weights))
    return weighted_sum / weight_total if weight_total > 0 else 0.0


# =============================================================================
# Forecast Decision Engine
# =============================================================================

class ForecastDecisionResult:
    __slots__ = ['recommendation', 'reason_code', 'explanation', 'purchase_qty',
                 'risk_level', 'decision_path', 'debug_info']

    def __init__(self, recommendation, reason_code, explanation, purchase_qty=0,
                 risk_level='LOW', decision_path='', debug_info=None):
        self.recommendation = recommendation
        self.reason_code = reason_code
        self.explanation = explanation
        self.purchase_qty = purchase_qty
        self.risk_level = risk_level
        self.decision_path = decision_path
        self.debug_info = debug_info or {}

    def to_dict(self):
        return {
            'recommendation': self.recommendation,
            'reason_code': self.reason_code,
            'explanation': self.explanation,
            'purchase_qty': self.purchase_qty,
            'risk_level': self.risk_level,
            'decision_path': self.decision_path,
            'debug_info': self.debug_info
        }


def forecast_decision_engine(
    sku, avg_weekly_demand, total_stock,
    lead_time_weeks=4.0, safety_pct=0.10, horizon_weeks=8,
    alerts=None, lifecycle_status='ACTIVE', slow_stock_flagged=False,
    has_recent_sales=True, category_demand_fallback=None
):
    """
    Centralized Forecast Decision Pipeline.
    Decision order: Risk Eval → Demand Estimation → Coverage → Business Rules.
    Alert overrides: BREAKAGE(HIGH)→BUY, NO_MOVEMENT(MED/HIGH)→BLOCK, OVERSTOCK(MED/HIGH)→NO_BUY.
    """
    alerts = alerts or []

    def _get_attr(alert, attr, default=None):
        if isinstance(alert, AlertRecord):
            return getattr(alert, attr, default)
        return alert.get(attr, default)

    def _get_type(alert):
        if isinstance(alert, AlertRecord):
            return alert.alert_type
        atype = alert.get('type', '') or alert.get('alert_type', '')
        return {'BROKEN_STOCK': 'BREAKAGE', 'PROJECTED_STOCKOUT': 'PROJECTED_BREAKAGE',
                'SILENT_SKU': 'NO_MOVEMENT'}.get(atype, atype)

    alert_types = [_get_type(a) for a in alerts]
    debug_info = {
        'sku': sku, 'input_demand': avg_weekly_demand, 'total_stock': total_stock,
        'lifecycle': lifecycle_status, 'slow_flagged': slow_stock_flagged,
        'alert_types': alert_types
    }

    # Step 1: Risk evaluation
    has_breakage = has_projected_breakage = has_overstock_alert = has_no_movement = False
    alert_severity = 'LOW'
    forces_buy = forces_no_buy = forces_block = is_slow_eligible = False

    for alert in alerts:
        atype = _get_type(alert)
        asev = _get_attr(alert, 'severity', 'LOW')
        if atype in ('BREAKAGE', 'BROKEN_STOCK'):
            has_breakage = True
            if asev == 'HIGH':
                alert_severity = 'HIGH'
                forces_buy = True
            elif asev == 'MEDIUM' and alert_severity != 'HIGH':
                alert_severity = 'MEDIUM'
        elif atype in ('PROJECTED_BREAKAGE', 'PROJECTED_STOCKOUT'):
            has_projected_breakage = True
            if asev == 'HIGH':
                alert_severity = 'HIGH'
            elif asev == 'MEDIUM' and alert_severity != 'HIGH':
                alert_severity = 'MEDIUM'
        elif atype == 'OVERSTOCK':
            has_overstock_alert = True
            if asev in ('HIGH', 'MEDIUM'):
                forces_no_buy = True
        elif atype in ('NO_MOVEMENT', 'SILENT_SKU'):
            has_no_movement = True
            is_slow_eligible = True
            if asev in ('HIGH', 'MEDIUM'):
                forces_block = True

    has_projected_stockout = has_projected_breakage
    if is_slow_eligible and not slow_stock_flagged:
        slow_stock_flagged = True

    debug_info['risk_eval'] = {
        'has_breakage': has_breakage, 'has_projected_breakage': has_projected_breakage,
        'has_overstock_alert': has_overstock_alert, 'has_no_movement': has_no_movement,
        'alert_severity': alert_severity, 'forces_buy': forces_buy,
        'forces_no_buy': forces_no_buy, 'forces_block': forces_block,
        'is_slow_eligible': is_slow_eligible
    }

    # Step 2: Demand estimation
    final_demand = avg_weekly_demand
    demand_source = 'SKU'
    if avg_weekly_demand <= 0 and category_demand_fallback and category_demand_fallback > 0:
        final_demand = category_demand_fallback
        demand_source = 'CATEGORY_FALLBACK'
    debug_info['demand_est'] = {'final_demand': final_demand, 'demand_source': demand_source}

    # Step 3: Coverage calculation
    weeks_of_cover = total_stock / max(final_demand, 0.01) if final_demand > 0 else 9999
    horizon_demand = final_demand * horizon_weeks
    lead_time_demand = final_demand * lead_time_weeks
    safety_units = math.ceil(lead_time_demand * safety_pct)
    required_stock = lead_time_demand + safety_units
    raw_purchase_qty = max(0, math.ceil(required_stock - total_stock))
    debug_info['coverage'] = {
        'weeks_of_cover': round(weeks_of_cover, 2), 'horizon_demand': round(horizon_demand, 1),
        'lead_time_demand': round(lead_time_demand, 1), 'safety_units': safety_units,
        'raw_purchase_qty': raw_purchase_qty
    }

    # Step 4: Business rules (strict order)
    MAX_WOC = 6.0

    if forces_buy:
        qty = max(raw_purchase_qty, math.ceil(lead_time_demand))
        return ForecastDecisionResult('BUY', 'BREAKAGE_URGENT',
            f'Quiebre crítico detectado, reponer urgente {qty} unidades.',
            qty, 'HIGH', '1_ALERT_FORCE_BUY', debug_info)

    if forces_block:
        return ForecastDecisionResult('BLOCKED', 'NO_MOVEMENT_BLOCK',
            'SKU sin movimiento de ventas, compra bloqueada por alerta operativa.',
            0, 'MEDIUM', '2_ALERT_FORCE_BLOCK', debug_info)

    if forces_no_buy and not has_breakage and not has_projected_breakage:
        return ForecastDecisionResult('NO_BUY', 'OVERSTOCK_ALERT',
            'Exceso de stock detectado por alerta operativa, no comprar.',
            0, 'LOW', 'A1_ALERT_FORCE_NO_BUY', debug_info)

    if weeks_of_cover > MAX_WOC and not has_breakage and not has_projected_stockout:
        return ForecastDecisionResult('NO_BUY', 'OVERSTOCK',
            f'Stock excede {MAX_WOC} semanas de cobertura, no requiere compra.',
            0, 'LOW', 'A2_OVERSTOCK_BLOCK', debug_info)

    if slow_stock_flagged:
        return ForecastDecisionResult('BLOCKED', 'SLOW_STOCK_FLAGGED',
            'SKU marcado como stock lento, compra bloqueada hasta revisión.',
            0, 'MEDIUM', 'B_SLOW_STOCK_BLOCKED', debug_info)

    if lifecycle_status == 'DEAD':
        return ForecastDecisionResult('BLOCKED', 'DEAD_SKU',
            'SKU sin ventas en 90+ días, compra bloqueada.',
            0, 'LOW', 'C_DEAD_SKU_BLOCKED', debug_info)

    if has_breakage and has_recent_sales:
        qty = max(raw_purchase_qty, math.ceil(lead_time_demand))
        return ForecastDecisionResult('BUY', 'BREAKAGE_REPLENISH',
            f'Quiebre detectado con demanda reciente, reponer {qty} unidades.',
            qty, 'HIGH', 'D_BREAKAGE_BUY', debug_info)

    if has_breakage and not has_recent_sales:
        return ForecastDecisionResult('REDISTRIBUTE', 'BREAKAGE_NO_DEMAND',
            'Quiebre detectado pero sin ventas recientes, redistribuir stock existente.',
            0, 'MEDIUM', 'E_BREAKAGE_REDISTRIBUTE', debug_info)

    if total_stock >= horizon_demand and weeks_of_cover >= lead_time_weeks:
        return ForecastDecisionResult('NO_BUY', 'ADEQUATE_COVERAGE',
            f'Stock cubre {weeks_of_cover:.1f} semanas, no requiere compra.',
            0, 'LOW', 'F_ADEQUATE_COVERAGE', debug_info)

    if has_projected_stockout or weeks_of_cover < lead_time_weeks:
        code = 'PROJECTED_STOCKOUT' if has_projected_stockout else 'LOW_COVERAGE'
        return ForecastDecisionResult('BUY', code,
            f'Cobertura insuficiente ({weeks_of_cover:.1f} sem), comprar {raw_purchase_qty} unidades.',
            raw_purchase_qty, 'HIGH', 'G_URGENT_BUY', debug_info)

    if raw_purchase_qty > 0:
        risk = 'MEDIUM' if weeks_of_cover < (lead_time_weeks * 1.5) else 'LOW'
        return ForecastDecisionResult('BUY', 'DEMAND_EXCEEDS_STOCK',
            f'Demanda proyectada excede stock, comprar {raw_purchase_qty} unidades.',
            raw_purchase_qty, risk, 'H_STANDARD_BUY', debug_info)

    return ForecastDecisionResult('NO_BUY', 'SUFFICIENT_STOCK',
        'Stock suficiente para período proyectado.',
        0, 'LOW', 'I_DEFAULT_NO_BUY', debug_info)


def generate_forecast_explanation(avg_weekly_demand, horizon_demand, total_stock,
                                   weeks_of_cover, lead_time_weeks, safety_pct,
                                   lifecycle_status, alerts, slow_stock_flagged,
                                   suggested_purchase):
    """Generate 3-bullet business-readable explanation for forecast recommendation."""
    bullets = []

    demand_source = 'MACRO'
    if lifecycle_status == 'NEW':
        demand_source = 'CATEGORY_FALLBACK'
    elif avg_weekly_demand == 0:
        demand_source = 'NO_DATA'
    bullets.append(f"[{demand_source}] Demanda: {avg_weekly_demand:.1f} u/sem → {horizon_demand:.0f} u horizonte")

    stock_status = 'OK'
    if weeks_of_cover < 2:
        stock_status = 'CRÍTICO'
    elif weeks_of_cover < 4:
        stock_status = 'BAJO'
    elif weeks_of_cover > 8:
        stock_status = 'ALTO'

    alert_flags = []
    for alert in alerts:
        alert_type = alert.get('type', '') if isinstance(alert, dict) else getattr(alert, 'alert_type', '')
        if alert_type == 'BROKEN_STOCK':
            alert_flags.append('QUIEBRE')
        elif alert_type == 'OVERSTOCK':
            alert_flags.append('SOBRESTOCK')
        elif alert_type == 'PROJECTED_STOCKOUT':
            alert_flags.append('STOCKOUT_PROYECTADO')
    if slow_stock_flagged:
        alert_flags.append('STOCK_LENTO')

    alert_str = f" ({', '.join(alert_flags)})" if alert_flags else ''
    bullets.append(f"[{stock_status}] Stock: {total_stock} u = {weeks_of_cover:.1f} sem cobertura{alert_str}")

    if suggested_purchase > 0:
        action = 'REDISTRIBUIR+COMPRAR' if any(
            (a.get('type') if isinstance(a, dict) else getattr(a, 'alert_type', '')) == 'BROKEN_STOCK'
            for a in alerts
        ) else 'COMPRAR'
        bullets.append(f"[{action}] Acción: Comprar {suggested_purchase} u para cubrir lead time ({lead_time_weeks:.0f} sem)")
    else:
        action = 'REDISTRIBUIR' if any(
            (a.get('type') if isinstance(a, dict) else getattr(a, 'alert_type', '')) == 'BROKEN_STOCK'
            for a in alerts
        ) else 'NO_COMPRAR'
        if action == 'REDISTRIBUIR':
            bullets.append(f"[{action}] Acción: Redistribuir stock existente desde tiendas con exceso")
        else:
            bullets.append(f"[{action}] Acción: Stock suficiente, no comprar ahora")

    return bullets[:3]


def get_sku_alerts(sku, alerts_list=None):
    if alerts_list is None:
        alerts_list = compute_alerts_normalized()
    sku_lower = sku.lower()
    return [a for a in alerts_list if a.sku_id.lower() == sku_lower]


def get_sku_alert_flags(sku, alerts_list=None):
    sku_alerts = get_sku_alerts(sku, alerts_list)
    if not sku_alerts:
        return {
            'has_breakage': False, 'has_projected_breakage': False,
            'has_overstock': False, 'has_no_movement': False,
            'forces_buy': False, 'forces_no_buy': False, 'forces_block': False,
            'is_slow_stock_eligible': False, 'highest_severity': None, 'alerts': []
        }
    severity_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2}
    highest = min(sku_alerts, key=lambda a: severity_order.get(a.severity, 99))
    return {
        'has_breakage': any(a.is_breakage for a in sku_alerts),
        'has_projected_breakage': any(a.is_projected_breakage for a in sku_alerts),
        'has_overstock': any(a.is_overstock for a in sku_alerts),
        'has_no_movement': any(a.is_no_movement for a in sku_alerts),
        'forces_buy': any(a.forces_buy for a in sku_alerts),
        'forces_no_buy': any(a.forces_no_buy for a in sku_alerts),
        'forces_block': any(a.forces_block for a in sku_alerts),
        'is_slow_stock_eligible': any(a.is_slow_stock_eligible for a in sku_alerts),
        'highest_severity': highest.severity,
        'alerts': sku_alerts
    }


# =============================================================================
# Routes
# =============================================================================

@bp.route('/purchase_forecast', methods=['GET', 'POST'])
@login_required
@require_permission('forecast_v2:view')
def purchase_forecast():
    return redirect(url_for('forecast.purchase_forecast_v2'))


@bp.route('/purchase_forecast_v2', methods=['GET'])
@login_required
@require_permission('forecast_v2:view')
def purchase_forecast_v2():
    stores = Store.query.order_by(Store.name.asc()).all()
    products = Product.query.order_by(Product.sku.asc()).limit(500).all()
    categories = db.session.query(Product.category).filter(
        Product.category.isnot(None)
    ).distinct().order_by(Product.category.asc()).all()
    categories = [c[0] for c in categories if c[0]]
    return render_template('purchase_forecast_v2.html',
                           stores=stores, products=products, categories=categories)


@bp.route('/api/forecast_v2/chart_data', methods=['GET'])
@login_required
@require_permission('forecast_v2:view')
def api_forecast_v2_chart_data():
    """Returns forecast + sales history data as JSON for Plotly charts."""
    today = date.today()
    sku_filter = normalize_sku(request.args.get('sku', ''))
    store_filter = request.args.get('store_filter', '').strip()
    demand_method = request.args.get('demand_method', 'sma3').strip()
    try:
        lead_time_days = int(request.args.get('lead_time_days', 14))
    except ValueError:
        lead_time_days = 14
    try:
        coverage_weeks = float(request.args.get('coverage_weeks', 4))
    except ValueError:
        coverage_weeks = 4.0
    try:
        safety_weeks = float(request.args.get('safety_weeks', 1))
    except ValueError:
        safety_weeks = 1.0

    lead_time_days = max(lead_time_days, 0)
    coverage_weeks = max(coverage_weeks, 0.5)
    safety_weeks = max(safety_weeks, 0)

    if demand_method == 'sma3':
        lookback_days, weeks_divisor = 21, 3.0
    elif demand_method == 'sma2':
        lookback_days, weeks_divisor = 14, 2.0
    else:
        lookback_days, weeks_divisor = 7, 1.0

    lead_time_weeks = lead_time_days / 7.0
    total_weeks_needed = coverage_weeks + safety_weeks + lead_time_weeks
    history_weeks = 12
    history_cutoff = today - timedelta(days=history_weeks * 7)

    week_expr = db.func.strftime('%Y-%W', DistributionRecord.event_date)
    history_q = (
        db.session.query(
            Product.sku.label('sku'), Product.name.label('name'),
            week_expr.label('week'),
            db.func.sum(DistributionRecord.quantity).label('qty')
        )
        .join(Product, DistributionRecord.product_id == Product.id)
        .join(Store, DistributionRecord.store_id == Store.id)
        .filter(DistributionRecord.event_date >= history_cutoff)
    )
    if sku_filter:
        history_q = history_q.filter(Product.sku == sku_filter)
    if store_filter:
        history_q = history_q.filter(Store.name == store_filter)
    history_rows = (
        history_q.group_by(Product.sku, Product.name, week_expr)
        .order_by(Product.sku, week_expr).all()
    )

    history_by_sku = {}
    for r in history_rows:
        sku_str = str(r.sku)
        if sku_str not in history_by_sku:
            history_by_sku[sku_str] = {'name': r.name, 'weeks': [], 'quantities': []}
        history_by_sku[sku_str]['weeks'].append(r.week)
        history_by_sku[sku_str]['quantities'].append(int(r.qty))

    cutoff = today - timedelta(days=lookback_days)
    sales_q = (
        db.session.query(
            Product.id.label('product_id'), Product.sku.label('sku'),
            Product.name.label('name'),
            db.func.sum(DistributionRecord.quantity).label('qty_period'),
        )
        .join(Product, DistributionRecord.product_id == Product.id)
        .join(Store, DistributionRecord.store_id == Store.id)
        .filter(DistributionRecord.event_date >= cutoff)
    )
    if sku_filter:
        sales_q = sales_q.filter(Product.sku == sku_filter)
    if store_filter:
        sales_q = sales_q.filter(Store.name == store_filter)
    sales_rows = sales_q.group_by(Product.id, Product.sku, Product.name).all()

    cd_stock_map = get_cd_stock_map()
    forecast_data = []
    for r in sales_rows:
        demand_per_week = float(r.qty_period) / weeks_divisor if weeks_divisor > 0 else 0.0
        required_units = demand_per_week * total_weeks_needed
        available_units = cd_stock_map.get(r.product_id, 0)
        suggested = max(int(round(required_units)) - available_units, 0)
        sku_str = str(r.sku)
        hist = history_by_sku.get(sku_str, {'weeks': [], 'quantities': []})
        forecast_data.append({
            "sku": sku_str, "name": r.name,
            "demand_per_week": round(demand_per_week, 2),
            "available_cd": available_units,
            "required_units": round(required_units, 2),
            "suggested": suggested,
            "history_weeks": hist['weeks'],
            "history_quantities": hist['quantities'],
        })

    forecast_data.sort(key=lambda x: x["suggested"], reverse=True)
    all_skus = [{"sku": str(p.sku), "name": p.name} for p in Product.query.order_by(Product.sku).all()]
    total_suggested = sum(f['suggested'] for f in forecast_data)
    total_demand = sum(f['demand_per_week'] for f in forecast_data)
    total_stock_cd = sum(f['available_cd'] for f in forecast_data)
    skus_with_purchase = sum(1 for f in forecast_data if f['suggested'] > 0)

    if sku_filter:
        forecast_response = [f for f in forecast_data if f['sku'] == sku_filter]
        if not forecast_response:
            hist = history_by_sku.get(sku_filter, {'weeks': [], 'quantities': []})
            product = Product.query.filter_by(sku=sku_filter).first()
            if product:
                forecast_response = [{
                    "sku": sku_filter, "name": product.name,
                    "demand_per_week": 0,
                    "available_cd": cd_stock_map.get(product.id, 0),
                    "required_units": 0, "suggested": 0,
                    "history_weeks": hist['weeks'],
                    "history_quantities": hist['quantities'],
                }]
    else:
        forecast_response = forecast_data[:100]

    return jsonify({
        "forecast": forecast_response, "all_skus": all_skus,
        "kpis": {
            "total_suggested": total_suggested,
            "total_demand_per_week": round(total_demand, 2),
            "total_stock_cd": total_stock_cd,
            "skus_with_purchase": skus_with_purchase,
            "total_skus": len(forecast_data),
        },
        "params": {
            "demand_method": demand_method, "lead_time_days": lead_time_days,
            "coverage_weeks": coverage_weeks, "safety_weeks": safety_weeks,
            "store_filter": store_filter, "sku_filter": sku_filter,
        }
    })


@bp.route('/api/forecast_v2', methods=['GET'])
@login_required
@require_permission('forecast_v2:view')
def api_forecast_v2():
    """Detailed forecast API for a specific SKU."""
    today = date.today()
    sku_param = normalize_sku(request.args.get('sku', '').strip())
    if not sku_param:
        return jsonify({"error": "sku parameter is required"}), 400

    store_param = request.args.get('store', '').strip()
    try:
        horizon_weeks = int(request.args.get('horizon_weeks', 8))
    except ValueError:
        horizon_weeks = 8
    try:
        history_weeks = int(request.args.get('history_weeks', 12))
    except ValueError:
        history_weeks = 12
    try:
        lead_time_weeks = float(request.args.get('lead_time_weeks', 4))
    except ValueError:
        lead_time_weeks = 4.0
    try:
        safety_pct = float(request.args.get('safety_pct', 0.10))
    except ValueError:
        safety_pct = 0.10

    horizon_weeks = max(horizon_weeks, 1)
    history_weeks = max(history_weeks, 1)
    lead_time_weeks = max(lead_time_weeks, 0)
    safety_pct = max(safety_pct, 0)

    product = Product.query.filter_by(sku=sku_param).first()
    if not product:
        log_audit(action='forecast_v2.run', status='fail',
                  message=f"SKU not found: {sku_param}",
                  metadata={'sku': sku_param, 'store': store_param or 'ALL'})
        return jsonify({"error": f"SKU '{sku_param}' not found"}), 404

    history_cutoff = today - timedelta(days=history_weeks * 7)
    history_q = (
        db.session.query(SalesWeeklyAgg.week_start,
                         db.func.sum(SalesWeeklyAgg.units).label('units'))
        .filter(SalesWeeklyAgg.product_id == product.id)
        .filter(SalesWeeklyAgg.week_start >= history_cutoff)
    )
    if store_param:
        store_obj = Store.query.filter_by(name=store_param).first()
        if store_obj:
            history_q = history_q.filter(SalesWeeklyAgg.store_id == store_obj.id)
    history_rows = (history_q.group_by(SalesWeeklyAgg.week_start)
                    .order_by(SalesWeeklyAgg.week_start).all())
    history_data = [{"week": str(r.week_start), "units": int(r.units)} for r in history_rows]

    # Media móvil ponderada con recorte de outliers (ver estimate_weekly_demand).
    # El nombre avg_last4 se conserva por compatibilidad con el contrato JSON/front-end.
    avg_last4 = estimate_weekly_demand([h['units'] for h in history_data])

    if not history_data:
        log_audit(action='forecast_v2.run', status='success',
                  message=f"No history data for SKU {sku_param}",
                  metadata={'sku': sku_param, 'store': store_param or 'ALL',
                             'horizon_weeks': horizon_weeks, 'lead_time_weeks': lead_time_weeks,
                             'safety_pct': safety_pct,
                             'kpis': {'avg_last4': 0, 'forecast_total': 0,
                                      'stock_cd': 0, 'suggested_purchase': 0, 'weeks_of_cover': 0}})
        return jsonify({
            "sku": str(sku_param), "store": store_param if store_param else "ALL",
            "history": [], "forecast": [],
            "bands": {"lower": [], "upper": []},
            "kpis": {"avg_last4": 0, "forecast_total": 0, "stock_cd": 0,
                     "suggested_purchase": 0, "weeks_of_cover": 0}
        })

    current_week = today - timedelta(days=today.weekday())
    forecast_data = [
        {"week": (current_week + timedelta(weeks=i)).strftime('%Y-%m-%d'),
         "units": round(avg_last4)}
        for i in range(horizon_weeks)
    ]

    if len(history_data) >= 4:
        last4 = [h['units'] for h in history_data[-4:]]
        std_dev = (sum((x - avg_last4) ** 2 for x in last4) / 4) ** 0.5
    else:
        std_dev = avg_last4 * 0.2
    bands_lower = [max(0, round(avg_last4 - 1.5 * std_dev)) for _ in range(horizon_weeks)]
    bands_upper = [round(avg_last4 + 1.5 * std_dev) for _ in range(horizon_weeks)]

    stock_cd = get_cd_operational_stock(product.id)

    if store_param:
        store_obj = Store.query.filter_by(name=store_param).first()
        stock_stores = get_store_operational_stock(store_obj.id, product.id) if store_obj else 0
    else:
        stock_stores = sum(
            qty for (_sid, pid), qty in get_store_operational_stock_bulk(product_ids=[product.id]).items()
            if pid == product.id
        )
    stock_total = stock_cd + stock_stores

    forecast_total = sum(f['units'] for f in forecast_data)
    demand_over_lead_time = avg_last4 * lead_time_weeks
    safety_units = math.ceil(demand_over_lead_time * safety_pct)
    raw_purchase_qty = max(0, math.ceil(demand_over_lead_time + safety_units - stock_total))
    weeks_of_cover = round(stock_total / max(avg_last4, 1), 1)

    kpis = {
        "avg_last4": round(avg_last4, 2), "forecast_total": forecast_total,
        "stock_cd": stock_total, "stock_stores": stock_stores, "stock_cd_only": stock_cd,
        "suggested_purchase": raw_purchase_qty, "weeks_of_cover": weeks_of_cover
    }

    store_id_filter = None
    if store_param:
        store_obj = Store.query.filter_by(name=store_param).first()
        if store_obj:
            store_id_filter = store_obj.id

    sales_30d_map, sales_90d_map, sales_ever_map = get_lifecycle_sales_maps(store_id_filter)
    lifecycle_map = classify_sku_lifecycle(sales_30d_map, sales_90d_map, sales_ever_map, {product.id})
    lifecycle_status = lifecycle_map.get(product.id, 'UNKNOWN')

    all_alerts = compute_alerts()
    sku_alerts = [a for a in all_alerts if a.get('sku', '').lower() == sku_param.lower()]
    slow_stock_flagged = (not product.eligible_for_distribution
                          if hasattr(product, 'eligible_for_distribution') else False)

    recent_cutoff = today - timedelta(days=30)
    recent_sales_q = db.session.query(func.sum(SalesWeeklyAgg.units)).filter(
        SalesWeeklyAgg.product_id == product.id, SalesWeeklyAgg.week_start >= recent_cutoff)
    if store_id_filter:
        recent_sales_q = recent_sales_q.filter(SalesWeeklyAgg.store_id == store_id_filter)
    has_recent_sales = (recent_sales_q.scalar() or 0) > 0

    category_demand_fallback = None
    if lifecycle_status == 'NEW' and product.category:
        category_demand_fallback = get_category_avg_demand(product.category, store_id_filter)

    decision_result = forecast_decision_engine(
        sku=sku_param, avg_weekly_demand=avg_last4, total_stock=stock_total,
        lead_time_weeks=lead_time_weeks, safety_pct=safety_pct, horizon_weeks=horizon_weeks,
        alerts=sku_alerts, lifecycle_status=lifecycle_status,
        slow_stock_flagged=slow_stock_flagged, has_recent_sales=has_recent_sales,
        category_demand_fallback=category_demand_fallback
    )

    recommendation = decision_result.recommendation
    final_purchase_qty = decision_result.purchase_qty
    if recommendation == 'BUY':
        decision = 'BUY_NOW' if final_purchase_qty > 0 else 'DO_NOT_BUY'
    elif recommendation == 'NO_BUY':
        decision = 'DO_NOT_BUY'
    elif recommendation == 'REDISTRIBUTE':
        decision = 'REVIEW'
    elif recommendation == 'BLOCKED':
        decision = 'DO_NOT_BUY'
    else:
        decision = 'REVIEW'
    risk_level = decision_result.risk_level
    reason_code = decision_result.reason_code
    broken_stock_flag = any(a.get('type') == 'BROKEN_STOCK' for a in sku_alerts)

    kpis['suggested_purchase'] = final_purchase_qty
    weeks_of_cover = round(stock_total / max(avg_last4, 0.01), 1) if avg_last4 > 0 else 9999

    model_used = 'SMA4'
    if lifecycle_status == 'SLOW':
        model_used = 'SMA12_PENALTY'
    elif lifecycle_status == 'NEW':
        model_used = 'CATEGORY_AVG'

    explain_bullets = generate_forecast_explanation(
        avg_weekly_demand=avg_last4, horizon_demand=forecast_total, total_stock=stock_total,
        weeks_of_cover=weeks_of_cover, lead_time_weeks=lead_time_weeks, safety_pct=safety_pct,
        lifecycle_status=lifecycle_status, alerts=sku_alerts,
        slow_stock_flagged=slow_stock_flagged, suggested_purchase=final_purchase_qty
    )

    log_audit(action='forecast_v2.run', status='success',
              message=f"Forecast for SKU {sku_param} | Path: {decision_result.decision_path}",
              metadata={'sku': sku_param, 'store': store_param or 'ALL',
                        'horizon_weeks': horizon_weeks, 'lead_time_weeks': lead_time_weeks,
                        'safety_pct': safety_pct, 'kpis': kpis,
                        'decision_path': decision_result.decision_path})

    return jsonify({
        "sku": str(sku_param), "product_name": product.name,
        "category": product.category or '', "store": store_param if store_param else "ALL",
        "history": history_data, "forecast": forecast_data,
        "bands": {"lower": bands_lower, "upper": bands_upper},
        "kpis": kpis, "lifecycle_status": lifecycle_status, "model_used": model_used,
        "buy_now": (decision == 'BUY_NOW'), "risk_level": risk_level,
        "decision": decision, "recommendation": recommendation,
        "reason_code": reason_code, "explanation": decision_result.explanation,
        "reasons": [reason_code],
        "alerts": [{"type": a.get('type'), "severity": a.get('severity')} for a in sku_alerts],
        "slow_stock_flagged": slow_stock_flagged, "broken_stock_flag": broken_stock_flag,
        "explain_bullets": explain_bullets, "decision_path": decision_result.decision_path
    })


@bp.route('/forecast/export', methods=['GET'])
@login_required
@require_permission('forecast_v2:run')
def export_single_sku_forecast():
    """Export single SKU forecast to Excel."""
    today = date.today()
    sku_param = normalize_sku(request.args.get('sku', '').strip())
    if not sku_param:
        flash('SKU requerido para exportar', 'warning')
        return redirect(url_for('forecast.purchase_forecast_v2'))

    store_param = request.args.get('store', '').strip()
    try:
        horizon_weeks = int(request.args.get('horizon_weeks', 8))
    except ValueError:
        horizon_weeks = 8
    try:
        lead_time_weeks = float(request.args.get('lead_time_weeks', 4))
    except ValueError:
        lead_time_weeks = 4.0
    try:
        safety_pct = float(request.args.get('safety_pct', 0.10))
    except ValueError:
        safety_pct = 0.10

    product = Product.query.filter_by(sku=sku_param).first()
    if not product:
        flash(f'SKU {sku_param} no encontrado', 'warning')
        return redirect(url_for('forecast.purchase_forecast_v2'))

    store_id_filter = None
    if store_param:
        store_obj = Store.query.filter_by(name=store_param).first()
        if store_obj:
            store_id_filter = store_obj.id

    history_weeks = 12
    history_cutoff = today - timedelta(days=history_weeks * 7)
    history_q = (
        db.session.query(SalesWeeklyAgg.week_start,
                         db.func.sum(SalesWeeklyAgg.units).label('units'))
        .filter(SalesWeeklyAgg.product_id == product.id,
                SalesWeeklyAgg.week_start >= history_cutoff)
    )
    if store_id_filter:
        history_q = history_q.filter(SalesWeeklyAgg.store_id == store_id_filter)
    history_rows = (history_q.group_by(SalesWeeklyAgg.week_start)
                    .order_by(SalesWeeklyAgg.week_start).all())
    avg_weekly = estimate_weekly_demand([r.units for r in history_rows])

    cd_stock = get_cd_operational_stock(product.id)

    if store_id_filter:
        store_stock = get_store_operational_stock(store_id_filter, product.id)
    else:
        store_stock = sum(get_store_operational_stock_bulk(product_ids=[product.id]).values())
    total_stock = int(cd_stock) + int(store_stock)

    sales_30d_map, sales_90d_map, sales_ever_map = get_lifecycle_sales_maps(store_id_filter)
    lifecycle_map = classify_sku_lifecycle(sales_30d_map, sales_90d_map, sales_ever_map, {product.id})
    lifecycle_status = lifecycle_map.get(product.id, 'UNKNOWN')

    all_alerts = compute_alerts()
    sku_alerts = [a for a in all_alerts if a.get('sku', '').lower() == sku_param.lower()]
    slow_stock_flagged = (not product.eligible_for_distribution
                          if hasattr(product, 'eligible_for_distribution') else False)

    has_recent_sales = any(a.get('type') in ['PROJECTED_STOCKOUT', 'BROKEN_STOCK']
                           for a in sku_alerts) or avg_weekly > 0
    category_demand_fallback = None
    if lifecycle_status == 'NEW' and product.category:
        category_demand_fallback = get_category_avg_demand(product.category, store_id_filter)

    decision_result = forecast_decision_engine(
        sku=sku_param, avg_weekly_demand=avg_weekly, total_stock=total_stock,
        lead_time_weeks=lead_time_weeks, safety_pct=safety_pct, horizon_weeks=horizon_weeks,
        alerts=sku_alerts, lifecycle_status=lifecycle_status,
        slow_stock_flagged=slow_stock_flagged, has_recent_sales=has_recent_sales,
        category_demand_fallback=category_demand_fallback
    )

    suggested_purchase = decision_result.purchase_qty
    suggested_action = decision_result.recommendation
    reason_code = decision_result.reason_code
    reason_detail = decision_result.explanation
    risk_level = decision_result.risk_level

    model_used = 'SMA4'
    if lifecycle_status == 'SLOW':
        model_used = 'SMA12_PENALTY'
    elif lifecycle_status == 'NEW':
        model_used = 'CATEGORY_AVG'

    demand_source = 'MACRO' if avg_weekly > 0 else ('CATEGORY_FALLBACK' if category_demand_fallback else 'NO_DATA')
    horizon_demand = avg_weekly * horizon_weeks
    demand_lead_time = avg_weekly * lead_time_weeks
    safety_units = math.ceil(demand_lead_time * safety_pct)

    data = [{
        'sku': str(sku_param), 'product_name': product.name,
        'category': product.category or '',
        'weekly_demand': round(avg_weekly, 2), 'horizon_weeks': horizon_weeks,
        'horizon_demand': round(horizon_demand, 0), 'lead_time_weeks': lead_time_weeks,
        'safety_stock_units': safety_units, 'stock_cd': int(cd_stock),
        'stock_stores': int(store_stock), 'total_stock': total_stock,
        'suggested_purchase_qty': suggested_purchase, 'suggested_action': suggested_action,
        'reason_code': reason_code, 'reason_detail': reason_detail,
        'lifecycle_status': lifecycle_status, 'model_used': model_used,
        'demand_source': demand_source, 'risk_level': risk_level,
        'store_filter': store_param or 'ALL', 'export_date': today.strftime('%Y-%m-%d')
    }]

    df = pd.DataFrame(data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Forecast')
    output.seek(0)
    filename = f"forecast_{sku_param}_{today.strftime('%Y%m%d')}.xlsx"
    return send_file(output, as_attachment=True, download_name=filename,
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


@bp.route('/api/forecast/batch', methods=['POST'])
@login_required
@require_permission('forecast_v2:run')
def api_forecast_batch():
    """Run batch forecast for multiple SKUs."""
    today = date.today()
    try:
        horizon_weeks = int(request.form.get('horizon_weeks', 8))
    except ValueError:
        horizon_weeks = 8
    try:
        lead_time_weeks = float(request.form.get('lead_time_weeks', 4))
    except ValueError:
        lead_time_weeks = 4.0
    try:
        safety_pct = float(request.form.get('safety_pct', 0.10))
    except ValueError:
        safety_pct = 0.10

    sku_list = []
    if 'file' in request.files and request.files['file'].filename:
        file = request.files['file']
        try:
            df = pd.read_csv(file) if file.filename.endswith('.csv') else pd.read_excel(file)
            sku_col = next((c for c in df.columns if c.lower() in ['sku', 'sku_code', 'codigo', 'código']), None)
            if sku_col is None and len(df.columns) > 0:
                sku_col = df.columns[0]
            if sku_col:
                sku_list = [str(s).strip() for s in df[sku_col].dropna().tolist() if str(s).strip()]
        except Exception as e:
            return jsonify({"error": f"Error procesando archivo: {str(e)}"}), 400
    else:
        sku_text = request.form.get('sku_list', '').strip()
        if sku_text:
            sku_list = [s.strip() for s in sku_text.replace(',', '\n').split('\n') if s.strip()]

    if not sku_list:
        return jsonify({"error": "No SKUs provided"}), 400

    sku_list = list(dict.fromkeys(normalize_sku(s) for s in sku_list))[:500]
    products = Product.query.filter(Product.sku.in_(sku_list)).all()
    product_map = {p.sku: p for p in products}
    product_id_map = {p.id: p for p in products}
    found_skus = set(product_map.keys())
    all_product_ids = set(p.id for p in products)

    sales_30d_map, sales_90d_map, sales_ever_map = get_lifecycle_sales_maps(None)
    lifecycle_map = classify_sku_lifecycle(sales_30d_map, sales_90d_map, sales_ever_map, all_product_ids)

    normalized_alerts = compute_alerts_normalized()
    alerts_by_sku = {}
    for a in normalized_alerts:
        sku = a.sku_id
        if sku not in alerts_by_sku:
            alerts_by_sku[sku] = []
        alerts_by_sku[sku].append({
            'type': 'BROKEN_STOCK' if a.alert_type == 'BREAKAGE' else a.alert_type,
            'sku': a.sku_id, 'store_id': a.store_id, 'severity': a.severity
        })

    history_weeks = 12
    history_cutoff = today - timedelta(days=history_weeks * 7)
    weekly_sales_rows = (
        db.session.query(SalesWeeklyAgg.product_id, SalesWeeklyAgg.week_start,
                         db.func.sum(SalesWeeklyAgg.units).label('units'))
        .filter(SalesWeeklyAgg.product_id.in_(all_product_ids),
                SalesWeeklyAgg.week_start >= history_cutoff)
        .group_by(SalesWeeklyAgg.product_id, SalesWeeklyAgg.week_start)
        .order_by(SalesWeeklyAgg.week_start).all()
    )
    weekly_units_by_product = defaultdict(list)
    for r in weekly_sales_rows:
        weekly_units_by_product[r.product_id].append(r.units)
    sales_map = {pid: estimate_weekly_demand(units) for pid, units in weekly_units_by_product.items()}

    cd_stock_map = get_cd_stock_map()
    store_stock_map = defaultdict(int)
    for (_store_id, product_id), qty in get_store_operational_stock_bulk(product_ids=all_product_ids).items():
        store_stock_map[product_id] += qty

    recent_cutoff = today - timedelta(days=30)
    recent_sales_rows = (
        db.session.query(SalesWeeklyAgg.product_id,
                         db.func.sum(SalesWeeklyAgg.units).label('units'))
        .filter(SalesWeeklyAgg.product_id.in_(all_product_ids),
                SalesWeeklyAgg.week_start >= recent_cutoff)
        .group_by(SalesWeeklyAgg.product_id).all()
    )
    recent_sales_map = {r.product_id: r.units for r in recent_sales_rows}

    categories = set(p.category for p in products if p.category)
    category_demand_map = {cat: get_category_avg_demand(cat) for cat in categories}

    batch_id = str(uuid.uuid4())
    results = []
    buy_now_count = review_count = do_not_buy_count = 0
    blocked_count = redistribute_count = broken_stock_count = error_count = 0

    for sku in sku_list:
        if sku not in found_skus:
            error_item = ForecastBatchItem(
                batch_id=batch_id, product_id=None, sku=str(sku),
                product_name='[SKU NO ENCONTRADO]', category='',
                lifecycle_status='ERROR', model_used='N/A',
                weekly_demand=0, total_stock=0, suggested_purchase=0,
                decision='ERROR', risk_level='ERROR', reason_summary='SKU_NOT_FOUND',
                explain_json=json.dumps(['SKU no existe en el catálogo de productos'])
            )
            db.session.add(error_item)
            results.append({
                'sku': str(sku), 'product_name': '[SKU NO ENCONTRADO]', 'category': '',
                'lifecycle_status': 'ERROR', 'model_used': 'N/A',
                'weekly_demand': 0, 'total_stock': 0, 'suggested_purchase': 0,
                'decision': 'ERROR', 'recommendation': 'ERROR', 'risk_level': 'ERROR',
                'reason_code': 'SKU_NOT_FOUND',
                'explanation': 'SKU no existe en el catálogo de productos',
                'decision_path': 'ERROR', 'broken_stock_flag': False,
                'explain_bullets': ['[ERROR] SKU no existe en el catálogo de productos']
            })
            error_count += 1
            continue

        product = product_map[sku]
        pid = product.id
        avg_weekly = sales_map.get(pid, 0)
        cd_stock = cd_stock_map.get(pid, 0)
        store_stock = store_stock_map.get(pid, 0)
        total_stock = cd_stock + store_stock
        lifecycle_status = lifecycle_map.get(pid, 'UNKNOWN')
        sku_alerts = alerts_by_sku.get(sku, [])
        slow_stock_flagged = (not product.eligible_for_distribution
                              if hasattr(product, 'eligible_for_distribution') else False)
        has_recent_sales = recent_sales_map.get(pid, 0) > 0
        category_demand_fallback = (category_demand_map.get(product.category, 0)
                                    if lifecycle_status == 'NEW' and product.category else None)

        decision_result = forecast_decision_engine(
            sku=sku, avg_weekly_demand=avg_weekly, total_stock=total_stock,
            lead_time_weeks=lead_time_weeks, safety_pct=safety_pct, horizon_weeks=horizon_weeks,
            alerts=sku_alerts, lifecycle_status=lifecycle_status,
            slow_stock_flagged=slow_stock_flagged, has_recent_sales=has_recent_sales,
            category_demand_fallback=category_demand_fallback
        )

        recommendation = decision_result.recommendation
        final_purchase_qty = decision_result.purchase_qty
        if recommendation == 'BUY':
            if final_purchase_qty > 0:
                decision = 'BUY_NOW'
                buy_now_count += 1
            else:
                decision = 'DO_NOT_BUY'
                do_not_buy_count += 1
        elif recommendation == 'NO_BUY':
            decision = 'DO_NOT_BUY'
            do_not_buy_count += 1
        elif recommendation == 'REDISTRIBUTE':
            decision = 'REVIEW'
            redistribute_count += 1
        elif recommendation == 'BLOCKED':
            decision = 'DO_NOT_BUY'
            blocked_count += 1
        else:
            decision = 'REVIEW'
            review_count += 1

        risk_level = decision_result.risk_level
        reason_code = decision_result.reason_code
        broken_stock_flag = any(a.get('type') == 'BROKEN_STOCK' for a in sku_alerts)
        if broken_stock_flag:
            broken_stock_count += 1

        weeks_of_cover = total_stock / max(avg_weekly, 0.01) if avg_weekly > 0 else 9999
        model_used = 'SMA4'
        if lifecycle_status == 'SLOW':
            model_used = 'SMA12_PENALTY'
        elif lifecycle_status == 'NEW':
            model_used = 'CATEGORY_AVG'

        explain_bullets = generate_forecast_explanation(
            avg_weekly_demand=avg_weekly, horizon_demand=avg_weekly * horizon_weeks,
            total_stock=total_stock, weeks_of_cover=weeks_of_cover,
            lead_time_weeks=lead_time_weeks, safety_pct=safety_pct,
            lifecycle_status=lifecycle_status, alerts=sku_alerts,
            slow_stock_flagged=slow_stock_flagged, suggested_purchase=final_purchase_qty
        )

        item = ForecastBatchItem(
            batch_id=batch_id, product_id=pid, sku=str(sku),
            product_name=product.name, category=product.category or '',
            lifecycle_status=lifecycle_status, model_used=model_used,
            weekly_demand=round(avg_weekly, 2), total_stock=total_stock,
            suggested_purchase=final_purchase_qty, decision=decision,
            risk_level=risk_level, reason_summary=reason_code,
            explain_json=json.dumps(explain_bullets)
        )
        db.session.add(item)

        results.append({
            'sku': str(sku), 'product_name': product.name, 'category': product.category or '',
            'lifecycle_status': lifecycle_status, 'model_used': model_used,
            'weekly_demand': round(avg_weekly, 2), 'total_stock': total_stock,
            'suggested_purchase': final_purchase_qty, 'decision': decision,
            'recommendation': recommendation, 'risk_level': risk_level,
            'reason_code': reason_code, 'explanation': decision_result.explanation,
            'decision_path': decision_result.decision_path,
            'broken_stock_flag': broken_stock_flag, 'explain_bullets': explain_bullets
        })

    batch_run = ForecastBatchRun(
        batch_id=batch_id, created_by_user_id=current_user.id,
        params_json=json.dumps({'horizon_weeks': horizon_weeks,
                                'lead_time_weeks': lead_time_weeks, 'safety_pct': safety_pct}),
        total_skus=len(results), buy_now_count=buy_now_count,
        review_count=review_count, do_not_buy_count=do_not_buy_count
    )
    db.session.add(batch_run)
    db.session.commit()

    log_audit(action='forecast_v2.batch', status='success',
              message=f'Batch forecast completed: {len(results)} SKUs',
              run_id=batch_id,
              metadata={'total_skus': len(results), 'buy_now': buy_now_count,
                        'review': review_count + redistribute_count,
                        'do_not_buy': do_not_buy_count + blocked_count,
                        'blocked': blocked_count, 'redistribute': redistribute_count})

    return jsonify({
        'batch_id': batch_id, 'total_skus': len(results),
        'buy_now_count': buy_now_count, 'review_count': review_count + redistribute_count,
        'do_not_buy_count': do_not_buy_count + blocked_count,
        'broken_stock_count': broken_stock_count, 'blocked_count': blocked_count,
        'redistribute_count': redistribute_count, 'error_count': error_count,
        'results': results
    })


@bp.route('/api/forecast/batch/<batch_id>', methods=['GET'])
@login_required
@require_permission('forecast_v2:view')
def api_get_batch_forecast(batch_id):
    """Get batch forecast results with pagination."""
    page = request.args.get('page', 1, type=int)
    per_page = 10
    batch_run = ForecastBatchRun.query.filter_by(batch_id=batch_id).first()
    if not batch_run:
        return jsonify({"error": "Batch not found"}), 404
    items_q = ForecastBatchItem.query.filter_by(batch_id=batch_id).order_by(ForecastBatchItem.id)
    total = items_q.count()
    items = items_q.offset((page - 1) * per_page).limit(per_page).all()
    error_count = ForecastBatchItem.query.filter_by(batch_id=batch_id, decision='ERROR').count()
    return jsonify({
        'batch_id': batch_id, 'created_at': batch_run.created_at.isoformat(),
        'total_skus': batch_run.total_skus, 'buy_now_count': batch_run.buy_now_count,
        'review_count': batch_run.review_count, 'do_not_buy_count': batch_run.do_not_buy_count,
        'error_count': error_count, 'page': page, 'per_page': per_page,
        'total_pages': (total + per_page - 1) // per_page,
        'results': [{
            'sku': item.sku, 'product_name': item.product_name, 'category': item.category,
            'lifecycle_status': item.lifecycle_status, 'model_used': item.model_used,
            'weekly_demand': item.weekly_demand, 'total_stock': item.total_stock,
            'suggested_purchase': item.suggested_purchase, 'decision': item.decision,
            'risk_level': item.risk_level, 'reason_summary': item.reason_summary,
            'explain_bullets': item.get_explain()
        } for item in items]
    })


@bp.route('/forecast/batch/export/<batch_id>', methods=['GET'])
@login_required
@require_permission('forecast_v2:run')
def export_batch_forecast(batch_id):
    """Export batch forecast to Excel."""
    today = date.today()
    batch_run = ForecastBatchRun.query.filter_by(batch_id=batch_id).first()
    if not batch_run:
        flash('Batch no encontrado', 'warning')
        return redirect(url_for('forecast.purchase_forecast_v2'))

    items = ForecastBatchItem.query.filter_by(batch_id=batch_id).order_by(ForecastBatchItem.id).all()
    action_map = {'BUY_NOW': 'BUY', 'DO_NOT_BUY': 'NO_BUY', 'BLOCKED': 'BLOCKED', 'ERROR': 'ERROR'}
    data = []
    for item in items:
        explain_data = item.get_explain()
        reason_detail = explain_data[0] if explain_data else item.reason_summary
        data.append({
            'sku': str(item.sku), 'product_name': item.product_name or '',
            'category': item.category or '',
            'weekly_demand': round(item.weekly_demand or 0, 2),
            'total_stock': item.total_stock or 0,
            'suggested_purchase_qty': item.suggested_purchase or 0,
            'suggested_action': action_map.get(item.decision, 'REVIEW'),
            'reason_code': item.reason_summary or '', 'reason_detail': reason_detail or '',
            'lifecycle_status': item.lifecycle_status or '',
            'model_used': item.model_used or '', 'risk_level': item.risk_level or ''
        })

    df = pd.DataFrame(data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Batch Forecast')
    output.seek(0)
    filename = f"batch_forecast_{batch_id[:8]}_{today.strftime('%Y%m%d')}.xlsx"
    return send_file(output, as_attachment=True, download_name=filename,
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


@bp.route('/api/forecast/category', methods=['GET'])
@login_required
@require_permission('forecast_v2:view')
def api_forecast_category():
    """Category Forecast — aggregated demand forecast at category level."""
    category = request.args.get('category', '').strip()
    if not category:
        return jsonify({"error": "Category is required"}), 400

    try:
        horizon_weeks = int(request.args.get('horizon_weeks', 8))
    except ValueError:
        horizon_weeks = 8
    try:
        lead_time_weeks = float(request.args.get('lead_time_weeks', 4))
    except ValueError:
        lead_time_weeks = 4.0
    try:
        safety_pct = float(request.args.get('safety_pct', 0.10))
    except ValueError:
        safety_pct = 0.10

    store_filter = request.args.get('store', '').strip()
    store_id = None
    if store_filter:
        store_obj = Store.query.filter_by(name=store_filter).first()
        if store_obj:
            store_id = store_obj.id

    today = date.today()
    lookback_start = today - timedelta(weeks=8)

    demand_q = db.session.query(
        SalesWeeklyAgg.week_start,
        func.sum(SalesWeeklyAgg.units).label('units')
    ).filter(SalesWeeklyAgg.category == category,
             SalesWeeklyAgg.week_start >= lookback_start)
    if store_id:
        demand_q = demand_q.filter(SalesWeeklyAgg.store_id == store_id)
    demand_rows = (demand_q.group_by(SalesWeeklyAgg.week_start)
                   .order_by(SalesWeeklyAgg.week_start).all())

    weekly_demand = round(estimate_weekly_demand([r.units for r in demand_rows]), 1)
    horizon_demand = round(weekly_demand * horizon_weeks)

    category_product_ids = [
        pid for (pid,) in db.session.query(Product.id).filter(Product.category == category).all()
    ]
    stock_cd = sum(get_cd_operational_stock_bulk(product_ids=category_product_ids).values())

    store_ids = [store_id] if store_id else None
    stock_stores = sum(
        get_store_operational_stock_bulk(store_ids=store_ids, product_ids=category_product_ids).values()
    )
    total_stock = stock_cd + stock_stores

    safety_stock = round(weekly_demand * lead_time_weeks * safety_pct)
    lead_time_demand = round(weekly_demand * lead_time_weeks)
    raw_deficit = horizon_demand + safety_stock - total_stock
    deficit = max(0, raw_deficit)
    coverage_weeks = round(total_stock / weekly_demand, 1) if weekly_demand > 0 else 999

    recent_cutoff = today - timedelta(days=30)
    recent_cat_sales = db.session.query(func.sum(SalesWeeklyAgg.units)).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.week_start >= recent_cutoff
    ).scalar() or 0
    has_recent_sales = recent_cat_sales > 0

    decision_result = forecast_decision_engine(
        sku=f"CAT:{category}", avg_weekly_demand=weekly_demand,
        total_stock=int(total_stock), lead_time_weeks=lead_time_weeks,
        safety_pct=safety_pct, horizon_weeks=horizon_weeks,
        alerts=[], lifecycle_status='ACTIVE', slow_stock_flagged=False,
        has_recent_sales=has_recent_sales, category_demand_fallback=None
    )

    recommendation = decision_result.recommendation
    purchase_required_qty = max(0, deficit)
    if recommendation == 'BUY':
        decision = 'BUY_NOW' if purchase_required_qty > 0 else 'DO_NOT_BUY'
    elif recommendation == 'NO_BUY':
        decision = 'DO_NOT_BUY'
    elif recommendation == 'REDISTRIBUTE':
        decision = 'REVIEW'
    else:
        decision = 'REVIEW'
    risk_level = decision_result.risk_level
    reason_code = decision_result.reason_code
    explanation = decision_result.explanation

    redistribute_potential = 0
    purchase_required = deficit
    if stock_stores > 0 and stock_cd < deficit:
        store_qtys = [
            qty for qty in get_store_operational_stock_bulk(product_ids=category_product_ids).values()
            if qty > 0
        ]
        if store_qtys:
            max_qty = max(store_qtys)
            avg_qty = sum(store_qtys) / len(store_qtys)
            imbalance = max_qty - avg_qty
            if imbalance > 0:
                redistribute_potential = min(int(imbalance * 0.5), deficit)
                purchase_required = max(0, deficit - redistribute_potential)

    explain_bullets = [
        f"Demanda semanal promedio (8 sem): {weekly_demand:,.0f} unidades",
        f"Demanda horizonte ({horizon_weeks} sem): {horizon_demand:,.0f} unidades",
        f"Stock actual: {total_stock:,.0f} (CD: {stock_cd:,.0f} + Tiendas: {stock_stores:,.0f})",
        f"Cobertura actual: {coverage_weeks:.1f} semanas",
        f"Stock de seguridad ({int(safety_pct*100)}%): {safety_stock:,.0f} unidades",
    ]
    if deficit > 0:
        explain_bullets.append(f"Déficit proyectado: {deficit:,.0f} unidades")
    else:
        explain_bullets.append("Stock suficiente para el horizonte seleccionado")

    next_action = "Mantener inventario actual"
    if decision == "BUY_NOW":
        if redistribute_potential > 0:
            next_action = f"Redistribuir primero (~{redistribute_potential:,.0f} u), luego comprar {purchase_required:,.0f} u"
        else:
            next_action = f"Comprar {purchase_required:,.0f} unidades"
    elif decision == "REVIEW":
        if redistribute_potential > 0:
            next_action = f"Evaluar redistribución (~{redistribute_potential:,.0f} u) antes de decidir compra"
        else:
            next_action = f"Revisar necesidad de compra: {deficit:,.0f} u de déficit potencial"
    explain_bullets.append(f"Acción recomendada: {next_action}")

    sku_count = Product.query.filter_by(category=category).count()
    category_products = Product.query.filter_by(category=category).all()
    top_shortage_skus = []

    if category_products:
        product_ids = [p.id for p in category_products]
        product_map = {p.id: p for p in category_products}

        demand_4w_start = today - timedelta(weeks=4)
        sku_demand_q = (
            db.session.query(SalesWeeklyAgg.product_id,
                             func.sum(SalesWeeklyAgg.units).label('units_4w'))
            .filter(SalesWeeklyAgg.product_id.in_(product_ids),
                    SalesWeeklyAgg.week_start >= demand_4w_start)
            .group_by(SalesWeeklyAgg.product_id).all()
        )
        sku_demand_map = {r.product_id: r.units_4w or 0 for r in sku_demand_q}

        sku_cd_map = get_cd_operational_stock_bulk(product_ids=product_ids)

        sku_store_map = defaultdict(int)
        store_ids = [store_id] if store_id else None
        for (_sid, pid), qty in get_store_operational_stock_bulk(store_ids=store_ids, product_ids=product_ids).items():
            sku_store_map[pid] += qty

        norm_alerts = compute_alerts_normalized()
        breakage_skus = {a.sku_id.upper() for a in norm_alerts if a.alert_type == 'BREAKAGE'}

        sku_risk_data = []
        for pid in product_ids:
            p = product_map[pid]
            demand_4w = sku_demand_map.get(pid, 0)
            wkly = demand_4w / 4.0 if demand_4w > 0 else 0
            cd_s = sku_cd_map.get(pid, 0)
            st_s = sku_store_map.get(pid, 0)
            total_sku = cd_s + st_s
            has_breakage = p.sku.upper() in breakage_skus
            if wkly <= 0 and total_sku == 0:
                continue
            woc = total_sku / max(wkly, 0.01) if wkly > 0 else 999
            risk_score = (100 if has_breakage else 0) + (50 if woc < 2 else 20 if woc < 4 else 0) + min(wkly, 50)
            if risk_score > 0:
                sku_risk_data.append({
                    'sku': p.sku, 'product_name': p.name or '',
                    'weekly_demand': round(wkly, 1), 'total_stock': int(total_sku),
                    'woc': round(woc, 1), 'has_breakage': has_breakage, 'risk_score': risk_score
                })
        sku_risk_data.sort(key=lambda x: x['risk_score'], reverse=True)
        top_shortage_skus = sku_risk_data[:10]

    forecast_logger.info(f"[CAT:{category}] Path: {decision_result.decision_path} | Decision: {decision}")

    return jsonify({
        'category': category, 'sku_count': sku_count, 'weekly_demand': weekly_demand,
        'horizon_weeks': horizon_weeks, 'horizon_demand': horizon_demand,
        'lead_time_weeks': lead_time_weeks, 'safety_pct': safety_pct,
        'safety_stock': safety_stock, 'stock_cd': stock_cd, 'stock_stores': stock_stores,
        'total_stock': int(total_stock), 'coverage_weeks': coverage_weeks,
        'deficit': deficit, 'redistribute_potential': redistribute_potential,
        'purchase_required': purchase_required, 'decision': decision,
        'recommendation': recommendation, 'risk_level': risk_level,
        'reason_code': reason_code, 'explanation': explanation,
        'decision_path': decision_result.decision_path, 'next_action': next_action,
        'explain_bullets': explain_bullets, 'top_shortage_skus': top_shortage_skus
    })


@bp.route('/api/forecast/category/batch', methods=['POST'])
@login_required
@require_permission('forecast_v2:run')
def api_forecast_category_batch():
    """Category Batch Forecast — run forecast for multiple categories."""
    today = date.today()
    try:
        horizon_weeks = int(request.form.get('horizon_weeks', 8))
    except ValueError:
        horizon_weeks = 8
    try:
        lead_time_weeks = float(request.form.get('lead_time_weeks', 4))
    except ValueError:
        lead_time_weeks = 4.0
    try:
        safety_pct = float(request.form.get('safety_pct', 0.10))
    except ValueError:
        safety_pct = 0.10

    category_list = []
    if 'file' in request.files and request.files['file'].filename:
        file = request.files['file']
        try:
            df = pd.read_csv(file) if file.filename.endswith('.csv') else pd.read_excel(file)
            cat_col = next((c for c in df.columns
                            if c.lower() in ['category', 'categoria', 'categoría', 'cat']), None)
            if cat_col is None and len(df.columns) > 0:
                cat_col = df.columns[0]
            if cat_col:
                category_list = [str(c).strip() for c in df[cat_col].dropna().tolist() if str(c).strip()]
        except Exception as e:
            return jsonify({"error": f"Error reading file: {str(e)}"}), 400

    text_input = request.form.get('categories_text', '').strip()
    if text_input:
        category_list.extend([c.strip() for c in text_input.replace(',', '\n').split('\n') if c.strip()])

    category_list = list(dict.fromkeys(category_list))[:50]
    if not category_list:
        return jsonify({"error": "No categories provided"}), 400

    lookback_start = today - timedelta(weeks=8)
    weekly_demand_data = (
        db.session.query(SalesWeeklyAgg.category, SalesWeeklyAgg.week_start,
                         func.sum(SalesWeeklyAgg.units).label('units'))
        .filter(SalesWeeklyAgg.category.in_(category_list),
                SalesWeeklyAgg.week_start >= lookback_start)
        .group_by(SalesWeeklyAgg.category, SalesWeeklyAgg.week_start)
        .order_by(SalesWeeklyAgg.week_start).all()
    )
    weekly_units_by_category = defaultdict(list)
    for row in weekly_demand_data:
        weekly_units_by_category[row.category].append(row.units)

    products_by_category = db.session.query(Product.id, Product.category).filter(
        Product.category.in_(category_list)
    ).all()
    category_by_pid = {pid: cat for pid, cat in products_by_category}
    all_cat_product_ids = list(category_by_pid.keys())

    cd_map = defaultdict(int)
    for pid, qty in get_cd_operational_stock_bulk(product_ids=all_cat_product_ids).items():
        cat = category_by_pid.get(pid)
        if cat:
            cd_map[cat] += qty

    store_map = defaultdict(int)
    for (_sid, pid), qty in get_store_operational_stock_bulk(product_ids=all_cat_product_ids).items():
        cat = category_by_pid.get(pid)
        if cat:
            store_map[cat] += qty

    results = []
    buy_now_count = review_count = do_not_buy_count = 0

    for cat in category_list:
        weekly_demand = round(estimate_weekly_demand(weekly_units_by_category.get(cat, [])), 1)
        horizon_demand = round(weekly_demand * horizon_weeks)
        stock_cd = cd_map.get(cat, 0)
        stock_stores = store_map.get(cat, 0)
        total_stock = stock_cd + stock_stores
        safety_stock = round(weekly_demand * lead_time_weeks * safety_pct)
        deficit = max(0, horizon_demand + safety_stock - total_stock)
        coverage_weeks_cat = round(total_stock / weekly_demand, 1) if weekly_demand > 0 else 999

        decision_result = forecast_decision_engine(
            sku=f"CAT:{cat}", avg_weekly_demand=weekly_demand,
            total_stock=int(total_stock), lead_time_weeks=lead_time_weeks,
            safety_pct=safety_pct, horizon_weeks=horizon_weeks,
            alerts=[], lifecycle_status='ACTIVE', slow_stock_flagged=False,
            has_recent_sales=weekly_demand > 0, category_demand_fallback=None
        )
        recommendation = decision_result.recommendation
        final_qty = decision_result.purchase_qty
        if recommendation == 'BUY':
            if final_qty > 0:
                decision = 'BUY_NOW'
                buy_now_count += 1
            else:
                decision = 'DO_NOT_BUY'
                do_not_buy_count += 1
        elif recommendation == 'NO_BUY':
            decision = 'DO_NOT_BUY'
            do_not_buy_count += 1
        else:
            decision = 'REVIEW'
            review_count += 1

        results.append({
            'category': cat, 'weekly_demand': weekly_demand,
            'total_stock': int(total_stock), 'deficit': deficit,
            'coverage_weeks': coverage_weeks_cat, 'decision': decision,
            'recommendation': recommendation, 'reason_code': decision_result.reason_code,
            'explanation': decision_result.explanation,
            'decision_path': decision_result.decision_path,
            'risk_level': decision_result.risk_level
        })

    return jsonify({
        'total': len(results), 'buy_now_count': buy_now_count,
        'review_count': review_count, 'do_not_buy_count': do_not_buy_count,
        'results': results
    })


@bp.route('/export_cd_remanente', methods=['GET'])
@login_required
@require_permission('distribution:export')
def export_cd_remanente():
    """Exporta a Excel el remanente de CD solo de los SKUs usados en una corrida específica."""
    today = date.today()
    run_id = request.args.get("run_id", "").strip()
    if not run_id:
        latest_run = (
            PredictionRun.query
            .filter(PredictionRun.run_id.isnot(None))
            .filter(PredictionRun.run_id != "")
            .filter(PredictionRun.run_type == 'distribution')
            .order_by(PredictionRun.created_at.desc())
            .first()
        )
        run_id = latest_run.run_id if latest_run else None

    if not run_id:
        df_empty = pd.DataFrame([{
            "SKU": "", "Producto": "", "Stock CD disponible": "",
            "Corrida": "", "Fecha": today.strftime("%Y-%m-%d"),
        }])
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df_empty.to_excel(writer, index=False, sheet_name="Remanente")
        output.seek(0)
        return send_file(output, as_attachment=True,
                         download_name=f"remanente_cd_{today.strftime('%Y%m%d')}.xlsx",
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    preds = (db.session.query(Prediction.product_id)
             .filter(Prediction.run_id == run_id).distinct().all())
    product_ids = [p.product_id for p in preds]

    cd_operational = get_cd_operational_stock_bulk(product_ids=product_ids)
    products = (
        db.session.query(Product)
        .filter(Product.id.in_(product_ids))
        .order_by(Product.sku.asc())
        .all()
    )

    data = [{"SKU": prod.sku, "Producto": prod.name,
              "Stock CD disponible": cd_operational.get(prod.id, 0),
              "Corrida": run_id[:8], "Fecha": today.strftime("%Y-%m-%d")}
            for prod in products]

    if not data:
        data.append({"SKU": "", "Producto": "", "Stock CD disponible": "",
                     "Corrida": run_id[:8] if run_id else "", "Fecha": today.strftime("%Y-%m-%d")})

    df = pd.DataFrame(data)
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Remanente")
    output.seek(0)
    run_id_short = run_id[:8] if run_id else "norun"
    return send_file(
        output, as_attachment=True,
        download_name=f"FastDSO_CD_Remainder_{run_id_short}_{today.strftime('%Y%m%d')}.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
