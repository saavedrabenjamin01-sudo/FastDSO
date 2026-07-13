"""
Blueprint redistribución tienda-a-tienda FastDSO.

Rutas:
  /rebalancing                            — sugerencias store-to-store (GET/POST)
  /export_rebalancing                     — exportar sugerencias a Excel
  /rebalancing/manual/validate            — validar items CSV/paste (POST)
  /rebalancing/manual/add                 — agregar items al plan (POST)
  /rebalancing/manual/items               — listar items del plan (GET)
  /rebalancing/manual/clear               — limpiar plan (POST)
  /rebalancing/manual/export              — exportar plan a Excel (GET)
  /rebalancing/manual/remove/<id>         — eliminar item del plan (POST)
  /rebalancing/manual/calculate           — calcular cantidades asistido (POST)
  /rebalancing/manual/save                — guardar plan calculado (POST)
  /rebalancing/manual/export-calculated   — exportar plan calculado a Excel (POST)
"""
import csv
import io
import json
import logging
import math
import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta
from io import BytesIO

import pandas as pd
from flask import (Blueprint, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from flask_login import current_user, login_required
from sqlalchemy import func

from extensions import db
from models import (
    ManualTransferItem, ManualTransferRun, Product,
    RebalanceRun, RebalanceSuggestion, SalesWeeklyAgg,
    StockSnapshot, Store,
)
from utils import (
    get_analysis_end_date,
    get_simulation_results,
    get_store_operational_stock_bulk,
    has_active_simulation,
    log_audit,
    normalize_sku,
    require_permission,
    store_simulation_results,
)
from blueprints.inventory import SLOW_STOCK_PARAMS

logger = logging.getLogger(__name__)
alerts_logger = logging.getLogger('alerts_layer')

bp = Blueprint('rebalancing', __name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REBALANCING_MAX_ROWS = 2000
REBALANCING_MAX_UNITS_PER_SKU_PER_DEST = 20

# Umbrales WOC compartidos con el módulo de Stock Lento (blueprints.inventory.SLOW_STOCK_PARAMS)
# para evitar que ambos motores diverjan silenciosamente.
REBAL_WOC_MIN = SLOW_STOCK_PARAMS['MIN_WOC']
REBAL_WOC_TARGET = SLOW_STOCK_PARAMS['TARGET_RECEIVER_WOC']
REBAL_WOC_MAX = SLOW_STOCK_PARAMS['MAX_WOC']
REBAL_DONOR_FLOOR = SLOW_STOCK_PARAMS['DONOR_FLOOR']
REBAL_MIN_TRANSFER_QTY = SLOW_STOCK_PARAMS['MIN_TRANSFER_QTY']


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def get_category_list():
    """Retorna lista de categorías distintas desde la tabla Product."""
    categories = (
        db.session.query(Product.category)
        .filter(Product.category.isnot(None))
        .filter(Product.category != '')
        .distinct()
        .order_by(Product.category)
        .all()
    )
    return [c[0] for c in categories]


def fetch_category_skus(category, top_n=None, weeks_window=4):
    """
    Retorna IDs de producto para una categoría, opcionalmente limitado al Top N
    por demanda total.  Usa SalesWeeklyAgg como fuente de señal de demanda.
    Retorna lista de product_ids ordenada por demanda descendente.
    """
    if not category:
        return []

    analysis_end = get_analysis_end_date()
    window_start = analysis_end - timedelta(days=weeks_window * 7)
    window_start = window_start - timedelta(days=window_start.weekday())

    product_ids = [p.id for p in Product.query.filter(Product.category == category).all()]
    if not product_ids:
        return []

    demand_q = (
        db.session.query(
            SalesWeeklyAgg.product_id,
            db.func.sum(SalesWeeklyAgg.units).label('total_units')
        )
        .filter(
            SalesWeeklyAgg.product_id.in_(product_ids),
            SalesWeeklyAgg.week_start >= window_start
        )
        .group_by(SalesWeeklyAgg.product_id)
        .order_by(db.desc('total_units'))
        .all()
    )

    ranked_pids = [row[0] for row in demand_q]
    pids_without_sales = [pid for pid in product_ids if pid not in ranked_pids]
    ranked_pids.extend(pids_without_sales)

    if top_n and top_n > 0:
        ranked_pids = ranked_pids[:top_n]

    return ranked_pids


def compute_rebalancing_suggestions(
    weeks_window=4,
    target_woc_min=REBAL_WOC_MIN,
    target_woc_target=REBAL_WOC_TARGET,
    target_woc_max=REBAL_WOC_MAX,
    retain_woc=4.0,
    stock_floor=REBAL_DONOR_FLOOR,
    min_transfer_qty=REBAL_MIN_TRANSFER_QTY,
    store_filter=None,
    scope='sku',
    destination='one',
    category=None,
    top_n=None,
    product_ids_filter=None,
    include_held=False,
    cooldown_days=14
):
    """
    Calcula sugerencias de redistribución tienda-a-tienda con trazabilidad completa.

    Retorna dict con claves:
    - suggestions: lista de dicts de transferencia
    - no_need: lista de {product_id, sku, name, category, reason} para SKUs balanceados
    - excluded: lista de {product_id, sku, name, category, reason_code, detail} para SKUs filtrados
    - scope_stats: {total_scope, suggested, no_need, excluded, truncated_by_top_n}
    """
    from blueprints.inventory import get_redistribution_candidates

    no_need = []
    excluded = []
    truncated_by_top_n = []

    sales_agg_count = db.session.query(db.func.count(SalesWeeklyAgg.id)).scalar() or 0
    if sales_agg_count == 0:
        logger.warning("Redistribution: No SalesWeeklyAgg data available")
        return {
            'suggestions': [],
            'no_need': [],
            'excluded': [],
            'scope_stats': {
                'total_scope': 0, 'suggested': 0,
                'no_need': 0, 'excluded': 0, 'truncated_by_top_n': 0
            }
        }

    alert_candidates = get_redistribution_candidates()
    alert_sources = {(s['sku'], s['store_id']): s for s in alert_candidates['sources']}
    alert_destinations = {(d['sku'], d['store_id']): d for d in alert_candidates['destinations']}

    alerts_logger.info(
        f"Redistribution: {len(alert_sources)} OVERSTOCK sources, "
        f"{len(alert_destinations)} BREAKAGE destinations from alerts"
    )

    analysis_end = get_analysis_end_date()
    window_start_week = analysis_end - timedelta(days=weeks_window * 7)
    window_start_week = window_start_week - timedelta(days=window_start_week.weekday())

    logger.info(
        f"Redistribution using SalesWeeklyAgg from {window_start_week} to {analysis_end}, "
        f"scope={scope}, destination={destination}"
    )

    full_category_pids = None
    if scope == 'category' and category:
        full_category_pids = fetch_category_skus(category, top_n=None, weeks_window=weeks_window)
        if not full_category_pids:
            logger.warning(f"Redistribution: No SKUs found for category {category}")
            return {
                'suggestions': [],
                'no_need': [],
                'excluded': [],
                'scope_stats': {
                    'total_scope': 0, 'suggested': 0,
                    'no_need': 0, 'excluded': 0, 'truncated_by_top_n': 0
                }
            }
        if top_n and top_n > 0 and len(full_category_pids) > top_n:
            target_product_ids = full_category_pids[:top_n]
            truncated_pids = full_category_pids[top_n:]
        else:
            target_product_ids = full_category_pids
            truncated_pids = []
        logger.info(
            f"Redistribution: Category '{category}' scope with {len(target_product_ids)} SKUs "
            f"(truncated {len(truncated_pids)} by top_n)"
        )
    elif product_ids_filter:
        target_product_ids = product_ids_filter
        truncated_pids = []
    else:
        target_product_ids = None
        truncated_pids = []

    all_products_lookup = {}
    if target_product_ids:
        for p in Product.query.filter(Product.id.in_(target_product_ids)).all():
            all_products_lookup[p.id] = p
    else:
        for p in Product.query.all():
            all_products_lookup[p.id] = p

    for pid in truncated_pids:
        p = all_products_lookup.get(pid) or Product.query.get(pid)
        excluded.append({
            'product_id': pid,
            'sku': p.sku if p else str(pid),
            'name': p.name if p else '?',
            'category': p.category if p else None,
            'reason_code': 'TOP_N_TRUNCATION',
            'detail': f'SKU fuera del Top {top_n} por demanda en categoría',
            'stock_donors': 0, 'stock_receivers': 0, 'has_sales': False
        })

    op_stock_raw = get_store_operational_stock_bulk(product_ids=target_product_ids)

    stock_map = {}
    stores_per_product_stock = defaultdict(set)
    if op_stock_raw:
        for (sid, pid), qty in op_stock_raw.items():
            stock_map[(pid, sid)] = qty
            stores_per_product_stock[pid].add(sid)

    sales_query = db.session.query(
        SalesWeeklyAgg.product_id,
        SalesWeeklyAgg.store_id,
        db.func.sum(SalesWeeklyAgg.units).label('total_units'),
        db.func.count(db.func.distinct(SalesWeeklyAgg.week_start)).label('weeks_count')
    ).filter(SalesWeeklyAgg.week_start >= window_start_week)

    if target_product_ids:
        sales_query = sales_query.filter(SalesWeeklyAgg.product_id.in_(target_product_ids))

    sales_q = sales_query.group_by(
        SalesWeeklyAgg.product_id, SalesWeeklyAgg.store_id
    ).all()

    sales_rate_map = {}
    stores_per_product_sales = defaultdict(set)
    for pid, sid, total_units, weeks_count in sales_q:
        rate = total_units / max(weeks_count, 1)
        sales_rate_map[(pid, sid)] = rate
        stores_per_product_sales[pid].add(sid)

    held_product_ids = set()
    product_info = {}
    for pid, p in all_products_lookup.items():
        if p.is_on_hold and not include_held:
            held_product_ids.add(p.id)
            continue
        product_info[p.id] = (p.sku, p.name, p.category)

    if held_product_ids:
        log_audit(
            action='redistribution.held_skus_excluded',
            status='success',
            message=f'Excluded {len(held_product_ids)} held SKUs from redistribution',
            metadata={'count': len(held_product_ids)}
        )
        for pid in held_product_ids:
            p = all_products_lookup.get(pid)
            excluded.append({
                'product_id': pid,
                'sku': p.sku if p else str(pid),
                'name': p.name if p else '?',
                'category': p.category if p else None,
                'reason_code': 'HELD_SKU',
                'detail': 'SKU bloqueado (Hold)',
                'stock_donors': 0, 'stock_receivers': 0, 'has_sales': False
            })

    store_info = {s.id: s.name for s in Store.query.all()}

    if target_product_ids:
        scope_product_ids = set(target_product_ids)
    else:
        scope_product_ids = (
            set(stores_per_product_stock.keys())
            | set(stores_per_product_sales.keys())
            | set(all_products_lookup.keys())
        )

    missing_product_pids = scope_product_ids - set(all_products_lookup.keys())
    for pid in missing_product_pids:
        excluded.append({
            'product_id': pid,
            'sku': str(pid),
            'name': '?',
            'category': None,
            'reason_code': 'NO_PRODUCT_MATCH',
            'detail': 'product_id no encontrado en tabla Product',
            'stock_donors': 0, 'stock_receivers': 0, 'has_sales': False
        })

    eligible_products = (
        (scope_product_ids - held_product_ids - missing_product_pids)
        & set(product_info.keys())
    )

    suggestions = []
    suggested_pids = set()
    no_need_pids = set()
    max_rows_overflow_pids = set()
    hit_max_rows = False

    donor_available = {}
    donor_on_hand_map = {}
    donor_retain_map = {}

    for pid in eligible_products:
        stores_for_pid = (
            stores_per_product_stock.get(pid, set())
            | stores_per_product_sales.get(pid, set())
        )

        sku_str = product_info.get(pid, ('?', '?', None))[0]
        prod_name = product_info.get(pid, ('?', '?', None))[1]
        prod_cat = product_info.get(pid, ('?', '?', None))[2]

        if not stores_for_pid:
            has_stock = pid in stores_per_product_stock
            has_sales = pid in stores_per_product_sales
            if not has_stock and not has_sales:
                excluded.append({
                    'product_id': pid, 'sku': sku_str, 'name': prod_name, 'category': prod_cat,
                    'reason_code': 'NO_STORE_DATA',
                    'detail': 'Sin datos de stock ni ventas en tiendas',
                    'stock_donors': 0, 'stock_receivers': 0, 'has_sales': False
                })
                continue

        store_data = []
        for sid in stores_for_pid:
            stock = stock_map.get((pid, sid), 0)
            rate = sales_rate_map.get((pid, sid), 0)
            woc = stock / max(rate, 0.01)
            store_data.append({'store_id': sid, 'stock': stock, 'rate': rate, 'woc': woc})

        total_stock = sum(sd['stock'] for sd in store_data)
        total_rate = sum(sd['rate'] for sd in store_data)

        if total_stock == 0 and total_rate == 0:
            excluded.append({
                'product_id': pid, 'sku': sku_str, 'name': prod_name, 'category': prod_cat,
                'reason_code': 'ZERO_DEMAND',
                'detail': 'Stock total y ventas totales = 0 en todas las tiendas',
                'stock_donors': 0, 'stock_receivers': 0, 'has_sales': False
            })
            continue

        receivers = []
        for sd in store_data:
            is_breakage_dest = (sku_str, sd['store_id']) in alert_destinations

            if sd['rate'] > 0 and sd['woc'] < target_woc_min:
                need = max(math.ceil(target_woc_target * sd['rate']) - sd['stock'], 0)
                if need > 0:
                    priority_boost = 100 if is_breakage_dest else 0
                    receivers.append({
                        **sd,
                        'need': need,
                        'priority': (priority_boost + sd['rate'], -sd['woc']),
                        'alert_flagged': is_breakage_dest
                    })
            elif is_breakage_dest and sd['stock'] == 0:
                need = max(math.ceil(target_woc_target * max(sd['rate'], 0.5)), 1)
                receivers.append({
                    **sd,
                    'need': need,
                    'priority': (100 + max(sd['rate'], 0.5), 0),
                    'alert_flagged': True
                })
                alerts_logger.info(
                    f"[{sku_str}] Redistribution: BREAKAGE alert adds receiver store_id={sd['store_id']}"
                )

        def receiver_sort_key(x):
            p = x.get('priority')
            sid = x.get('store_id', 0)
            if isinstance(p, tuple):
                return (
                    float(p[0]) if p[0] is not None else 0.0,
                    float(p[1]) if len(p) > 1 and p[1] is not None else 0.0,
                    sid
                )
            return (float(p) if p is not None else 0.0, 0.0, sid)

        receivers.sort(key=receiver_sort_key, reverse=True)

        donors = []
        for sd in store_data:
            is_overstock_source = (sku_str, sd['store_id']) in alert_sources

            if sd['woc'] > target_woc_max or is_overstock_source:
                keep_units = max(math.ceil(retain_woc * sd['rate']), stock_floor)
                give_units = max(sd['stock'] - keep_units, 0)

                da_key = (sd['store_id'], pid)
                if da_key not in donor_available:
                    donor_available[da_key] = give_units
                    donor_on_hand_map[da_key] = sd['stock']
                    donor_retain_map[da_key] = keep_units

                if donor_available[da_key] > 0:
                    priority_boost = 100 if is_overstock_source else 0
                    donors.append({
                        **sd,
                        'give': donor_available[da_key],
                        'keep_units': keep_units,
                        'priority': priority_boost + donor_available[da_key],
                        'alert_flagged': is_overstock_source,
                        'da_key': da_key
                    })
                    if is_overstock_source:
                        alerts_logger.info(
                            f"[{sku_str}] Redistribution: OVERSTOCK alert adds donor store_id={sd['store_id']}"
                        )

        def donor_sort_key(x):
            p = x.get('priority')
            if p is None:
                p = x.get('give', 0)
            sid = x.get('store_id', 0)
            return (float(p) if p is not None else 0.0, sid)

        donors.sort(key=donor_sort_key, reverse=True)

        if not receivers and not donors:
            no_need.append({
                'product_id': pid, 'sku': sku_str, 'name': prod_name, 'category': prod_cat,
                'reason': 'Todas las tiendas dentro de rango WOC',
                'total_stock': total_stock, 'total_rate': round(total_rate, 2)
            })
            no_need_pids.add(pid)
            continue

        if not receivers:
            no_need.append({
                'product_id': pid, 'sku': sku_str, 'name': prod_name, 'category': prod_cat,
                'reason': f'Sin tiendas receptoras (WOC >= {target_woc_min} en todas)',
                'total_stock': total_stock, 'total_rate': round(total_rate, 2)
            })
            no_need_pids.add(pid)
            continue

        if not donors:
            no_need.append({
                'product_id': pid, 'sku': sku_str, 'name': prod_name, 'category': prod_cat,
                'reason': f'Sin tiendas donadoras (WOC <= {target_woc_max} en todas)',
                'total_stock': total_stock, 'total_rate': round(total_rate, 2)
            })
            no_need_pids.add(pid)
            continue

        if hit_max_rows:
            max_rows_overflow_pids.add(pid)
            continue

        pid_had_suggestion = False
        for receiver in receivers:
            if destination == 'one' and store_filter and store_info.get(receiver['store_id']) != store_filter:
                continue

            remaining_need = min(receiver['need'], REBALANCING_MAX_UNITS_PER_SKU_PER_DEST)
            for donor in donors:
                if remaining_need <= 0:
                    break

                da_key = donor['da_key']
                current_avail = donor_available.get(da_key, 0)
                if current_avail <= 0:
                    continue
                if donor['store_id'] == receiver['store_id']:
                    continue

                transfer = min(remaining_need, current_avail, REBALANCING_MAX_UNITS_PER_SKU_PER_DEST)

                is_extreme = receiver['woc'] < 0.5
                if transfer < min_transfer_qty and not is_extreme:
                    continue

                alert_priority = receiver.get('alert_flagged', False) or donor.get('alert_flagged', False)
                score = receiver['rate'] * 10 + (target_woc_min - receiver['woc']) * 5
                if alert_priority:
                    score += 50

                reason = f"WOC {receiver['woc']:.1f} < {target_woc_min}, rate {receiver['rate']:.1f}/wk"
                if receiver.get('alert_flagged'):
                    reason = f"[BREAKAGE] {reason}"
                elif donor.get('alert_flagged'):
                    reason = f"[OVERSTOCK] {reason}"

                prod_info = product_info.get(pid, ('?', '?', None))
                on_hand = donor_on_hand_map.get(da_key, donor['stock'])
                retain = donor_retain_map.get(da_key, donor.get('keep_units', 0))
                suggestions.append({
                    'product_id': pid,
                    'sku': prod_info[0],
                    'name': prod_info[1],
                    'category': prod_info[2] if len(prod_info) > 2 else None,
                    'from_store_id': donor['store_id'],
                    'from_store': store_info.get(donor['store_id'], '?'),
                    'to_store_id': receiver['store_id'],
                    'to_store': store_info.get(receiver['store_id'], '?'),
                    'qty': transfer,
                    'sales_rate_to': receiver['rate'],
                    'woc_from': donor['woc'],
                    'woc_to': receiver['woc'],
                    'score': score,
                    'reason': reason,
                    'alert_flagged': alert_priority,
                    'donor_on_hand': on_hand,
                    'donor_retain': retain,
                })
                pid_had_suggestion = True

                remaining_need -= transfer
                donor_available[da_key] -= transfer
                donor['give'] = donor_available[da_key]

                if len(suggestions) >= REBALANCING_MAX_ROWS:
                    logger.warning(f"Redistribution: Hit MAX_ROWS limit ({REBALANCING_MAX_ROWS})")
                    hit_max_rows = True
                    break

            if hit_max_rows:
                break

        if pid_had_suggestion:
            suggested_pids.add(pid)
        elif not hit_max_rows:
            if destination == 'one' and store_filter:
                filter_reason = f'Tienda filtro "{store_filter}" no es receptora'
            else:
                filter_reason = f'Transferencias < mín {min_transfer_qty} unidades'
            no_need.append({
                'product_id': pid, 'sku': sku_str, 'name': prod_name, 'category': prod_cat,
                'reason': f'Donantes/receptores existen pero sin match viable: {filter_reason}',
                'total_stock': total_stock, 'total_rate': round(total_rate, 2)
            })
            no_need_pids.add(pid)

    for pid in max_rows_overflow_pids:
        info = product_info.get(pid, ('?', '?', None))
        excluded.append({
            'product_id': pid,
            'sku': info[0],
            'name': info[1],
            'category': info[2] if len(info) > 2 else None,
            'reason_code': 'MAX_ROWS_LIMIT',
            'detail': f'Límite de {REBALANCING_MAX_ROWS} filas alcanzado antes de procesar este SKU',
            'stock_donors': 0, 'stock_receivers': 0,
            'has_sales': pid in stores_per_product_sales
        })

    # Validation pass: ensure no donor gives more than available
    agg_check = defaultdict(lambda: {'total_assigned': 0, 'on_hand': 0, 'retain': 0})
    for s in suggestions:
        agg_key = (s['from_store_id'], s['product_id'])
        agg_check[agg_key]['total_assigned'] += s['qty']
        agg_check[agg_key]['on_hand'] = s.get('donor_on_hand', 0)
        agg_check[agg_key]['retain'] = s.get('donor_retain', 0)

    for agg_key, vals in agg_check.items():
        available = vals['on_hand'] - vals['retain']
        if vals['total_assigned'] > available:
            logger.error(
                f"[REBAL VALIDATION FAIL] donor=({agg_key}) assigned={vals['total_assigned']} "
                f"> available={available} (on_hand={vals['on_hand']} retain={vals['retain']})"
            )
            overflow = vals['total_assigned'] - available
            for s in reversed(suggestions):
                if (s['from_store_id'], s['product_id']) == agg_key and overflow > 0:
                    reduce_by = min(s['qty'], overflow)
                    s['qty'] -= reduce_by
                    overflow -= reduce_by

    suggestions = [s for s in suggestions if s['qty'] > 0]

    # Cooldown anti ping-pong: suprimir sugerencias que reviertan una transferencia
    # reciente (mismo SKU, par de tiendas invertido) dentro de la ventana configurada.
    if cooldown_days and cooldown_days > 0 and suggestions:
        cooldown_cutoff = datetime.utcnow() - timedelta(days=cooldown_days)
        recent_transfers = (
            db.session.query(
                RebalanceSuggestion.product_id,
                RebalanceSuggestion.from_store_id,
                RebalanceSuggestion.to_store_id
            )
            .join(RebalanceRun, RebalanceSuggestion.run_id == RebalanceRun.run_id)
            .filter(
                RebalanceRun.is_simulation.is_(False),
                RebalanceRun.created_at >= cooldown_cutoff
            )
            .distinct()
            .all()
        )
        recent_pairs = {(pid_r, from_r, to_r) for pid_r, from_r, to_r in recent_transfers}

        kept_suggestions = []
        for s in suggestions:
            reversal_key = (s['product_id'], s['to_store_id'], s['from_store_id'])
            if reversal_key in recent_pairs:
                excluded.append({
                    'product_id': s['product_id'],
                    'sku': s['sku'],
                    'name': s['name'],
                    'category': s.get('category'),
                    'reason_code': 'PING_PONG_COOLDOWN',
                    'detail': (
                        f"Reversión de transferencia reciente {s['to_store']} → {s['from_store']} "
                        f"(cooldown {cooldown_days} días)"
                    ),
                    'stock_donors': 0, 'stock_receivers': 0, 'has_sales': True
                })
            else:
                kept_suggestions.append(s)
        suggestions = kept_suggestions

    for s in suggestions:
        da_key = (s['from_store_id'], s['product_id'])
        agg_total = sum(x['qty'] for x in suggestions if (x['from_store_id'], x['product_id']) == da_key)
        s['donor_remaining'] = s.get('donor_on_hand', 0) - agg_total

    def suggestion_sort_key(x):
        score = x.get('score')
        pid = x.get('product_id', 0)
        from_sid = x.get('from_store_id', 0)
        to_sid = x.get('to_store_id', 0)
        return (float(score) if score is not None else 0.0, pid, from_sid, to_sid)

    suggestions.sort(key=suggestion_sort_key, reverse=True)

    # Reconciliation: catch any eligible SKU not categorized
    all_categorized_pids = (
        suggested_pids | no_need_pids | max_rows_overflow_pids
        | {e['product_id'] for e in excluded}
    )
    uncategorized_pids = eligible_products - all_categorized_pids
    for pid in uncategorized_pids:
        info = product_info.get(pid, ('?', '?', None))
        excluded.append({
            'product_id': pid,
            'sku': info[0],
            'name': info[1],
            'category': info[2] if len(info) > 2 else None,
            'reason_code': 'OTHER',
            'detail': 'SKU procesado pero no generó resultado (reconciliación)',
            'stock_donors': 0, 'stock_receivers': 0,
            'has_sales': pid in stores_per_product_sales
        })
        logger.warning(f"[REBAL RECONCILE] SKU pid={pid} was uncategorized, added to excluded")

    scope_stats = {
        'total_scope': len(scope_product_ids) + len(truncated_pids),
        'suggested': len({s['product_id'] for s in suggestions}),
        'no_need': len(no_need),
        'excluded': len(excluded),
        'truncated_by_top_n': len(truncated_pids)
    }

    logger.info(
        f"REBALANCING DEBUG candidates={len(eligible_products)} "
        f"suggestions={len(suggestions)} no_need={len(no_need)} excluded={len(excluded)}"
    )
    for i, exc in enumerate(excluded[:10]):
        logger.info(
            f"REBALANCING DEBUG excluded[{i}]: sku={exc.get('sku')} reason={exc.get('reason_code')}"
        )
    logger.info(f"Redistribution scope stats: {scope_stats}")

    return {
        'suggestions': suggestions,
        'no_need': no_need,
        'excluded': excluded,
        'scope_stats': scope_stats
    }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@bp.route('/rebalancing', methods=['GET', 'POST'])
@login_required
@require_permission('rebalancing:view')
def rebalancing():
    """Sugerencias de redistribución tienda-a-tienda."""
    stores = Store.query.order_by(Store.name.asc()).all()

    # Support SKU prefill from query param (for forecast broken stock CTA)
    prefill_sku = normalize_sku(request.args.get('sku', '').strip())

    weeks_window = 4
    target_woc_min = REBAL_WOC_MIN
    target_woc_target = REBAL_WOC_TARGET
    target_woc_max = REBAL_WOC_MAX
    retain_woc = 4.0
    stock_floor = REBAL_DONOR_FLOOR
    min_transfer_qty = REBAL_MIN_TRANSFER_QTY
    cooldown_days = 14
    store_filter = ''

    suggestions = []
    run_info = None
    kpis = {'total_units': 0, 'num_moves': 0, 'num_skus': 0, 'num_receivers': 0}

    if request.method == 'POST':
        if not current_user.has_permission('rebalancing:run'):
            flash('No tienes permiso para ejecutar rebalanceos.', 'warning')
            return redirect(url_for('rebalancing.rebalancing'))

        try:
            weeks_window = int(request.form.get('weeks_window', 4))
        except Exception:
            weeks_window = 4
        try:
            target_woc_min = float(request.form.get('target_woc_min', REBAL_WOC_MIN))
        except Exception:
            target_woc_min = REBAL_WOC_MIN
        try:
            target_woc_target = float(request.form.get('target_woc_target', REBAL_WOC_TARGET))
        except Exception:
            target_woc_target = REBAL_WOC_TARGET
        try:
            target_woc_max = float(request.form.get('target_woc_max', REBAL_WOC_MAX))
        except Exception:
            target_woc_max = REBAL_WOC_MAX
        try:
            retain_woc = float(request.form.get('retain_woc', 4.0))
        except Exception:
            retain_woc = 4.0
        try:
            stock_floor = int(request.form.get('stock_floor', REBAL_DONOR_FLOOR))
        except Exception:
            stock_floor = REBAL_DONOR_FLOOR
        try:
            min_transfer_qty = int(request.form.get('min_transfer_qty', REBAL_MIN_TRANSFER_QTY))
        except Exception:
            min_transfer_qty = REBAL_MIN_TRANSFER_QTY
        try:
            cooldown_days = int(request.form.get('cooldown_days', 14))
        except Exception:
            cooldown_days = 14
        cooldown_days = max(cooldown_days, 0)

        store_filter = request.form.get('store_filter', '').strip()
        simulate = request.form.get('simulate') == '1'
        include_held = request.form.get('include_held') == '1' and current_user.role == 'Admin'

        if include_held:
            log_audit(
                action='redistribution.include_held_override',
                status='success',
                message=f'Admin {current_user.username} enabled include_held for redistribution',
                metadata={'user': current_user.username}
            )

        scope = request.form.get('scope', 'sku').strip()
        destination = request.form.get('destination', 'one').strip()
        category = request.form.get('category', '').strip() or None
        try:
            top_n = int(request.form.get('top_n', 0)) or None
        except Exception:
            top_n = None

        if scope not in ('sku', 'category'):
            scope = 'sku'
        if destination not in ('one', 'all'):
            destination = 'one'

        if scope == 'category' and not category:
            flash('Selecciona una categoría para el modo por categoría.', 'warning')
            return redirect(url_for('rebalancing.rebalancing'))

        result = compute_rebalancing_suggestions(
            weeks_window=weeks_window,
            target_woc_min=target_woc_min,
            target_woc_target=target_woc_target,
            target_woc_max=target_woc_max,
            retain_woc=retain_woc,
            stock_floor=stock_floor,
            min_transfer_qty=min_transfer_qty,
            store_filter=store_filter or None,
            scope=scope,
            destination=destination,
            category=category,
            top_n=top_n,
            include_held=include_held,
            cooldown_days=cooldown_days
        )
        suggestions = result['suggestions']
        rebal_no_need = result['no_need']
        rebal_excluded = result['excluded']
        rebal_scope_stats = result['scope_stats']

        run_id = str(uuid.uuid4())
        params = {
            'weeks_window': weeks_window,
            'target_woc_min': target_woc_min,
            'target_woc_target': target_woc_target,
            'target_woc_max': target_woc_max,
            'retain_woc': retain_woc,
            'stock_floor': stock_floor,
            'min_transfer_qty': min_transfer_qty,
            'cooldown_days': cooldown_days,
            'store_filter': store_filter or None,
            'scope': scope,
            'destination': destination,
            'category': category,
            'top_n': top_n
        }

        kpis['total_units'] = sum(s['qty'] for s in suggestions)
        kpis['num_moves'] = len(suggestions)
        kpis['num_skus'] = len({s['product_id'] for s in suggestions})
        kpis['num_receivers'] = len({s['to_store_id'] for s in suggestions})

        rebalance_run = RebalanceRun(
            run_id=run_id,
            created_by_user_id=current_user.id if current_user.is_authenticated else None,
            params_json=json.dumps(params),
            is_simulation=simulate
        )
        db.session.add(rebalance_run)
        db.session.flush()

        if suggestions:
            suggestion_records = [
                {
                    'run_id': run_id,
                    'product_id': s['product_id'],
                    'from_store_id': s['from_store_id'],
                    'to_store_id': s['to_store_id'],
                    'qty': s['qty'],
                    'sales_rate_to': s['sales_rate_to'],
                    'woc_from': s['woc_from'],
                    'woc_to': s['woc_to'],
                    'score': s['score'],
                    'reason': s['reason']
                }
                for s in suggestions
            ]
            batch_size = 1000
            for i in range(0, len(suggestion_records), batch_size):
                batch = suggestion_records[i:i + batch_size]
                db.session.execute(RebalanceSuggestion.__table__.insert(), batch)

        db.session.commit()

        MAX_TRACE_ITEMS = 500
        trace_data = {
            'no_need': rebal_no_need[:MAX_TRACE_ITEMS],
            'excluded': rebal_excluded[:MAX_TRACE_ITEMS],
            'scope_stats': rebal_scope_stats,
            'no_need_truncated': len(rebal_no_need) > MAX_TRACE_ITEMS,
            'excluded_truncated': len(rebal_excluded) > MAX_TRACE_ITEMS
        }
        rebalance_run.trace_json = json.dumps(trace_data)
        db.session.commit()
        logger.info(
            f"[REBAL TRACE] Guardado trace en rebalance_run.trace_json "
            f"(no_need={len(rebal_no_need)}, excluded={len(rebal_excluded)})"
        )

        if simulate:
            flash(f'SIMULACIÓN: {len(suggestions)} sugerencias calculadas.', 'info')
        else:
            log_audit(
                action='rebalancing.run',
                status='success',
                message=f'Generated {len(suggestions)} rebalancing suggestions',
                entity_type='RebalanceRun',
                run_id=run_id,
                metadata={
                    'params': params,
                    'num_suggestions': len(suggestions)
                }
            )
            flash(f'Se generaron {len(suggestions)} sugerencias de redistribución.', 'success')

        return redirect(url_for('rebalancing.rebalancing', run_id=run_id))

    else:
        requested_run_id = request.args.get('run_id', '').strip()
        if requested_run_id:
            target_run = RebalanceRun.query.filter_by(run_id=requested_run_id).first()
        else:
            target_run = RebalanceRun.query.order_by(RebalanceRun.created_at.desc()).first()

        if target_run:
            run_info = {
                'run_id': target_run.run_id,
                'created_at': target_run.created_at,
                'params': target_run.get_params(),
                'is_simulation': target_run.is_simulation
            }
            params = run_info['params']
            weeks_window = params.get('weeks_window', 4)
            target_woc_min = params.get('target_woc_min', REBAL_WOC_MIN)
            target_woc_target = params.get('target_woc_target', REBAL_WOC_TARGET)
            target_woc_max = params.get('target_woc_max', REBAL_WOC_MAX)
            retain_woc = params.get('retain_woc', 4.0)
            stock_floor = params.get('stock_floor', REBAL_DONOR_FLOOR)
            min_transfer_qty = params.get('min_transfer_qty', REBAL_MIN_TRANSFER_QTY)
            cooldown_days = params.get('cooldown_days', 14)
            store_filter = params.get('store_filter', '') or ''

            db_suggestions = RebalanceSuggestion.query.filter_by(run_id=target_run.run_id).all()
            for s in db_suggestions:
                suggestions.append({
                    'product_id': s.product_id,
                    'sku': s.product.sku if s.product else '?',
                    'name': s.product.name if s.product else '?',
                    'from_store_id': s.from_store_id,
                    'from_store': s.from_store.name if s.from_store else '?',
                    'to_store_id': s.to_store_id,
                    'to_store': s.to_store.name if s.to_store else '?',
                    'qty': s.qty,
                    'sales_rate_to': s.sales_rate_to,
                    'woc_from': s.woc_from,
                    'woc_to': s.woc_to,
                    'score': s.score,
                    'reason': s.reason
                })

            kpis['total_units'] = sum(s['qty'] for s in suggestions)
            kpis['num_moves'] = len(suggestions)
            kpis['num_skus'] = len({s['product_id'] for s in suggestions})
            kpis['num_receivers'] = len({s['to_store_id'] for s in suggestions})

    # Pagination for suggestions (10 per page)
    sug_per_page = 10
    try:
        sug_page = int(request.args.get('sug_page', 1))
    except Exception:
        sug_page = 1
    sug_page = max(1, sug_page)

    sug_total = len(suggestions)
    sug_pages = max(1, (sug_total + sug_per_page - 1) // sug_per_page)
    sug_page = min(sug_page, sug_pages)

    start_idx = (sug_page - 1) * sug_per_page
    end_idx = start_idx + sug_per_page
    suggestions_page = suggestions[start_idx:end_idx]

    sug_pagination = {
        'page': sug_page,
        'pages': sug_pages,
        'total': sug_total,
        'per_page': sug_per_page,
        'has_prev': sug_page > 1,
        'has_next': sug_page < sug_pages,
        'prev_num': sug_page - 1,
        'next_num': sug_page + 1,
        'start': start_idx + 1 if sug_total > 0 else 0,
        'end': min(end_idx, sug_total)
    }

    is_simulation = run_info.get('is_simulation', False) if run_info else False

    categories = get_category_list()

    by_destination = {}
    for s in suggestions:
        dest = s.get('to_store', '?')
        if dest not in by_destination:
            by_destination[dest] = {'count': 0, 'units': 0, 'items': []}
        by_destination[dest]['count'] += 1
        by_destination[dest]['units'] += s.get('qty', 0)
        by_destination[dest]['items'].append(s)

    sorted_dests = sorted(
        by_destination.items(), key=lambda kv: kv[1].get('units', 0), reverse=True
    )

    rebal_no_need = []
    rebal_excluded = []
    rebal_scope_stats = None
    if run_info and target_run and target_run.trace_json:
        try:
            trace_data = json.loads(target_run.trace_json)
            rebal_no_need = trace_data.get('no_need', [])
            rebal_excluded = trace_data.get('excluded', [])
            rebal_scope_stats = trace_data.get('scope_stats', None)
            if rebal_scope_stats:
                rebal_scope_stats['no_need_truncated'] = trace_data.get('no_need_truncated', False)
                rebal_scope_stats['excluded_truncated'] = trace_data.get('excluded_truncated', False)
            logger.info(
                f"[REBAL TRACE] Loaded trace from rebalance_run.trace_json for run {run_info['run_id']}: "
                f"no_need={len(rebal_no_need)}, excluded={len(rebal_excluded)}"
            )
        except Exception as e:
            logger.error(f"[REBAL TRACE] Failed to parse trace_json for run {run_info['run_id']}: {e}")

    return render_template(
        'rebalancing.html',
        stores=stores,
        categories=categories,
        suggestions=suggestions_page,
        all_suggestions=suggestions,
        by_destination=by_destination,
        sorted_dests=sorted_dests,
        sug_pagination=sug_pagination,
        kpis=kpis,
        run_info=run_info,
        is_simulation=is_simulation,
        prefill_sku=prefill_sku,
        rebal_no_need=rebal_no_need,
        rebal_excluded=rebal_excluded,
        rebal_scope_stats=rebal_scope_stats,
        params={
            'weeks_window': weeks_window,
            'target_woc_min': target_woc_min,
            'target_woc_target': target_woc_target,
            'target_woc_max': target_woc_max,
            'retain_woc': retain_woc,
            'stock_floor': stock_floor,
            'min_transfer_qty': min_transfer_qty,
            'cooldown_days': cooldown_days,
            'store_filter': store_filter,
            'scope': run_info.get('params', {}).get('scope', 'sku') if run_info else 'sku',
            'destination': run_info.get('params', {}).get('destination', 'one') if run_info else 'one',
            'category': run_info.get('params', {}).get('category', '') if run_info else '',
            'top_n': run_info.get('params', {}).get('top_n', 20) if run_info else 20
        }
    )


@bp.route('/export_rebalancing', methods=['GET'])
@login_required
@require_permission('rebalancing:view')
def export_rebalancing():
    """Exportar sugerencias de redistribución a Excel."""
    run_id = request.args.get('run_id', '').strip()

    if not run_id:
        latest_run = RebalanceRun.query.order_by(RebalanceRun.created_at.desc()).first()
        if latest_run:
            run_id = latest_run.run_id
        else:
            flash('No hay corridas de redistribución disponibles.', 'warning')
            return redirect(url_for('rebalancing.rebalancing'))

    run = RebalanceRun.query.filter_by(run_id=run_id).first()
    if not run:
        flash('Corrida no encontrada.', 'danger')
        return redirect(url_for('rebalancing.rebalancing'))

    suggestions = (
        RebalanceSuggestion.query
        .filter_by(run_id=run_id)
        .order_by(RebalanceSuggestion.score.desc())
        .all()
    )

    rows = []
    for s in suggestions:
        rows.append({
            'SKU': s.product.sku if s.product else '',
            'Producto': s.product.name if s.product else '',
            'Tienda Origen': s.from_store.name if s.from_store else '',
            'Tienda Destino': s.to_store.name if s.to_store else '',
            'Cantidad': s.qty,
            'Venta/Sem Destino': round(s.sales_rate_to, 2) if s.sales_rate_to else 0,
            'WOC Origen': round(s.woc_from, 2) if s.woc_from else 0,
            'WOC Destino': round(s.woc_to, 2) if s.woc_to else 0,
            'Score': round(s.score, 2) if s.score else 0,
            'Razón': s.reason or ''
        })

    df = pd.DataFrame(rows)

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Redistribución')
    output.seek(0)

    filename = f"redistribucion_{run_id[:8]}_{date.today().isoformat()}.xlsx"

    log_audit(
        action='rebalancing.export',
        status='success',
        message=f'Exported {len(rows)} rebalancing suggestions',
        entity_type='RebalanceRun',
        run_id=run_id,
        metadata={'rows': len(rows)}
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


# ---------------------------------------------------------------------------
# Manual Transfer Builder
# ---------------------------------------------------------------------------

@bp.route('/rebalancing/manual/validate', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_validate():
    """Validar items de transferencia manual desde CSV/texto pegado."""
    from_store_id = request.form.get('from_store_id', type=int)
    to_store_id = request.form.get('to_store_id', type=int)
    donor_floor = request.form.get('donor_floor', 1, type=int)

    if not from_store_id or not to_store_id:
        return jsonify({'error': 'Tienda origen y destino son requeridas'}), 400

    if from_store_id == to_store_id:
        return jsonify({'error': 'Tienda origen no puede ser igual a destino'}), 400

    from_store = Store.query.get(from_store_id)
    to_store = Store.query.get(to_store_id)

    if not from_store or not to_store:
        return jsonify({'error': 'Tienda no encontrada'}), 404

    items_text = request.form.get('items_text', '').strip()
    items_file = request.files.get('items_file')

    sku_qty_list = []

    if items_file and items_file.filename:
        try:
            filename = items_file.filename.lower()
            if filename.endswith('.csv'):
                content = items_file.read().decode('utf-8-sig')
                reader = csv.DictReader(io.StringIO(content))
                for row in reader:
                    sku = str(row.get('sku', row.get('SKU', ''))).strip()
                    qty_str = str(
                        row.get('qty', row.get('QTY', row.get('cantidad', row.get('Cantidad', '0'))))
                    ).strip()
                    try:
                        qty = int(float(qty_str))
                    except Exception:
                        qty = 0
                    if sku and qty > 0:
                        sku_qty_list.append((sku, qty))
            elif filename.endswith('.xlsx') or filename.endswith('.xls'):
                df = pd.read_excel(items_file)
                df.columns = [c.lower().strip() for c in df.columns]
                for _, row in df.iterrows():
                    sku = str(row.get('sku', '')).strip()
                    qty = int(row.get('qty', row.get('cantidad', 0)) or 0)
                    if sku and qty > 0:
                        sku_qty_list.append((sku, qty))
        except Exception as e:
            return jsonify({'error': f'Error leyendo archivo: {str(e)}'}), 400

    if items_text and not sku_qty_list:
        for line in items_text.split('\n'):
            line = line.strip()
            if not line:
                continue
            parts = line.replace(';', ',').split(',')
            if len(parts) >= 2:
                sku = parts[0].strip()
                try:
                    qty = int(float(parts[1].strip()))
                except Exception:
                    qty = 0
                if sku and qty > 0:
                    sku_qty_list.append((sku, qty))

    if not sku_qty_list:
        return jsonify({'error': 'No se encontraron SKUs válidos en el archivo o texto'}), 400

    donor_operational = get_store_operational_stock_bulk(store_ids=[from_store_id])
    product_by_id = {
        p.id: p for p in Product.query.filter(
            Product.id.in_([pid for (_sid, pid) in donor_operational.keys()])
        ).all()
    }
    donor_stock = {
        product_by_id[pid].sku: qty
        for (_sid, pid), qty in donor_operational.items()
        if pid in product_by_id
    }

    results = []
    for sku, qty in sku_qty_list:
        sku = normalize_sku(sku)
        product = Product.query.filter_by(sku=sku).first()

        if not product:
            results.append({
                'sku': sku,
                'product_name': '-',
                'product_id': None,
                'qty': qty,
                'status': 'ERROR',
                'notes': 'SKU no encontrado',
                'donor_stock': 0
            })
            continue

        available = donor_stock.get(sku, 0)
        max_transferable = max(0, available - donor_floor)

        if qty > max_transferable:
            if available == 0:
                status = 'ERROR'
                notes = 'Sin stock en tienda origen'
            else:
                status = 'WARNING'
                notes = f'Excede stock disponible (max: {max_transferable})'
        else:
            status = 'OK'
            notes = ''

        results.append({
            'sku': sku,
            'product_name': product.name,
            'product_id': product.id,
            'qty': qty,
            'status': status,
            'notes': notes,
            'donor_stock': available
        })

    return jsonify({
        'from_store': from_store.name,
        'to_store': to_store.name,
        'from_store_id': from_store_id,
        'to_store_id': to_store_id,
        'items': results,
        'total_items': len(results),
        'ok_count': sum(1 for r in results if r['status'] == 'OK'),
        'warning_count': sum(1 for r in results if r['status'] == 'WARNING'),
        'error_count': sum(1 for r in results if r['status'] == 'ERROR')
    })


@bp.route('/rebalancing/manual/add', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_add():
    """Agregar items validados al plan de transferencia manual activo."""
    data = request.get_json()

    if not data:
        return jsonify({'error': 'Datos no proporcionados'}), 400

    from_store_id = data.get('from_store_id')
    to_store_id = data.get('to_store_id')
    items = data.get('items', [])

    if not from_store_id or not to_store_id:
        return jsonify({'error': 'Tienda origen y destino son requeridas'}), 400

    if from_store_id == to_store_id:
        return jsonify({'error': 'Tienda origen no puede ser igual a destino'}), 400

    valid_items = [i for i in items if i.get('product_id') and i.get('status') in ('OK', 'WARNING')]

    if not valid_items:
        return jsonify({'error': 'No hay items válidos para agregar'}), 400

    current_run = ManualTransferRun.query.filter_by(
        created_by_user_id=current_user.id,
        status='draft'
    ).first()

    if not current_run:
        run_id = str(uuid.uuid4())
        current_run = ManualTransferRun(
            run_id=run_id,
            created_by_user_id=current_user.id,
            status='draft'
        )
        db.session.add(current_run)
        db.session.flush()

    added_count = 0
    for item in valid_items:
        existing = ManualTransferItem.query.filter_by(
            run_id=current_run.run_id,
            product_id=item['product_id'],
            from_store_id=from_store_id,
            to_store_id=to_store_id
        ).first()

        if existing:
            existing.qty = item['qty']
            existing.status = item['status']
            existing.notes = item.get('notes', '')
        else:
            new_item = ManualTransferItem(
                run_id=current_run.run_id,
                product_id=item['product_id'],
                from_store_id=from_store_id,
                to_store_id=to_store_id,
                qty=item['qty'],
                status=item['status'],
                notes=item.get('notes', '')
            )
            db.session.add(new_item)
            added_count += 1

    db.session.commit()

    total_items = ManualTransferItem.query.filter_by(run_id=current_run.run_id).count()

    log_audit(
        action='manual_transfer.add',
        status='success',
        message=f'Added {added_count} items to manual transfer plan',
        entity_type='ManualTransferRun',
        run_id=current_run.run_id
    )

    return jsonify({
        'success': True,
        'run_id': current_run.run_id,
        'added_count': added_count,
        'total_items': total_items
    })


@bp.route('/rebalancing/manual/items', methods=['GET'])
@login_required
@require_permission('rebalancing:view')
def manual_transfer_items():
    """Obtener items del plan de transferencia manual activo."""
    current_run = ManualTransferRun.query.filter_by(
        created_by_user_id=current_user.id,
        status='draft'
    ).first()

    if not current_run:
        return jsonify({'items': [], 'run_id': None})

    items = ManualTransferItem.query.filter_by(run_id=current_run.run_id).all()

    return jsonify({
        'run_id': current_run.run_id,
        'items': [{
            'id': i.id,
            'sku': i.product.sku if i.product else '',
            'product_name': i.product.name if i.product else '',
            'from_store': i.from_store.name if i.from_store else '',
            'to_store': i.to_store.name if i.to_store else '',
            'qty': i.qty,
            'status': i.status,
            'notes': i.notes
        } for i in items]
    })


@bp.route('/rebalancing/manual/clear', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_clear():
    """Limpiar el plan de transferencia manual activo."""
    current_run = ManualTransferRun.query.filter_by(
        created_by_user_id=current_user.id,
        status='draft'
    ).first()

    if current_run:
        ManualTransferItem.query.filter_by(run_id=current_run.run_id).delete()
        db.session.delete(current_run)
        db.session.commit()

        log_audit(
            action='manual_transfer.clear',
            status='success',
            message='Cleared manual transfer plan',
            entity_type='ManualTransferRun',
            run_id=current_run.run_id
        )

    return jsonify({'success': True})


@bp.route('/rebalancing/manual/export', methods=['GET'])
@login_required
@require_permission('rebalancing:view')
def manual_transfer_export():
    """Exportar plan de transferencia manual a Excel."""
    run_id = request.args.get('run_id', '').strip()

    if not run_id:
        current_run = ManualTransferRun.query.filter_by(
            created_by_user_id=current_user.id,
            status='draft'
        ).first()
        if current_run:
            run_id = current_run.run_id

    if not run_id:
        flash('No hay plan de transferencia manual activo.', 'warning')
        return redirect(url_for('rebalancing.rebalancing'))

    items = ManualTransferItem.query.filter_by(run_id=run_id).all()

    if not items:
        flash('El plan de transferencia está vacío.', 'warning')
        return redirect(url_for('rebalancing.rebalancing'))

    rows = []
    for i in items:
        rows.append({
            'SKU': str(i.product.sku) if i.product else '',
            'Producto': i.product.name if i.product else '',
            'Tienda Origen': i.from_store.name if i.from_store else '',
            'Tienda Destino': i.to_store.name if i.to_store else '',
            'Cantidad': i.qty,
            'Estado': i.status,
            'Notas': i.notes or ''
        })

    df = pd.DataFrame(rows)

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Transferencia Manual')

        worksheet = writer.sheets['Transferencia Manual']
        for col_cells in worksheet.columns:
            col_letter = col_cells[0].column_letter
            if col_letter == 'A':
                worksheet.column_dimensions[col_letter].number_format = '@'
                for cell in col_cells[1:]:
                    cell.number_format = '@'

    output.seek(0)

    filename = f"transferencia_manual_{run_id[:8]}_{date.today().isoformat()}.xlsx"

    log_audit(
        action='manual_transfer.export',
        status='success',
        message=f'Exported {len(rows)} manual transfer items',
        entity_type='ManualTransferRun',
        run_id=run_id
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


@bp.route('/rebalancing/manual/remove/<int:item_id>', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_remove_item(item_id):
    """Eliminar un item del plan de transferencia manual."""
    item = ManualTransferItem.query.get(item_id)

    if not item:
        return jsonify({'error': 'Item no encontrado'}), 404

    run = ManualTransferRun.query.filter_by(run_id=item.run_id).first()
    if not run or run.created_by_user_id != current_user.id:
        return jsonify({'error': 'No tienes permiso para modificar este plan'}), 403

    db.session.delete(item)
    db.session.commit()

    return jsonify({'success': True})


@bp.route('/rebalancing/manual/calculate', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_calculate():
    """
    Plan Manual Asistido: calcula cantidades de transferencia para los SKUs indicados.

    Modos extendidos:
    - destination_mode: 'one' (tienda única) o 'all' (todas las tiendas)
    - input_mode: 'sku' (lista de SKUs) o 'category' (selección de categoría)
    - system_decides_qty: True por defecto; el sistema calcula la cantidad óptima
    - override_qty: si True y hay qty en el archivo, usa la qty del archivo

    Usa SalesWeeklyAgg como fuente única de verdad.
    """
    destination_mode = request.form.get('destination_mode', 'one').strip()
    input_mode = request.form.get('input_mode', 'sku').strip()
    category = request.form.get('category', '').strip()

    to_store_id = request.form.get('to_store_id', type=int)
    from_store_id = request.form.get('from_store_id', type=int)

    weeks_window = request.form.get('weeks_window', 4, type=int)
    woc_min = request.form.get('woc_min', REBAL_WOC_MIN, type=float)
    woc_target = request.form.get('woc_target', REBAL_WOC_TARGET, type=float)
    woc_max = request.form.get('woc_max', REBAL_WOC_MAX, type=float)
    retain_woc = request.form.get('retain_woc', 4.0, type=float)
    stock_floor = request.form.get('stock_floor', REBAL_DONOR_FLOOR, type=int)
    min_transfer_qty = request.form.get('min_transfer_qty', REBAL_MIN_TRANSFER_QTY, type=int)

    override_qty = request.form.get('override_qty') == '1'

    sales_agg_count = db.session.query(db.func.count(SalesWeeklyAgg.id)).scalar() or 0
    if sales_agg_count == 0:
        return jsonify({
            'error': 'No hay datos de ventas (SalesWeeklyAgg) disponibles. Cargue datos primero.'
        }), 400

    if destination_mode == 'one' and not to_store_id:
        return jsonify({'error': 'Tienda destino es requerida para modo "una tienda"'}), 400

    if from_store_id and to_store_id and from_store_id == to_store_id:
        return jsonify({'error': 'Tienda origen no puede ser igual a destino'}), 400

    to_store = Store.query.get(to_store_id) if to_store_id else None
    from_store = Store.query.get(from_store_id) if from_store_id else None

    if destination_mode == 'one' and not to_store:
        return jsonify({'error': 'Tienda destino no encontrada'}), 404

    sku_list = []
    sku_qty_override = {}

    if input_mode == 'category':
        if not category:
            return jsonify({'error': 'Selecciona una categoría'}), 400

        category_products = Product.query.filter(Product.category == category).all()
        if not category_products:
            return jsonify({'error': f'No hay productos en la categoría "{category}"'}), 400

        sku_list = [p.sku for p in category_products]
        logger.info(f"Manual calc: Category mode with {len(sku_list)} SKUs from '{category}'")
    else:
        sku_text = request.form.get('sku_text', '').strip()
        sku_file = request.files.get('sku_file')

        if sku_file and sku_file.filename:
            try:
                filename = sku_file.filename.lower()
                if filename.endswith('.csv'):
                    content = sku_file.read().decode('utf-8-sig')
                    reader = csv.DictReader(io.StringIO(content))
                    for row in reader:
                        sku = str(row.get('sku', row.get('SKU', ''))).strip()
                        if sku:
                            sku_list.append(sku)
                            if override_qty and ('qty' in row or 'quantity' in row):
                                try:
                                    qty_val = int(row.get('qty', row.get('quantity', 0)))
                                    if qty_val > 0:
                                        sku_qty_override[sku] = qty_val
                                except Exception:
                                    pass
                elif filename.endswith('.xlsx') or filename.endswith('.xls'):
                    df = pd.read_excel(sku_file)
                    df.columns = [c.lower().strip() for c in df.columns]
                    for _, row in df.iterrows():
                        sku = str(row.get('sku', '')).strip()
                        if sku:
                            sku_list.append(sku)
                            if override_qty and ('qty' in df.columns or 'quantity' in df.columns):
                                try:
                                    qty_val = int(row.get('qty', row.get('quantity', 0)))
                                    if qty_val > 0:
                                        sku_qty_override[sku] = qty_val
                                except Exception:
                                    pass
            except Exception as e:
                return jsonify({'error': f'Error leyendo archivo: {str(e)}'}), 400

        if sku_text and not sku_list:
            for line in sku_text.split('\n'):
                line = line.strip().split(',')[0].split(';')[0].strip()
                if line:
                    sku_list.append(line)

        if not sku_list:
            return jsonify({'error': 'No se encontraron SKUs válidos'}), 400

    sku_list = list(dict.fromkeys(normalize_sku(s) for s in sku_list))
    sku_qty_override = {normalize_sku(k): v for k, v in sku_qty_override.items()}

    if len(sku_list) > REBALANCING_MAX_ROWS:
        return jsonify({
            'error': f'Demasiados SKUs ({len(sku_list)}). Máximo: {REBALANCING_MAX_ROWS}'
        }), 400

    today = date.today()
    window_start = today - timedelta(days=weeks_window * 7)
    window_start = window_start - timedelta(days=window_start.weekday())

    products_by_sku = {p.sku: p for p in Product.query.filter(Product.sku.in_(sku_list)).all()}
    product_ids = [p.id for p in products_by_sku.values()]

    if not product_ids:
        return jsonify({'error': 'No hay datos de stock disponibles'}), 400

    stock_map = {
        (pid, sid): qty
        for (sid, pid), qty in get_store_operational_stock_bulk(product_ids=product_ids).items()
    }

    sales_q = (
        db.session.query(
            SalesWeeklyAgg.product_id,
            SalesWeeklyAgg.store_id,
            db.func.sum(SalesWeeklyAgg.units).label('total_units'),
            db.func.count(db.func.distinct(SalesWeeklyAgg.week_start)).label('weeks_count')
        )
        .filter(
            SalesWeeklyAgg.product_id.in_(product_ids),
            SalesWeeklyAgg.week_start >= window_start
        )
        .group_by(SalesWeeklyAgg.product_id, SalesWeeklyAgg.store_id)
        .all()
    )

    sales_rate_map = {}
    for pid, sid, total_units, weeks_count in sales_q:
        rate = total_units / max(weeks_count, 1)
        sales_rate_map[(pid, sid)] = rate

    store_info = {s.id: s.name for s in Store.query.all()}
    all_store_ids = list(store_info.keys())

    if destination_mode == 'all':
        destination_store_ids = [sid for sid in all_store_ids if sid != from_store_id]
    else:
        destination_store_ids = [to_store_id]

    results = []

    donor_available = {}
    donor_on_hand_cache = {}
    donor_retain_cache = {}

    for sku in sku_list:
        product = products_by_sku.get(sku)

        if not product:
            results.append({
                'sku': sku,
                'product_name': '-',
                'to_store': to_store.name if to_store else 'N/A',
                'to_store_id': to_store_id,
                'donor_store': None,
                'donor_store_id': None,
                'transfer_qty': 0,
                'woc_dest': 0,
                'donor_give': 0,
                'donor_on_hand': 0,
                'status': 'NO-SKU',
                'notes': 'SKU no encontrado'
            })
            continue

        pid = product.id

        for dest_store_id in destination_store_ids:
            dest_store_name = store_info.get(dest_store_id, '?')

            stock_dest = stock_map.get((pid, dest_store_id), 0)
            rate_dest = sales_rate_map.get((pid, dest_store_id), 0)
            woc_dest = stock_dest / max(rate_dest, 0.01) if rate_dest > 0 else 999

            if rate_dest == 0:
                if destination_mode == 'one':
                    results.append({
                        'sku': sku,
                        'product_name': product.name,
                        'product_id': pid,
                        'to_store': dest_store_name,
                        'to_store_id': dest_store_id,
                        'donor_store': None,
                        'donor_store_id': None,
                        'transfer_qty': 0,
                        'woc_dest': 0,
                        'donor_give': 0,
                        'donor_on_hand': 0,
                        'status': 'NO-SALES',
                        'notes': 'Sin historial de ventas en destino'
                    })
                continue

            if sku in sku_qty_override and override_qty:
                need_units = sku_qty_override[sku]
            elif woc_dest >= woc_min:
                need_units = 0
            else:
                need_units = max(math.ceil(woc_target * rate_dest) - stock_dest, 0)

            need_units = min(need_units, REBALANCING_MAX_UNITS_PER_SKU_PER_DEST)

            if need_units == 0:
                if destination_mode == 'one':
                    results.append({
                        'sku': sku,
                        'product_name': product.name,
                        'product_id': pid,
                        'to_store': dest_store_name,
                        'to_store_id': dest_store_id,
                        'donor_store': None,
                        'donor_store_id': None,
                        'transfer_qty': 0,
                        'woc_dest': round(woc_dest, 2),
                        'donor_give': 0,
                        'donor_on_hand': 0,
                        'status': 'NO-NEED',
                        'notes': f'WOC {woc_dest:.1f} >= {woc_min}'
                    })
                continue

            candidate_donors = []
            search_store_ids = [from_store_id] if from_store_id else all_store_ids

            for sid in search_store_ids:
                if sid == dest_store_id:
                    continue

                stock_donor = stock_map.get((pid, sid), 0)
                if stock_donor <= 0:
                    continue

                da_key = (sid, pid)
                if da_key not in donor_available:
                    rate_donor = sales_rate_map.get((pid, sid), 0)
                    keep_units = (
                        max(math.ceil(retain_woc * rate_donor), stock_floor)
                        if rate_donor > 0
                        else stock_floor
                    )
                    give_units = max(stock_donor - keep_units, 0)
                    donor_available[da_key] = give_units
                    donor_on_hand_cache[da_key] = stock_donor
                    donor_retain_cache[da_key] = keep_units

                avail = donor_available[da_key]
                if avail > 0:
                    woc_donor = stock_donor / max(sales_rate_map.get((pid, sid), 0), 0.01)
                    candidate_donors.append({
                        'store_id': sid,
                        'store_name': store_info.get(sid, '?'),
                        'give': avail,
                        'woc': woc_donor,
                        'da_key': da_key
                    })

            candidate_donors.sort(key=lambda x: x['give'], reverse=True)

            if not candidate_donors:
                if destination_mode == 'one':
                    results.append({
                        'sku': sku,
                        'product_name': product.name,
                        'product_id': pid,
                        'to_store': dest_store_name,
                        'to_store_id': dest_store_id,
                        'donor_store': from_store.name if from_store else None,
                        'donor_store_id': from_store_id,
                        'transfer_qty': 0,
                        'woc_dest': round(woc_dest, 2),
                        'donor_give': 0,
                        'donor_on_hand': 0,
                        'status': 'NO-DONOR',
                        'notes': 'Sin tienda donante disponible'
                    })
                continue

            best_donor = candidate_donors[0]
            da_key = best_donor['da_key']
            transfer = min(need_units, donor_available[da_key], REBALANCING_MAX_UNITS_PER_SKU_PER_DEST)

            is_stockout = stock_dest == 0 and rate_dest > 0
            if transfer < min_transfer_qty and not is_stockout:
                transfer = 0
                status = 'NO-NEED'
                notes = f'Transferencia ({transfer}) < mínimo ({min_transfer_qty})'
            else:
                status = 'OK'
                notes = ''
                donor_available[da_key] -= transfer

            results.append({
                'sku': sku,
                'product_name': product.name,
                'product_id': pid,
                'to_store': dest_store_name,
                'to_store_id': dest_store_id,
                'donor_store': best_donor['store_name'],
                'donor_store_id': best_donor['store_id'],
                'transfer_qty': transfer,
                'woc_dest': round(woc_dest, 2),
                'donor_give': best_donor['give'],
                'donor_on_hand': donor_on_hand_cache.get(da_key, 0),
                'status': status,
                'notes': notes
            })

            if len(results) >= REBALANCING_MAX_ROWS:
                break

        if len(results) >= REBALANCING_MAX_ROWS:
            break

    # Validation pass
    agg_check = defaultdict(lambda: {'total_assigned': 0, 'on_hand': 0, 'retain': 0})
    for r in results:
        if r.get('transfer_qty', 0) > 0 and r.get('donor_store_id'):
            agg_key = (r['donor_store_id'], r.get('product_id', 0))
            agg_check[agg_key]['total_assigned'] += r['transfer_qty']
            agg_check[agg_key]['on_hand'] = donor_on_hand_cache.get(
                agg_key, r.get('donor_on_hand', 0)
            )
            agg_check[agg_key]['retain'] = donor_retain_cache.get(agg_key, 0)

    for agg_key, vals in agg_check.items():
        available = vals['on_hand'] - vals['retain']
        if vals['total_assigned'] > available:
            logger.error(
                f"[MANUAL REBAL VALIDATION FAIL] donor=({agg_key}) "
                f"assigned={vals['total_assigned']} > available={available}"
            )
            overflow = vals['total_assigned'] - available
            for r in reversed(results):
                if (
                    r.get('donor_store_id') == agg_key[0]
                    and r.get('product_id') == agg_key[1]
                    and r.get('transfer_qty', 0) > 0
                    and overflow > 0
                ):
                    reduce_by = min(r['transfer_qty'], overflow)
                    r['transfer_qty'] -= reduce_by
                    overflow -= reduce_by

    for r in results:
        if r.get('donor_store_id') and r.get('product_id'):
            da_key = (r['donor_store_id'], r.get('product_id'))
            agg_total = sum(
                x.get('transfer_qty', 0)
                for x in results
                if x.get('donor_store_id') == da_key[0] and x.get('product_id') == da_key[1]
            )
            r['donor_remaining'] = donor_on_hand_cache.get(
                da_key, r.get('donor_on_hand', 0)
            ) - agg_total

    ok_count = sum(1 for r in results if r['status'] == 'OK' and r.get('transfer_qty', 0) > 0)
    no_need_count = sum(1 for r in results if r['status'] == 'NO-NEED')
    no_donor_count = sum(1 for r in results if r['status'] in ('NO-DONOR', 'NO-SKU', 'NO-SALES'))

    by_destination = {}
    for r in results:
        dest = r.get('to_store', '?')
        if dest not in by_destination:
            by_destination[dest] = {'count': 0, 'units': 0}
        by_destination[dest]['count'] += 1
        if r.get('transfer_qty', 0) > 0:
            by_destination[dest]['units'] += r['transfer_qty']

    return jsonify({
        'to_store': to_store.name if to_store else None,
        'from_store': from_store.name if from_store else None,
        'destination_mode': destination_mode,
        'input_mode': input_mode,
        'category': category,
        'items': results,
        'total_items': len(results),
        'ok_count': ok_count,
        'no_need_count': no_need_count,
        'no_donor_count': no_donor_count,
        'by_destination': by_destination,
        'total_units': sum(r.get('transfer_qty', 0) for r in results if r['status'] == 'OK')
    })


@bp.route('/rebalancing/manual/save', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_save():
    """Guardar el plan manual asistido calculado en la base de datos."""
    data = request.get_json()

    if not data:
        return jsonify({'error': 'Datos no proporcionados'}), 400

    items = data.get('items', [])
    valid_items = [i for i in items if i.get('status') == 'OK' and i.get('transfer_qty', 0) > 0]

    if not valid_items:
        return jsonify({'error': 'No hay items válidos para guardar'}), 400

    run_id = str(uuid.uuid4())
    current_run = ManualTransferRun(
        run_id=run_id,
        created_by_user_id=current_user.id,
        status='complete'
    )
    db.session.add(current_run)

    count = 0
    for item in valid_items:
        mt_item = ManualTransferItem(
            run_id=run_id,
            product_id=item.get('product_id'),
            from_store_id=item.get('donor_store_id'),
            to_store_id=item.get('to_store_id'),
            qty=item.get('transfer_qty', 0),
            status='OK',
            notes=item.get('notes', '')
        )
        db.session.add(mt_item)
        count += 1

    db.session.commit()

    log_audit(
        action='manual_transfer.save_assisted',
        status='success',
        message=f'Saved assisted manual plan with {count} items',
        entity_type='ManualTransferRun',
        run_id=run_id
    )

    return jsonify({'success': True, 'count': count, 'run_id': run_id})


@bp.route('/rebalancing/manual/export-calculated', methods=['POST'])
@login_required
@require_permission('rebalancing:run')
def manual_transfer_export_calculated():
    """Exportar el plan manual asistido calculado a Excel."""
    items_json = request.form.get('items', '[]')

    try:
        items = json.loads(items_json)
    except Exception:
        items = []

    if not items:
        flash('No hay items para exportar', 'warning')
        return redirect(url_for('rebalancing.rebalancing'))

    rows = []
    for item in items:
        rows.append({
            'SKU': str(item.get('sku', '')),
            'Producto': item.get('product_name', ''),
            'Tienda Origen': item.get('donor_store', ''),
            'Tienda Destino': item.get('to_store', ''),
            'Cantidad': item.get('transfer_qty', 0),
            'WOC Destino': item.get('woc_dest', 0),
            'Donante Da': item.get('donor_give', 0),
            'Estado': item.get('status', '')
        })

    df = pd.DataFrame(rows)

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Plan Asistido')

        worksheet = writer.sheets['Plan Asistido']
        for col_cells in worksheet.columns:
            col_letter = col_cells[0].column_letter
            if col_letter == 'A':
                worksheet.column_dimensions[col_letter].number_format = '@'
                for cell in col_cells[1:]:
                    cell.number_format = '@'

    output.seek(0)

    to_store = items[0].get('to_store', 'unknown') if items else 'unknown'
    filename = f"plan_asistido_{to_store}_{date.today().isoformat()}.xlsx"

    log_audit(
        action='manual_transfer.export_calculated',
        status='success',
        message=f'Exported calculated plan with {len(rows)} items'
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )


@bp.route('/export_simulation/<sim_type>', methods=['GET'])
@login_required
def export_simulation(sim_type):
    """Exportar resultados de simulación a Excel con marca de agua."""
    sim_data = get_simulation_results(sim_type)

    if not sim_data:
        flash('No hay simulación activa para exportar.', 'warning')
        return redirect(url_for('dashboard.dashboard'))

    results = sim_data.get('results', [])

    if sim_type == 'rebalancing':
        rows = []
        for s in results:
            rows.append({
                'SIMULACIÓN': 'SÍ - NO GUARDADO',
                'SKU': s.get('sku', ''),
                'Producto': s.get('name', ''),
                'Tienda Origen': s.get('from_store', ''),
                'Tienda Destino': s.get('to_store', ''),
                'Cantidad': s.get('qty', 0),
                'Venta/Sem Destino': round(s.get('sales_rate_to', 0), 2),
                'WOC Origen': round(s.get('woc_from', 0), 2),
                'WOC Destino': round(s.get('woc_to', 0), 2),
                'Score': round(s.get('score', 0), 2),
                'Razón': s.get('reason', '')
            })
        filename = f"SIMULACION_redistribucion_{date.today().isoformat()}.xlsx"
    elif sim_type == 'distribution':
        rows = []
        for r in results:
            rows.append({
                'SIMULACIÓN': 'SÍ - NO GUARDADO',
                'SKU': r.get('sku', ''),
                'Producto': r.get('product_name', ''),
                'Tienda': r.get('store', ''),
                'Cantidad Sugerida': r.get('quantity', 0),
                'Modelo': r.get('model_name', ''),
                'Semana Objetivo': r.get('target_week', '')
            })
        filename = f"SIMULACION_distribucion_{date.today().isoformat()}.xlsx"
    else:
        flash('Tipo de simulación no reconocido.', 'warning')
        return redirect(url_for('dashboard.dashboard'))

    df = pd.DataFrame(rows)

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Simulación')

        workbook = writer.book
        worksheet = writer.sheets['Simulación']

        from openpyxl.styles import PatternFill, Font
        yellow_fill = PatternFill(start_color='FFFF00', end_color='FFFF00', fill_type='solid')
        for row in worksheet.iter_rows(min_row=2, max_row=len(rows) + 1, min_col=1, max_col=1):
            for cell in row:
                cell.fill = yellow_fill
                cell.font = Font(bold=True, color='FF0000')

    output.seek(0)

    log_audit(
        action=f'simulation.export.{sim_type}',
        status='success',
        message=f'Exported simulation with {len(rows)} rows',
        metadata={'sim_type': sim_type, 'rows': len(rows)}
    )

    return send_file(
        output,
        as_attachment=True,
        download_name=filename,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
