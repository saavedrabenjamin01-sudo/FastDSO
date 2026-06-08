"""
Blueprint de dashboard de FastDSO.

Rutas:
  /dashboard                                     — KPIs de ventas multi-tienda
  /dashboard_category                            — análisis por categoría
  /dashboard_category/no_movement                — SKUs sin movimiento
  /dashboard_category/no_movement/export         — exportar sin movimiento a Excel
  /dashboard_category/no_movement/flag_all       — marcar todos como stock lento (POST)
  /dashboard_category/no_movement/export_selected — exportar selección (POST)
"""
import logging
from collections import defaultdict
from datetime import date, datetime, timedelta
from io import BytesIO

import pandas as pd
from flask import (
    Blueprint, flash, redirect, render_template,
    request, send_file, url_for,
)
from flask_login import current_user, login_required
from sqlalchemy import func, or_

from extensions import db
from models import (
    DistributionPlan, DistributionPlanLine, Prediction, PredictionRun,
    Product, SalesWeeklyAgg,
    StockCD, StockSnapshot, Store,
)
from utils import (
    Pagination,
    compute_risk_score,
    get_alerts_summary,
    get_analysis_end_date,
    get_cd_operational_stock_bulk,
    get_simulation_results,
    log_audit,
    normalize_sku,
    paginate_list,
    require_permission,
)

logger = logging.getLogger(__name__)

bp = Blueprint('dashboard', __name__)



@bp.route('/dashboard', methods=['GET'])
@login_required
@require_permission('dashboard:view')
def dashboard():
    # --- Filtros globales ---
    store_filter = (request.args.get('store') or '').strip()
    folio_filter = (request.args.get('folio') or '').strip()
    responsable_filter = (request.args.get('responsable') or '').strip()
    run_id_filter = (request.args.get('run_id') or '').strip()

    # --- Pagination params per table ---
    pred_page = request.args.get('pred_page', 1, type=int)
    pred_size = request.args.get('pred_size', 10, type=int)
    pred_search = (request.args.get('pred_search') or '').strip()

    # Validate page sizes
    pred_size = pred_size if pred_size in [10, 25, 50] else 10

    # --- Fechas / helpers ---
    today = date.today()

    # --- Load available distribution runs (limit 50, newest first) ---
    runs = (
        PredictionRun.query
        .filter(PredictionRun.run_id.isnot(None))
        .filter(PredictionRun.run_id != "")
        .filter(PredictionRun.run_type == 'distribution')
        .order_by(PredictionRun.created_at.desc())
        .limit(50)
        .all()
    )

    # --- Determine selected_run_id (validate it exists) ---
    valid_run_ids = {r.run_id for r in runs}
    if run_id_filter and run_id_filter in valid_run_ids:
        selected_run_id = run_id_filter
    else:
        active_run = next((r for r in runs if r.is_active), None)
        if active_run:
            selected_run_id = active_run.run_id
        elif runs:
            selected_run_id = runs[0].run_id
        else:
            selected_run_id = None

    # --- Última semana de predicción (del run seleccionado) ---
    if selected_run_id:
        latest_week = (
            db.session.query(func.max(Prediction.target_period_start))
            .filter(Prediction.run_id == selected_run_id)
            .scalar()
        )
    else:
        latest_week = None

    # --- Query base de predicciones + joins ---
    pred_q = (
        db.session.query(Prediction, Product, Store)
        .join(Product, Prediction.product_id == Product.id)
        .join(Store, Prediction.store_id == Store.id)
    )

    # Always filter by selected run_id
    if selected_run_id:
        pred_q = pred_q.filter(Prediction.run_id == selected_run_id)
    
    # Only show rows with quantity > 0 (operational filter)
    pred_q = pred_q.filter(Prediction.quantity > 0)

    # Filtro tienda
    if store_filter:
        pred_q = pred_q.filter(Store.name == store_filter)

    # Filtros folio / responsable (filter within the selected run)
    if folio_filter:
        pred_q = pred_q.filter(Prediction.model_name.ilike(f"%Folio:%{folio_filter}%"))
    if responsable_filter:
        pred_q = pred_q.filter(Prediction.model_name.ilike(f"%Resp:%{responsable_filter}%"))

    # Search filter for predictions
    if pred_search:
        pred_q = pred_q.filter(
            or_(
                Product.sku.ilike(f"%{pred_search}%"),
                Product.name.ilike(f"%{pred_search}%"),
                Store.name.ilike(f"%{pred_search}%")
            )
        )

    pred_total = pred_q.count()
    predictions = (
        pred_q
        .order_by(Product.sku.asc(), Store.name.asc())
        .offset((pred_page - 1) * pred_size)
        .limit(pred_size)
        .all()
    )
    pred_pagination = Pagination(pred_page, pred_size, pred_total, predictions)

    # --- KPI (from full filtered set, not just current page) ---
    kpi_q = (
        db.session.query(
            func.coalesce(func.sum(Prediction.quantity), 0),
            func.count(func.distinct(Prediction.product_id)),
            func.count(func.distinct(Prediction.store_id))
        )
        .filter(Prediction.run_id == selected_run_id)
        .filter(Prediction.quantity > 0) if selected_run_id else None
    )
    if kpi_q and store_filter:
        kpi_q = kpi_q.join(Store, Prediction.store_id == Store.id).filter(Store.name == store_filter)
    kpi_result = kpi_q.first() if kpi_q else (0, 0, 0)
    kpi_units_suggested = int(kpi_result[0] or 0) if kpi_result else 0
    kpi_skus_distintos = int(kpi_result[1] or 0) if kpi_result else 0
    kpi_tiendas_alcanzadas = int(kpi_result[2] or 0) if kpi_result else 0

    # Stock CD hoy (total) - operational stock
    cd_op_stock = get_cd_operational_stock_bulk()
    kpi_stock_cd_total = sum(cd_op_stock.values()) if cd_op_stock else 0

    # --- Executive KPIs (lightweight aggregates) ---
    kpi_total_skus = Product.query.count()
    
    kpi_stores_with_stockout = 0
    kpi_pct_skus_no_movement = 0.0
    try:
        MOVEMENT_DAYS = 30
        cutoff_movement = today - timedelta(days=MOVEMENT_DAYS)

        skus_with_movement = (
            db.session.query(func.count(func.distinct(SalesWeeklyAgg.product_id)))
            .filter(SalesWeeklyAgg.week_start >= cutoff_movement)
            .filter(SalesWeeklyAgg.units > 0)
            .scalar() or 0
        )
        if kpi_total_skus > 0:
            kpi_pct_skus_no_movement = round(
                ((kpi_total_skus - skus_with_movement) / kpi_total_skus) * 100, 1
            )

        # Tiendas con stock cero: contar stores que no tienen ningún snapshot > 0 hoy
        stores_with_stock = (
            db.session.query(func.count(func.distinct(StockSnapshot.store_id)))
            .filter(StockSnapshot.quantity > 0)
            .scalar() or 0
        )
        total_stores = db.session.query(func.count(StockSnapshot.store_id.distinct())).scalar() or 0
        kpi_stores_with_stockout = max(0, total_stores - stores_with_stock)
    except Exception:
        pass

    # --- Lista de tiendas para el select ---
    stores = Store.query.order_by(Store.name.asc()).all()
    
    # --- CD Stock Health Distribution (lightweight aggregation) ---
    cd_health_data = {'healthy': 0, 'slow': 0, 'dead': 0, 'allocated': 0}
    try:
        DEAD_DAYS = 90
        SLOW_DAYS = 30
        cutoff_dead = today - timedelta(days=DEAD_DAYS)
        cutoff_slow = today - timedelta(days=SLOW_DAYS)
        
        last_sale_subq = (
            db.session.query(
                SalesWeeklyAgg.product_id,
                func.max(SalesWeeklyAgg.week_start).label('last_sale')
            )
            .filter(SalesWeeklyAgg.units > 0)
            .group_by(SalesWeeklyAgg.product_id)
            .subquery()
        )
        
        cd_with_sales = (
            db.session.query(
                StockCD.product_id,
                StockCD.quantity,
                last_sale_subq.c.last_sale
            )
            .outerjoin(last_sale_subq, StockCD.product_id == last_sale_subq.c.product_id)
            .filter(StockCD.as_of_date == today)
            .filter(StockCD.quantity > 0)
            .all()
        )
        
        allocated_subq = (
            db.session.query(
                DistributionPlanLine.product_id,
                func.sum(DistributionPlanLine.qty_planned).label('allocated_qty')
            )
            .join(DistributionPlan, DistributionPlanLine.plan_id == DistributionPlan.id)
            .filter(DistributionPlan.status.in_(['APPROVED', 'IN_PROGRESS', 'PACKED']))
            .group_by(DistributionPlanLine.product_id)
            .all()
        )
        allocated_map = {r.product_id: int(r.allocated_qty or 0) for r in allocated_subq}
        
        for row in cd_with_sales:
            qty = int(row.quantity or 0)
            last_sale = row.last_sale
            alloc = min(allocated_map.get(row.product_id, 0), qty)
            remaining = qty - alloc
            cd_health_data['allocated'] += alloc
            
            if remaining > 0:
                if last_sale is None or last_sale < cutoff_dead:
                    cd_health_data['dead'] += remaining
                elif last_sale < cutoff_slow:
                    cd_health_data['slow'] += remaining
                else:
                    cd_health_data['healthy'] += remaining
    except Exception:
        pass
    
    # --- Lightweight alerts summary for dashboard (cached) ---
    try:
        alerts_summary = get_alerts_summary(store_filter=store_filter)
    except Exception:
        alerts_summary = {'high_count': 0, 'medium_count': 0, 'low_count': 0, 'total_count': 0}

    return render_template(
        "dashboard.html",
        stores=stores,
        selected_store=store_filter,
        folio=folio_filter,
        responsable=responsable_filter,

        latest_week=latest_week,

        predictions=predictions,
        pred_pagination=pred_pagination,
        pred_search=pred_search,
        pred_size=pred_size,



        kpi_units_suggested=kpi_units_suggested,
        kpi_skus_distintos=kpi_skus_distintos,
        kpi_tiendas_alcanzadas=kpi_tiendas_alcanzadas,
        kpi_stock_cd_total=int(kpi_stock_cd_total or 0),
        kpi_total_skus=kpi_total_skus,
        kpi_pct_skus_no_movement=kpi_pct_skus_no_movement,
        kpi_stores_with_stockout=kpi_stores_with_stockout,

        cd_health_data=cd_health_data,

        active_simulations={
            sim_type: get_simulation_results(sim_type)
            for sim_type in ['distribution', 'rebalancing', 'forecast']
            if get_simulation_results(sim_type)
        },

        # Alerts summary (lightweight)
        alerts_summary=alerts_summary,

        # (opcional) por si después quieres mostrar “corrida actual”
        runs=runs,
        selected_run_id=selected_run_id,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DASHBOARD BY CATEGORY - Macro operational view per category
# ─────────────────────────────────────────────────────────────────────────────
@bp.route('/dashboard_category', methods=['GET'])
@login_required
@require_permission('dashboard:view')
def dashboard_category():
    """
    Dashboard by Category - Macro operational visibility based on recent sales and stock.
    Uses SalesWeeklyAgg for performance (indexed queries).
    """
    from sqlalchemy import distinct as sql_distinct
    
    # --- Get filter params ---
    selected_category = request.args.get('category', '').strip()
    window_days = int(request.args.get('window', 30))
    selected_store = request.args.get('store', '').strip()
    
    # Validate window
    if window_days not in [30, 60, 90]:
        window_days = 30
    
    # Calculate date window
    today = date.today()
    window_start = today - timedelta(days=window_days)
    
    # --- Get distinct categories (non-null, non-empty) ---
    categories = db.session.query(sql_distinct(Product.category)).filter(
        Product.category.isnot(None),
        Product.category != ''
    ).order_by(Product.category).all()
    categories = [c[0] for c in categories if c[0]]
    
    # --- Get stores for filter ---
    stores = Store.query.order_by(Store.name.asc()).all()
    
    # --- Default KPIs ---
    kpi_sales_units = 0
    kpi_avg_weekly_demand = 0.0
    kpi_cd_stock = 0
    kpi_stores_stock = 0
    
    # Chart data
    top_stores_chart = []
    stock_comparison = {'cd': 0, 'stores': 0}
    
    # Top 10 SKUs
    top_skus = []
    
    # Health proportions
    health_data = {'dead_slow': 0, 'healthy': 0}
    
    if selected_category:
        # --- Optimized queries using SalesWeeklyAgg.category index (no product_ids list) ---
        
        # Resolve store filter once
        store_id_filter = None
        if selected_store:
            store_obj = Store.query.filter_by(name=selected_store).first()
            if store_obj:
                store_id_filter = store_obj.id
        
        # --- KPI 1: Sales in window (using SalesWeeklyAgg.category index) ---
        sales_query = db.session.query(func.sum(SalesWeeklyAgg.units)).filter(
            SalesWeeklyAgg.category == selected_category,
            SalesWeeklyAgg.week_start >= window_start
        )
        if store_id_filter:
            sales_query = sales_query.filter(SalesWeeklyAgg.store_id == store_id_filter)
        kpi_sales_units = sales_query.scalar() or 0
        
        # --- KPI 2: Avg weekly demand ---
        weeks_in_window = max(window_days / 7, 1)
        kpi_avg_weekly_demand = round(kpi_sales_units / weeks_in_window, 1)
        
        # --- KPI 3: CD Stock (join Product for category filter) ---
        cd_stock_query = db.session.query(func.sum(StockCD.quantity)).join(
            Product, StockCD.product_id == Product.id
        ).filter(Product.category == selected_category)
        kpi_cd_stock = cd_stock_query.scalar() or 0
        
        # --- KPI 4: Stores Stock (join Product for category filter) ---
        stores_stock_query = db.session.query(func.sum(StockSnapshot.quantity)).join(
            Product, StockSnapshot.product_id == Product.id
        ).filter(Product.category == selected_category)
        if store_id_filter:
            stores_stock_query = stores_stock_query.filter(StockSnapshot.store_id == store_id_filter)
        kpi_stores_stock = stores_stock_query.scalar() or 0
        
        # --- Chart 1: Top 10 stores by category sales (using category index) ---
        top_stores_query = db.session.query(
            Store.name,
            func.sum(SalesWeeklyAgg.units).label('total_units')
        ).join(Store, SalesWeeklyAgg.store_id == Store.id).filter(
            SalesWeeklyAgg.category == selected_category,
            SalesWeeklyAgg.week_start >= window_start
        ).group_by(Store.name).order_by(func.sum(SalesWeeklyAgg.units).desc()).limit(10).all()
        
        top_stores_chart = [{'store': r[0], 'units': int(r[1] or 0)} for r in top_stores_query]
        
        # --- Chart 2: Stock comparison ---
        stock_comparison = {'cd': kpi_cd_stock, 'stores': kpi_stores_stock}
        
        # --- Top 10 SKUs by sales (using category index) ---
        top_skus_query = db.session.query(
            Product.sku,
            Product.name,
            func.sum(SalesWeeklyAgg.units).label('total_units')
        ).join(Product, SalesWeeklyAgg.product_id == Product.id).filter(
            SalesWeeklyAgg.category == selected_category,
            SalesWeeklyAgg.week_start >= window_start
        ).group_by(Product.sku, Product.name).order_by(func.sum(SalesWeeklyAgg.units).desc()).limit(10).all()
        
        top_skus = [{'sku': r[0], 'name': r[1], 'units': int(r[2] or 0)} for r in top_skus_query]
        
        # --- Health proportions (count by category in SQL) ---
        recent_window = today - timedelta(days=60)
        total_products = db.session.query(func.count(Product.id)).filter(
            Product.category == selected_category
        ).scalar() or 0
        
        active_products = db.session.query(func.count(sql_distinct(SalesWeeklyAgg.product_id))).filter(
            SalesWeeklyAgg.category == selected_category,
            SalesWeeklyAgg.week_start >= recent_window,
            SalesWeeklyAgg.units > 0
        ).scalar() or 0
        
        health_data['healthy'] = active_products
        health_data['dead_slow'] = max(total_products - active_products, 0)
    
    return render_template(
        'dashboard_category.html',
        categories=categories,
        selected_category=selected_category,
        stores=stores,
        selected_store=selected_store,
        window_days=window_days,
        
        kpi_sales_units=kpi_sales_units,
        kpi_avg_weekly_demand=kpi_avg_weekly_demand,
        kpi_cd_stock=kpi_cd_stock,
        kpi_stores_stock=kpi_stores_stock,
        
        top_stores_chart=top_stores_chart,
        stock_comparison=stock_comparison,
        top_skus=top_skus,
        health_data=health_data,
    )


@bp.route('/dashboard_category/no_movement')
@login_required
@require_permission('dashboard:view')
def category_no_movement():
    """
    Paginated list of SKUs with no movement (stock but no sales in window).
    Optimized: Uses category index directly, no product_ids materialization.
    """
    category = request.args.get('category', '')
    window_days = int(request.args.get('window_days', 30))
    store_name = request.args.get('store', '')
    page = int(request.args.get('page', 1))
    per_page = 10
    
    if not category:
        flash('Debe seleccionar una categoría.', 'warning')
        return redirect(url_for('dashboard.dashboard_category'))
    
    today = date.today()
    window_start = today - timedelta(days=window_days)
    
    store_id_filter = None
    if store_name:
        store_obj = Store.query.filter_by(name=store_name).first()
        if store_obj:
            store_id_filter = store_obj.id
    
    sales_subq = db.session.query(
        SalesWeeklyAgg.product_id,
        func.sum(SalesWeeklyAgg.units).label('total_sales')
    ).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.week_start >= window_start
    )
    if store_id_filter:
        sales_subq = sales_subq.filter(SalesWeeklyAgg.store_id == store_id_filter)
    sales_subq = sales_subq.group_by(SalesWeeklyAgg.product_id).subquery()
    
    last_sale_subq = db.session.query(
        SalesWeeklyAgg.product_id,
        func.max(SalesWeeklyAgg.week_start).label('last_sale_date')
    ).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.units > 0
    )
    if store_id_filter:
        last_sale_subq = last_sale_subq.filter(SalesWeeklyAgg.store_id == store_id_filter)
    last_sale_subq = last_sale_subq.group_by(SalesWeeklyAgg.product_id).subquery()
    
    cd_stock_subq = db.session.query(
        StockCD.product_id,
        func.sum(StockCD.quantity).label('stock_cd')
    ).join(Product, StockCD.product_id == Product.id).filter(
        Product.category == category
    ).group_by(StockCD.product_id).subquery()
    
    store_stock_subq = db.session.query(
        StockSnapshot.product_id,
        func.sum(StockSnapshot.quantity).label('stock_stores')
    ).join(Product, StockSnapshot.product_id == Product.id).filter(
        Product.category == category
    )
    if store_id_filter:
        store_stock_subq = store_stock_subq.filter(StockSnapshot.store_id == store_id_filter)
    store_stock_subq = store_stock_subq.group_by(StockSnapshot.product_id).subquery()
    
    main_query = db.session.query(
        Product.id,
        Product.sku,
        Product.name,
        Product.eligible_for_distribution,
        Product.risk_score,
        func.coalesce(sales_subq.c.total_sales, 0).label('total_sales'),
        func.coalesce(cd_stock_subq.c.stock_cd, 0).label('stock_cd'),
        func.coalesce(store_stock_subq.c.stock_stores, 0).label('stock_stores'),
        last_sale_subq.c.last_sale_date.label('last_sale_date')
    ).outerjoin(sales_subq, Product.id == sales_subq.c.product_id
    ).outerjoin(cd_stock_subq, Product.id == cd_stock_subq.c.product_id
    ).outerjoin(store_stock_subq, Product.id == store_stock_subq.c.product_id
    ).outerjoin(last_sale_subq, Product.id == last_sale_subq.c.product_id
    ).filter(
        Product.category == category,
        func.coalesce(sales_subq.c.total_sales, 0) == 0,
        (func.coalesce(cd_stock_subq.c.stock_cd, 0) + func.coalesce(store_stock_subq.c.stock_stores, 0)) > 0
    )
    
    total_count = main_query.count()
    total_pages = max((total_count + per_page - 1) // per_page, 1)
    page = max(1, min(page, total_pages))
    
    results = main_query.order_by(
        (func.coalesce(cd_stock_subq.c.stock_cd, 0) + func.coalesce(store_stock_subq.c.stock_stores, 0)).desc(),
        Product.sku
    ).offset((page - 1) * per_page).limit(per_page).all()
    
    items = []
    for r in results:
        total_stock = int(r.stock_cd or 0) + int(r.stock_stores or 0)
        last_sale = r.last_sale_date.strftime('%Y-%m-%d') if r.last_sale_date else None
        risk_band = None
        if r.risk_score is not None:
            if r.risk_score >= 70:
                risk_band = 'HIGH'
            elif r.risk_score >= 40:
                risk_band = 'MEDIUM'
            else:
                risk_band = 'LOW'
        items.append({
            'id': r.id,
            'sku': r.sku,
            'name': r.name,
            'category': category,
            'stock_cd': int(r.stock_cd or 0),
            'stock_stores': int(r.stock_stores or 0),
            'total_stock': total_stock,
            'last_sale': last_sale,
            'flagged': not r.eligible_for_distribution,
            'risk_score': r.risk_score,
            'risk_band': risk_band
        })
    
    return render_template(
        'category_no_movement.html',
        category=category,
        window_days=window_days,
        store_name=store_name,
        items=items,
        total_count=total_count,
        page=page,
        total_pages=total_pages
    )


@bp.route('/dashboard_category/no_movement/export')
@login_required
@require_permission('dashboard:view')
def category_no_movement_export():
    """
    Export full list of no-movement SKUs to Excel.
    """
    category = request.args.get('category', '')
    window_days = int(request.args.get('window_days', 30))
    store_name = request.args.get('store', '')
    
    if not category:
        flash('Debe seleccionar una categoría.', 'warning')
        return redirect(url_for('dashboard.dashboard_category'))
    
    today = date.today()
    window_start = today - timedelta(days=window_days)
    
    store_id_filter = None
    if store_name:
        store_obj = Store.query.filter_by(name=store_name).first()
        if store_obj:
            store_id_filter = store_obj.id
    
    sales_subq = db.session.query(
        SalesWeeklyAgg.product_id,
        func.sum(SalesWeeklyAgg.units).label('total_sales')
    ).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.week_start >= window_start
    )
    if store_id_filter:
        sales_subq = sales_subq.filter(SalesWeeklyAgg.store_id == store_id_filter)
    sales_subq = sales_subq.group_by(SalesWeeklyAgg.product_id).subquery()
    
    last_sale_subq = db.session.query(
        SalesWeeklyAgg.product_id,
        func.max(SalesWeeklyAgg.week_start).label('last_sale_date')
    ).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.units > 0
    )
    if store_id_filter:
        last_sale_subq = last_sale_subq.filter(SalesWeeklyAgg.store_id == store_id_filter)
    last_sale_subq = last_sale_subq.group_by(SalesWeeklyAgg.product_id).subquery()
    
    cd_stock_subq = db.session.query(
        StockCD.product_id,
        func.sum(StockCD.quantity).label('stock_cd')
    ).join(Product, StockCD.product_id == Product.id).filter(
        Product.category == category
    ).group_by(StockCD.product_id).subquery()
    
    store_stock_subq = db.session.query(
        StockSnapshot.product_id,
        func.sum(StockSnapshot.quantity).label('stock_stores')
    ).join(Product, StockSnapshot.product_id == Product.id).filter(
        Product.category == category
    )
    if store_id_filter:
        store_stock_subq = store_stock_subq.filter(StockSnapshot.store_id == store_id_filter)
    store_stock_subq = store_stock_subq.group_by(StockSnapshot.product_id).subquery()
    
    results = db.session.query(
        Product.sku,
        Product.name,
        func.coalesce(cd_stock_subq.c.stock_cd, 0).label('stock_cd'),
        func.coalesce(store_stock_subq.c.stock_stores, 0).label('stock_stores'),
        last_sale_subq.c.last_sale_date.label('last_sale_date')
    ).outerjoin(sales_subq, Product.id == sales_subq.c.product_id
    ).outerjoin(cd_stock_subq, Product.id == cd_stock_subq.c.product_id
    ).outerjoin(store_stock_subq, Product.id == store_stock_subq.c.product_id
    ).outerjoin(last_sale_subq, Product.id == last_sale_subq.c.product_id
    ).filter(
        Product.category == category,
        func.coalesce(sales_subq.c.total_sales, 0) == 0,
        (func.coalesce(cd_stock_subq.c.stock_cd, 0) + func.coalesce(store_stock_subq.c.stock_stores, 0)) > 0
    ).order_by(
        (func.coalesce(cd_stock_subq.c.stock_cd, 0) + func.coalesce(store_stock_subq.c.stock_stores, 0)).desc(),
        Product.sku
    ).all()
    
    rows = []
    for r in results:
        total_stock = int(r.stock_cd or 0) + int(r.stock_stores or 0)
        last_sale = r.last_sale_date.strftime('%Y-%m-%d') if r.last_sale_date else ''
        rows.append({
            'SKU': r.sku,
            'Producto': r.name,
            'Categoría': category,
            'Stock CD': int(r.stock_cd or 0),
            'Stock Tiendas': int(r.stock_stores or 0),
            'Stock Total': total_stock,
            'Última Venta': last_sale
        })
    
    df = pd.DataFrame(rows)
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Sin Movimiento')
    output.seek(0)
    
    filename = f"sin_movimiento_{category}_{window_days}d.xlsx"
    return send_file(
        output,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=filename
    )




@bp.route('/dashboard_category/no_movement/flag_all', methods=['POST'])
@login_required
@require_permission('slow_stock:run')
def flag_slow_stock_all_no_movement():
    """
    Bulk flag ALL no-movement SKUs for the given category/window/store filters.
    Processes in batches for performance.
    """
    category = request.form.get('category', '')
    window_days = int(request.form.get('window_days', 30))
    store_name = request.form.get('store', '')
    return_url = request.form.get('return_url')
    
    if not category:
        flash('Debe seleccionar una categoría.', 'warning')
        return redirect(return_url or url_for('dashboard.dashboard_category'))
    
    today = date.today()
    window_start = today - timedelta(days=window_days)
    
    store_id_filter = None
    if store_name:
        store_obj = Store.query.filter_by(name=store_name).first()
        if store_obj:
            store_id_filter = store_obj.id
    
    # Build the same query as category_no_movement but get all product IDs
    sales_subq = db.session.query(
        SalesWeeklyAgg.product_id,
        func.sum(SalesWeeklyAgg.units).label('total_sales')
    ).filter(
        SalesWeeklyAgg.category == category,
        SalesWeeklyAgg.week_start >= window_start
    )
    if store_id_filter:
        sales_subq = sales_subq.filter(SalesWeeklyAgg.store_id == store_id_filter)
    sales_subq = sales_subq.group_by(SalesWeeklyAgg.product_id).subquery()
    
    cd_stock_subq = db.session.query(
        StockCD.product_id,
        func.sum(StockCD.quantity).label('stock_cd')
    ).join(Product, StockCD.product_id == Product.id).filter(
        Product.category == category
    ).group_by(StockCD.product_id).subquery()
    
    store_stock_subq = db.session.query(
        StockSnapshot.product_id,
        func.sum(StockSnapshot.quantity).label('stock_stores')
    ).join(Product, StockSnapshot.product_id == Product.id).filter(
        Product.category == category
    )
    if store_id_filter:
        store_stock_subq = store_stock_subq.filter(StockSnapshot.store_id == store_id_filter)
    store_stock_subq = store_stock_subq.group_by(StockSnapshot.product_id).subquery()
    
    # Get all product IDs matching no-movement criteria
    product_ids = db.session.query(Product.id).outerjoin(
        sales_subq, Product.id == sales_subq.c.product_id
    ).outerjoin(
        cd_stock_subq, Product.id == cd_stock_subq.c.product_id
    ).outerjoin(
        store_stock_subq, Product.id == store_stock_subq.c.product_id
    ).filter(
        Product.category == category,
        Product.eligible_for_distribution == True,
        func.coalesce(sales_subq.c.total_sales, 0) == 0,
        (func.coalesce(cd_stock_subq.c.stock_cd, 0) + func.coalesce(store_stock_subq.c.stock_stores, 0)) > 0
    ).all()
    
    product_ids = [pid[0] for pid in product_ids]
    
    if not product_ids:
        flash('No se encontraron SKUs sin movimiento para marcar.', 'info')
        return redirect(return_url or url_for('dashboard.dashboard_category', category=category, window=window_days, store=store_name))
    
    # Process in batches
    flagged = 0
    batch_size = 100
    
    for i in range(0, len(product_ids), batch_size):
        batch = product_ids[i:i + batch_size]
        products = Product.query.filter(Product.id.in_(batch)).all()
        
        for product in products:
            risk_score, risk_reason = compute_risk_score(product.id)
            product.eligible_for_distribution = False
            product.risk_score = risk_score
            product.risk_reason = risk_reason
            flagged += 1
    
    try:
        db.session.commit()
        
        log_audit(
            action='slow_stock.flag_all_no_movement',
            status='success',
            message=f'Bulk flagged {flagged} no-movement products for category {category}',
            metadata={
                'count': flagged,
                'category': category,
                'window_days': window_days,
                'store': store_name
            }
        )
        
        flash(f'{flagged} SKUs sin movimiento marcados para gestión de stock lento.', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al marcar productos: {str(e)}', 'danger')
        log_audit(
            action='slow_stock.flag_all_no_movement',
            status='fail',
            message=str(e)
        )
    
    return redirect(return_url or url_for('dashboard.category_no_movement', category=category, window_days=window_days, store=store_name))


@bp.route('/dashboard_category/no_movement/export_selected', methods=['POST'])
@login_required
@require_permission('dashboard:view')
def category_no_movement_export_selected():
    """Export selected no-movement SKUs to Excel."""
    product_ids_raw = request.form.get('product_ids', '')
    category = request.form.get('category', 'export')
    
    product_ids = []
    if product_ids_raw:
        product_ids = [pid.strip() for pid in product_ids_raw.split(',') if pid.strip()]
    
    if not product_ids:
        flash('No se seleccionaron productos para exportar.', 'warning')
        return redirect(request.referrer or url_for('dashboard.dashboard_category'))
    
    # Fetch products with stock info
    products = Product.query.filter(Product.id.in_([int(pid) for pid in product_ids])).all()
    
    rows = []
    for p in products:
        stock_cd = db.session.query(func.coalesce(func.sum(StockCD.quantity), 0)).filter(
            StockCD.product_id == p.id
        ).scalar() or 0
        
        stock_stores = db.session.query(func.coalesce(func.sum(StockSnapshot.quantity), 0)).filter(
            StockSnapshot.product_id == p.id
        ).scalar() or 0
        
        rows.append({
            'SKU': p.sku,
            'Producto': p.name,
            'Categoría': p.category,
            'Stock CD': stock_cd,
            'Stock Tiendas': stock_stores,
            'Stock Total': stock_cd + stock_stores,
            'Marcado Stock Lento': 'Sí' if not p.eligible_for_distribution else 'No',
            'Riesgo': p.risk_score if p.risk_score else ''
        })
    
    df = pd.DataFrame(rows)
    
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Seleccionados')
    output.seek(0)
    
    filename = f"sin_movimiento_seleccionados_{category}.xlsx"
    
    return send_file(
        output,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=filename
    )


