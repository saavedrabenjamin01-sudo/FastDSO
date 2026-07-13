"""
Blueprint de carga de datos de FastDSO.

Rutas:
  /upload               — distribución desde archivo SKU (genera predicciones)
  /generate_from_pending — distribución desde SKUs en sesión
  /sales_macro_upload   — carga de ventas semanales macro
  /stock                — carga de stock de tiendas
  /stock_cd             — carga de stock CD
  /stock_query          — consulta de inventario multi-fuente
  /stock_query/export   — exportar stock query a Excel
  /product/<id>/clear_hold — liberar hold de un SKU
  /export_predictions   — exportar distribución a Excel
  /reset_*              — limpieza de datos (Admin)

Background tasks:
  process_macro_sales_upload — job asíncrono de carga de ventas macro
  process_sales_upload       — job asíncrono de carga de ventas granular
  process_stock_cd_upload    — job asíncrono de carga de stock CD
"""
import logging
import math
import os
import uuid
from collections import defaultdict
from datetime import date, datetime, timedelta
from io import BytesIO

import pandas as pd
from flask import (
    Blueprint, abort, flash, jsonify, redirect,
    render_template, request, send_file, session, url_for,
)
from flask_login import current_user, login_required
from sqlalchemy import func

from extensions import db
from models import (
    DistributionRecord,
    InventoryBaseline, InventoryEvent,
    Prediction, PredictionRun, Product,
    Run,
    SalesWeeklyAgg,
    SkuLifecycle, SkuStoreLifecycle,
    StockCD, StockSnapshot,
    Store,
    WmsInventory, WmsLocation, WmsMoveLine, WmsMoveRun, WmsMovement, WmsWarehouse,
)
from utils import (
    Pagination,
    _get_baseline_date,
    get_analysis_end_date,
    get_cd_operational_stock,
    get_cd_stock_map,
    get_isolated_session,
    get_store_operational_stock_bulk,
    log_audit,
    normalize_sku,
    paginate_list,
    require_permission,
    update_job_status,
)

logger = logging.getLogger(__name__)

bp = Blueprint('uploads', __name__)

# Ruta base del proyecto (un nivel sobre blueprints/)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
AI_ENABLED = os.environ.get('AI_ENABLED', 'false').lower() in ('1', 'true', 'yes')



def process_macro_sales_upload(job_id, payload):
    """Background task to process macro sales upload - aggregates to weekly data."""
    import os
    
    filepath = payload.get('filepath')
    load_mode = payload.get('load_mode', 'replace_range')
    user_id = payload.get('user_id')
    
    session = get_isolated_session()
    try:
        update_job_status(job_id, progress=5, message='Leyendo archivo...')
        
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, dtype=str)
        else:
            df = pd.read_excel(filepath, dtype=str)
        
        total_rows = len(df)
        update_job_status(job_id, progress=10, message=f'Procesando {total_rows} filas...')
        
        df.columns = [str(c).strip().lower() for c in df.columns]
        
        needed = {'sku', 'store', 'date', 'quantity'}
        if not needed.issubset(set(df.columns)):
            update_job_status(job_id, status='error', progress=100, 
                            message='Archivo debe tener columnas: sku, store, date, quantity')
            return
        
        df['sku'] = df['sku'].apply(normalize_sku)
        df['store'] = df['store'].astype(str).str.strip()
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(0).astype(int)
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        has_product_name = 'product_name' in df.columns
        has_category = 'category' in df.columns
        has_duv = 'duv' in df.columns
        has_duc = 'duc' in df.columns
        
        if has_product_name:
            df['product_name'] = df['product_name'].astype(str).str.strip()
        if has_category:
            df['category'] = df['category'].astype(str).str.strip()
            df['category'] = df['category'].replace(['', 'nan', 'None'], None)
        
        duv_map = {}
        duc_map = {}
        if has_duv or has_duc:
            if has_duv:
                df['duv_parsed'] = pd.to_numeric(df['duv'], errors='coerce')
                df.loc[df['duv_parsed'] < 0, 'duv_parsed'] = None
            if has_duc:
                df['duc_parsed'] = pd.to_numeric(df['duc'], errors='coerce')
                df.loc[df['duc_parsed'] < 0, 'duc_parsed'] = None
            
            for sku in df['sku'].unique():
                sku_rows = df[df['sku'] == sku]
                if has_duv:
                    duv_vals = sku_rows['duv_parsed'].dropna()
                    if len(duv_vals) > 0:
                        duv_map[sku] = int(duv_vals.iloc[0])
                if has_duc:
                    duc_vals = sku_rows['duc_parsed'].dropna()
                    if len(duc_vals) > 0:
                        duc_map[sku] = int(duc_vals.iloc[0])
        
        df = df.dropna(subset=['date'])
        df['week_start'] = df['date'].apply(lambda d: d - timedelta(days=d.weekday()))
        
        update_job_status(job_id, progress=20, message='Preparando productos y tiendas...')
        
        existing_products = {}
        for p in session.query(Product).all():
            existing_products[p.sku] = p
            existing_products[normalize_sku(p.sku)] = p
        existing_stores = {s.name: s for s in session.query(Store).all()}
        
        new_products = []
        new_stores = []
        
        unique_skus = df['sku'].unique()
        for sku in unique_skus:
            if sku not in existing_products:
                row = df[df['sku'] == sku].iloc[0]
                name = row.get('product_name', sku) if has_product_name else sku
                cat = row.get('category') if has_category else None
                new_products.append({'sku': sku, 'name': name, 'category': cat})
        
        unique_stores = df['store'].unique()
        for store_name in unique_stores:
            if store_name not in existing_stores:
                new_stores.append({'name': store_name})
        
        if new_products:
            session.execute(Product.__table__.insert(), new_products)
            session.commit()
            existing_products = {}
            for p in session.query(Product).all():
                existing_products[p.sku] = p
                existing_products[normalize_sku(p.sku)] = p
        
        if new_stores:
            session.execute(Store.__table__.insert(), new_stores)
            session.commit()
            existing_stores = {s.name: s for s in session.query(Store).all()}
        
        update_job_status(job_id, progress=35, message='Actualizando categorías de productos...')
        
        if has_category:
            category_updates = 0
            for sku in unique_skus:
                prod = existing_products.get(sku)
                if prod and not prod.category:
                    cat_val = df[df['sku'] == sku]['category'].dropna().unique()
                    if len(cat_val) > 0 and cat_val[0]:
                        session.query(Product).filter(Product.id == prod.id).update({'category': cat_val[0]})
                        category_updates += 1
            if category_updates > 0:
                session.commit()
        
        update_job_status(job_id, progress=50, message='Agregando ventas por semana...')
        
        df['product_id'] = df['sku'].map(lambda x: existing_products[x].id)
        df['store_id'] = df['store'].map(lambda x: existing_stores[x].id)
        
        agg_df = df.groupby(['product_id', 'store_id', 'week_start']).agg({
            'quantity': 'sum'
        }).reset_index()
        agg_df.rename(columns={'quantity': 'units'}, inplace=True)
        
        if has_category:
            cat_map = {}
            for sku, prod in existing_products.items():
                cat_map[prod.id] = prod.category
            agg_df['category'] = agg_df['product_id'].map(cat_map)
        else:
            agg_df['category'] = None
        
        update_job_status(job_id, progress=65, message=f'Guardando {len(agg_df)} registros semanales...')
        
        weeks_in_upload = set(agg_df['week_start'].unique())
        
        if load_mode == 'replace_range' and weeks_in_upload:
            session.query(SalesWeeklyAgg).filter(
                SalesWeeklyAgg.week_start.in_(weeks_in_upload)
            ).delete(synchronize_session=False)
            session.commit()
        
        chunk_size = 1000
        records = agg_df.to_dict('records')
        total_inserted = 0
        
        for i in range(0, len(records), chunk_size):
            chunk = records[i:i+chunk_size]
            
            if load_mode == 'append_range':
                for rec in chunk:
                    existing = session.query(SalesWeeklyAgg).filter(
                        SalesWeeklyAgg.product_id == rec['product_id'],
                        SalesWeeklyAgg.store_id == rec['store_id'],
                        SalesWeeklyAgg.week_start == rec['week_start']
                    ).first()
                    if existing:
                        existing.units += rec['units']
                    else:
                        session.add(SalesWeeklyAgg(**rec))
            else:
                session.execute(SalesWeeklyAgg.__table__.insert(), chunk)
            
            session.commit()
            total_inserted += len(chunk)
            progress = 65 + int(30 * (i + chunk_size) / len(records))
            update_job_status(job_id, progress=min(progress, 95), 
                            message=f'Insertando... {total_inserted}/{len(records)}')
        
        update_job_status(job_id, progress=93, message='Creando eventos de venta...')
        
        sales_batch_id = str(uuid.uuid4())
        sales_event_inserts = []
        daily_sales = df.groupby(['product_id', 'store_id', 'date']).agg({'quantity': 'sum'}).reset_index()
        for _, srow in daily_sales.iterrows():
            pid = int(srow['product_id'])
            sid = int(srow['store_id'])
            qty = int(srow['quantity'])
            raw_d = srow['date']
            if pd.isna(raw_d) or qty == 0:
                continue
            ev_date = raw_d.date() if hasattr(raw_d, 'date') else raw_d
            sales_event_inserts.append({
                'event_type': 'STORE_SALE',
                'event_date': ev_date,
                'product_id': pid,
                'store_id': sid,
                'qty_delta': -abs(qty),
                'ref_type': 'macro_sales_upload',
                'ref_id': sales_batch_id,
                'note': None,
                'created_by_user_id': user_id,
                'created_at': datetime.utcnow(),
            })
        
        if sales_event_inserts:
            ev_chunk = 1000
            for i in range(0, len(sales_event_inserts), ev_chunk):
                session.execute(InventoryEvent.__table__.insert(), sales_event_inserts[i:i+ev_chunk])
            session.commit()
        
        print(f"[INVENTORY] Macro sales: {len(sales_event_inserts)} STORE_SALE events created (batch={sales_batch_id})")
        
        update_job_status(job_id, progress=96, message='Actualizando lifecycle SKUs...')
        
        lifecycle_store_df = df.groupby(['product_id', 'store_id']).agg({
            'date': 'max'
        }).reset_index()
        lifecycle_store_df.rename(columns={'date': 'last_sale_date_store'}, inplace=True)
        
        lifecycle_global_df = df.groupby(['product_id']).agg({
            'date': 'max'
        }).reset_index()
        lifecycle_global_df.rename(columns={'date': 'last_sale_date_global'}, inplace=True)
        
        for _, row in lifecycle_store_df.iterrows():
            pid = int(row['product_id'])
            sid = int(row['store_id'])
            raw_date = row['last_sale_date_store']
            if pd.isna(raw_date):
                continue
            last_date = raw_date.date() if hasattr(raw_date, 'date') else raw_date
            if not last_date:
                continue
            
            existing = session.query(SkuStoreLifecycle).filter(
                SkuStoreLifecycle.product_id == pid,
                SkuStoreLifecycle.store_id == sid
            ).first()
            
            if existing:
                if existing.last_sale_date_store is None or last_date > existing.last_sale_date_store:
                    existing.last_sale_date_store = last_date
                    existing.updated_at = datetime.utcnow()
            else:
                session.add(SkuStoreLifecycle(
                    product_id=pid,
                    store_id=sid,
                    last_sale_date_store=last_date,
                    updated_at=datetime.utcnow()
                ))
        
        session.commit()
        
        sku_to_pid = {sku: prod.id for sku, prod in existing_products.items()}
        pid_to_sku = {prod.id: sku for sku, prod in existing_products.items()}
        
        for _, row in lifecycle_global_df.iterrows():
            pid = int(row['product_id'])
            raw_date = row['last_sale_date_global']
            sku = pid_to_sku.get(pid)
            
            last_date = None
            if not pd.isna(raw_date):
                last_date = raw_date.date() if hasattr(raw_date, 'date') else raw_date
            
            duv_val = duv_map.get(sku) if sku else None
            duc_val = duc_map.get(sku) if sku else None
            
            if not last_date and duv_val is None and duc_val is None:
                continue
            
            existing = session.query(SkuLifecycle).filter(
                SkuLifecycle.product_id == pid
            ).first()
            
            if existing:
                if last_date and (existing.last_sale_date_global is None or last_date > existing.last_sale_date_global):
                    existing.last_sale_date_global = last_date
                if duv_val is not None:
                    existing.days_since_last_sale_global = duv_val
                if duc_val is not None:
                    existing.days_since_last_purchase_global = duc_val
                existing.updated_at = datetime.utcnow()
            else:
                session.add(SkuLifecycle(
                    product_id=pid,
                    last_sale_date_global=last_date,
                    days_since_last_sale_global=duv_val,
                    days_since_last_purchase_global=duc_val,
                    updated_at=datetime.utcnow()
                ))
        
        session.commit()
        
        processed_pids = set(lifecycle_global_df['product_id'].unique())
        for sku, duv_val in duv_map.items():
            pid = sku_to_pid.get(sku)
            if not pid or pid in processed_pids:
                continue
            duc_val = duc_map.get(sku)
            existing = session.query(SkuLifecycle).filter(SkuLifecycle.product_id == pid).first()
            if existing:
                existing.days_since_last_sale_global = duv_val
                if duc_val is not None:
                    existing.days_since_last_purchase_global = duc_val
                existing.updated_at = datetime.utcnow()
            else:
                session.add(SkuLifecycle(
                    product_id=pid,
                    days_since_last_sale_global=duv_val,
                    days_since_last_purchase_global=duc_val,
                    updated_at=datetime.utcnow()
                ))
            processed_pids.add(pid)
        
        for sku, duc_val in duc_map.items():
            pid = sku_to_pid.get(sku)
            if not pid or pid in processed_pids:
                continue
            existing = session.query(SkuLifecycle).filter(SkuLifecycle.product_id == pid).first()
            if existing:
                existing.days_since_last_purchase_global = duc_val
                existing.updated_at = datetime.utcnow()
            else:
                session.add(SkuLifecycle(
                    product_id=pid,
                    days_since_last_purchase_global=duc_val,
                    updated_at=datetime.utcnow()
                ))
        
        session.commit()
        
        try:
            os.remove(filepath)
        except:
            pass
        
        session.close()
        
        duv_count = len(duv_map)
        duc_count = len(duc_map)
        msg = f'Ventas macro cargadas: {len(agg_df)} registros semanales de {total_rows} filas originales (lifecycle actualizado'
        if duv_count or duc_count:
            msg += f', DUV: {duv_count}, DUC: {duc_count}'
        msg += ')'
        update_job_status(
            job_id,
            status='done',
            progress=100,
            message=msg,
            result={
                'records_created': len(agg_df),
                'total_rows': total_rows,
                'weeks': len(weeks_in_upload),
                'new_products': len(new_products),
                'new_stores': len(new_stores)
            }
        )
        
    except Exception as e:
        session.rollback()
        session.close()
        update_job_status(job_id, status='error', progress=100, message=f'Error: {str(e)[:400]}')
        raise


def process_sales_upload(job_id, payload):
    """Background task to process Sales upload with bulk operations and prediction generation. Uses isolated session."""
    import os
    from uuid import uuid4
    
    filepath = payload.get('filepath')
    analysis_mode = payload.get('analysis_mode', 'sma3_min3')
    meta = payload.get('meta', {})
    user_id = payload.get('user_id')
    original_filename = payload.get('original_filename', 'unknown')
    
    session = get_isolated_session()
    try:
        update_job_status(job_id, progress=10, message='Leyendo archivo...')
        
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, dtype=str)
        else:
            df = pd.read_excel(filepath, dtype=str)
        
        total_rows = len(df)
        update_job_status(job_id, progress=15, message=f'Procesando {total_rows} filas...')
        
        df.columns = [str(c).strip().lower() for c in df.columns]
        needed = {'sku', 'product_name', 'store', 'quantity', 'date'}
        if not needed.issubset(set(df.columns)):
            update_job_status(job_id, status='error', progress=100, 
                            message='Archivo debe tener columnas: sku, product_name, store, quantity, date')
            return
        
        df['sku'] = df['sku'].apply(normalize_sku)
        df['product_name'] = df['product_name'].astype(str).str.strip()
        df['store'] = df['store'].astype(str).str.strip()
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(0).astype(int)
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Optional category column
        has_category = 'category' in df.columns
        if has_category:
            df['category'] = df['category'].astype(str).str.strip()
            df['category'] = df['category'].replace(['', 'nan', 'None', 'NaN'], None)
        
        sales_run_id = str(uuid.uuid4())
        sales_run = Run(
            run_id=sales_run_id,
            run_type='sales_upload',
            user_id=user_id,
            folio=meta.get("folio"),
            responsable=meta.get("responsable"),
            categoria=meta.get("categoria"),
            notes=meta.get("fecha_doc"),
            status='completed',
            rows_count=total_rows
        )
        session.add(sales_run)
        session.commit()
        
        update_job_status(job_id, progress=25, message='Cargando productos y tiendas existentes...')
        
        unique_skus = list(df['sku'].unique())
        unique_store_names = list(df['store'].unique())
        
        existing_products = {}
        batch_size = 500
        for i in range(0, len(unique_skus), batch_size):
            sku_batch = unique_skus[i:i + batch_size]
            for p in session.query(Product).filter(Product.sku.in_(sku_batch)).all():
                existing_products[p.sku] = p.id
                existing_products[normalize_sku(p.sku)] = p.id
        
        existing_stores = {}
        for i in range(0, len(unique_store_names), batch_size):
            store_batch = unique_store_names[i:i + batch_size]
            for s in session.query(Store).filter(Store.name.in_(store_batch)).all():
                existing_stores[s.name] = s.id
        
        # Build unique SKU dataframe with optional category
        cols_for_unique = ['sku', 'product_name']
        if has_category:
            cols_for_unique.append('category')
        unique_sku_df = df[cols_for_unique].drop_duplicates('sku')
        
        # Prepare category map from upload data for existing product updates
        sku_category_map = {}
        if has_category:
            for _, row in unique_sku_df.iterrows():
                cat_val = row.get('category')
                if cat_val and cat_val not in [None, 'None', 'nan', '']:
                    sku_category_map[row['sku']] = cat_val
        
        new_products = []
        for _, row in unique_sku_df.iterrows():
            if row['sku'] not in existing_products:
                prod_data = {'sku': row['sku'], 'name': row['product_name']}
                if has_category:
                    cat_val = row.get('category')
                    if cat_val and cat_val not in [None, 'None', 'nan', '']:
                        prod_data['category'] = cat_val
                new_products.append(prod_data)
        
        if new_products:
            update_job_status(job_id, progress=30, message=f'Creando {len(new_products)} productos nuevos...')
            session.execute(Product.__table__.insert(), new_products)
            session.commit()
            new_skus = [np['sku'] for np in new_products]
            for i in range(0, len(new_skus), batch_size):
                sku_batch = new_skus[i:i + batch_size]
                for p in session.query(Product).filter(Product.sku.in_(sku_batch)).all():
                    existing_products[p.sku] = p.id
        
        # Update category for existing products with NULL category
        if has_category and sku_category_map:
            category_updates = 0
            category_mismatches = 0
            existing_skus_to_check = [sku for sku in sku_category_map.keys() if sku in existing_products]
            for i in range(0, len(existing_skus_to_check), batch_size):
                sku_batch = existing_skus_to_check[i:i + batch_size]
                for prod in session.query(Product).filter(Product.sku.in_(sku_batch)).all():
                    incoming_cat = sku_category_map.get(prod.sku)
                    if incoming_cat:
                        if not prod.category:
                            prod.category = incoming_cat
                            category_updates += 1
                        elif prod.category != incoming_cat:
                            logger.debug(f"Category mismatch for SKU {prod.sku}: existing={prod.category}, incoming={incoming_cat}")
                            category_mismatches += 1
            if category_updates > 0:
                session.commit()
                print(f"Updated category for {category_updates} existing products, {category_mismatches} mismatches logged")
        
        new_stores = [{'name': s} for s in unique_store_names if s not in existing_stores]
        
        if new_stores:
            update_job_status(job_id, progress=35, message=f'Creando {len(new_stores)} tiendas nuevas...')
            session.execute(Store.__table__.insert(), new_stores)
            session.commit()
            new_names = [ns['name'] for ns in new_stores]
            for i in range(0, len(new_names), batch_size):
                name_batch = new_names[i:i + batch_size]
                for s in session.query(Store).filter(Store.name.in_(name_batch)).all():
                    existing_stores[s.name] = s.id
        
        update_job_status(job_id, progress=45, message='Preparando registros de ventas...')
        
        dist_records = []
        for _, row in df.iterrows():
            pid = existing_products.get(row['sku'])
            sid = existing_stores.get(row['store'])
            if pid and sid and pd.notna(row['date']):
                dist_records.append({
                    'product_id': pid,
                    'store_id': sid,
                    'quantity': int(row['quantity']),
                    'event_date': row['date'].date(),
                    'run_id': sales_run_id
                })
        
        update_job_status(job_id, progress=55, message=f'Insertando {len(dist_records)} registros...')
        
        insert_batch = 1000
        for i in range(0, len(dist_records), insert_batch):
            batch = dist_records[i:i + insert_batch]
            session.execute(DistributionRecord.__table__.insert(), batch)
            progress = 55 + int(20 * (i + len(batch)) / len(dist_records))
            update_job_status(job_id, progress=progress, message=f'Insertando {i + len(batch)}/{len(dist_records)}...')
        
        session.commit()
        session.close()
        
        update_job_status(job_id, progress=80, message='Generando predicciones...')
        
        run_id, n_preds, _, _, _ = generate_predictions(mode=analysis_mode, meta=meta, df=df, sales_run_id=sales_run_id)
        
        update_job_status(job_id, progress=95, message='Finalizando...')
        
        try:
            os.remove(filepath)
        except:
            pass
        
        msg = f'Ventas cargadas: {len(dist_records)} registros. Predicciones: {n_preds}'
        update_job_status(
            job_id,
            status='done',
            progress=100,
            message=msg,
            result={
                'records_created': len(dist_records),
                'predictions': n_preds,
                'total_rows': total_rows,
                'sales_run_id': sales_run_id,
                'prediction_run_id': run_id
            }
        )
        
    except Exception as e:
        session.rollback()
        session.close()
        update_job_status(job_id, status='error', progress=100, message=f'Error: {str(e)[:400]}')
        raise


@bp.route('/upload', methods=['GET', 'POST'])
@login_required
@require_permission('sales:upload')
def upload():
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    
    has_stock = db.session.query(StockSnapshot.id).first() is not None
    require_stock_confirm = not has_stock

    if request.method == 'POST':
        if require_stock_confirm and not request.form.get('confirm_no_stock'):
            if is_ajax:
                return jsonify({'ok': False, 'message': 'No hay stock de tienda cargado. Confirma que quieres continuar.', 'category': 'warning'}), 400
            flash('No hay stock de tienda cargado. Confirma que quieres continuar.', 'warning')
            return redirect(url_for('uploads.upload'))

        file = request.files.get('file')
        if not file:
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Sube un archivo CSV o Excel.', 'category': 'warning'}), 400
            flash('Sube un archivo CSV o Excel.', 'warning')
            return redirect(url_for('uploads.upload'))

        filename = file.filename.lower()
        if not (filename.endswith('.csv') or filename.endswith('.xlsx') or filename.endswith('.xls')):
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Formato no soportado. Usa .csv o .xlsx', 'category': 'danger'}), 400
            flash('Formato no soportado. Usa .csv o .xlsx', 'danger')
            return redirect(url_for('uploads.upload'))
        
        try:
            if filename.endswith('.csv'):
                df_preview = pd.read_csv(file, dtype=str, nrows=5)
                file.seek(0)
            else:
                df_preview = pd.read_excel(file, dtype=str, nrows=5)
                file.seek(0)
        except Exception as e:
            if is_ajax:
                return jsonify({'ok': False, 'message': f'Error leyendo archivo: {str(e)[:200]}', 'category': 'danger'}), 400
            flash(f'Error leyendo archivo: {str(e)[:200]}', 'danger')
            return redirect(url_for('uploads.upload'))
        
        df_preview.columns = [str(c).strip().lower() for c in df_preview.columns]
        cols = set(df_preview.columns)
        
        sales_columns = {'store', 'date', 'quantity'}
        has_sales_columns = sales_columns.issubset(cols)
        
        if has_sales_columns:
            if is_ajax:
                return jsonify({
                    'ok': False, 
                    'message': 'Este módulo no ingesta ventas. Para cargar historial de ventas, usa "Ventas macro" en el menú Carga de archivos.', 
                    'category': 'warning'
                }), 400
            flash('Este módulo no ingesta ventas. Para cargar historial de ventas, usa "Ventas macro" en el menú Carga de archivos.', 'warning')
            return redirect(url_for('uploads.upload'))
        
        if 'sku' not in cols:
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Archivo debe contener columna "sku".', 'category': 'danger'}), 400
            flash('Archivo debe contener columna "sku".', 'danger')
            return redirect(url_for('uploads.upload'))
        
        upload_dir = os.path.join(BASE_DIR, 'instance', 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        saved_filename = f"dist_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = os.path.join(upload_dir, saved_filename)
        file.save(filepath)
        
        analysis_mode = request.form.get('analysis_mode', 'sma3_min3')
        # Responsable: admins may override; others always get current_user's display name.
        responsable_form = request.form.get('responsable', '').strip()
        if responsable_form and current_user.role == 'Admin':
            responsable_value = responsable_form
        else:
            responsable_value = (current_user.username if current_user.is_authenticated else None)
        meta = {
            "folio": request.form.get('folio', '').strip() or None,
            "responsable": responsable_value,
            "categoria": request.form.get('categoria', '').strip() or None,
            "fecha_doc": request.form.get('fecha_doc', '').strip() or None,
        }
        user_id = current_user.id if current_user.is_authenticated else None
        include_held = request.form.get('include_held') == '1' and current_user.role == 'Admin'
        exhaust_cd_stock = request.form.get('exhaust_cd_stock') in ('1', 'true', 'True', 'on', 'yes')
        logger.debug(f'[PLAN] exhaust_cd_stock={exhaust_cd_stock}')

        # ── Included stores filter ──────────────────────────────────────────
        store_scope = request.form.get('store_scope', 'all')
        included_store_ids: set | None = None
        if store_scope == 'custom':
            raw_ids = request.form.getlist('included_stores')
            try:
                included_store_ids = {int(x) for x in raw_ids if str(x).strip().isdigit()}
            except Exception:
                included_store_ids = None
            if not included_store_ids:
                if is_ajax:
                    return jsonify({'ok': False, 'message': 'Selecciona al menos una tienda destino o cambia a "Todas".', 'category': 'warning'}), 400
                flash('Selecciona al menos una tienda destino o cambia a "Todas".', 'warning')
                return redirect(url_for('uploads.upload'))
        
        if include_held:
            log_audit(
                action='distribution.include_held_override',
                status='success',
                message=f'Admin {current_user.username} enabled include_held for distribution',
                metadata={'user': current_user.username, 'analysis_mode': analysis_mode}
            )
        
        # Request-file-only mode: always process as SKU list
        try:
            if filepath.endswith('.csv'):
                df_full = pd.read_csv(filepath, dtype=str)
            else:
                df_full = pd.read_excel(filepath, dtype=str)
            
            df_full.columns = [str(c).strip().lower() for c in df_full.columns]
            
            df_full['sku'] = df_full['sku'].astype(str).str.strip()
            df_full = df_full[df_full['sku'].notna() & (df_full['sku'] != '') & (df_full['sku'] != 'nan')]
            
            if len(df_full) == 0:
                if is_ajax:
                    return jsonify({'ok': False, 'message': 'Archivo no contiene SKUs válidos.', 'category': 'warning'}), 400
                flash('Archivo no contiene SKUs válidos.', 'warning')
                return redirect(url_for('uploads.upload'))
            
            has_name = 'product_name' in df_full.columns
            has_category = 'category' in df_full.columns
            
            upserted_count = 0
            for _, row in df_full.iterrows():
                sku_val = row['sku']
                product = Product.query.filter_by(sku=sku_val).first()
                
                if product:
                    if has_name and pd.notna(row.get('product_name')) and str(row['product_name']).strip():
                        if not product.name or product.name == sku_val:
                            product.name = str(row['product_name']).strip()
                    if has_category and pd.notna(row.get('category')) and str(row['category']).strip():
                        cat_val = ' '.join(str(row['category']).strip().split())
                        if cat_val not in ['', 'nan', 'None', 'NaN']:
                            product.category = cat_val
                else:
                    new_prod = Product(sku=sku_val)
                    if has_name and pd.notna(row.get('product_name')) and str(row['product_name']).strip():
                        new_prod.name = str(row['product_name']).strip()
                    else:
                        new_prod.name = sku_val
                    if has_category and pd.notna(row.get('category')) and str(row['category']).strip():
                        cat_val = ' '.join(str(row['category']).strip().split())
                        if cat_val not in ['', 'nan', 'None', 'NaN']:
                            new_prod.category = cat_val
                    db.session.add(new_prod)
                upserted_count += 1
            
            db.session.commit()
            
            sku_list = df_full['sku'].unique().tolist()
            
            if not sku_list:
                if is_ajax:
                    return jsonify({'ok': False, 'message': 'No se encontraron SKUs válidos en el archivo.', 'category': 'warning'}), 400
                flash('No se encontraron SKUs válidos en el archivo.', 'warning')
                return redirect(url_for('uploads.upload'))
            
            macro_count = db.session.query(func.count(SalesWeeklyAgg.id)).scalar() or 0
            if macro_count == 0:
                logger.warning("[DISTRIBUTION] No macro sales loaded. Cold start will not work without category sales data.")

            skus_with_macro = set()
            skus_cold_start = set()
            skus_no_category = set()
            for s in sku_list:
                prod = Product.query.filter_by(sku=s).first()
                if not prod:
                    continue
                has_macro = db.session.query(SalesWeeklyAgg.id).filter(SalesWeeklyAgg.product_id == prod.id).first() is not None
                if has_macro:
                    skus_with_macro.add(s)
                elif prod.category and prod.category.strip():
                    skus_cold_start.add(s)
                else:
                    skus_no_category.add(s)
            logger.debug(
                f"[DISTRIBUTION] upload summary: total={len(sku_list)} sales_based={len(skus_with_macro)} "
                f"cold_start={len(skus_cold_start)} skipped={len(skus_no_category)}"
            )
            if skus_no_category:
                logger.debug(f"[DISTRIBUTION] skipped SKUs (no category): {list(skus_no_category)[:10]}")
            
            run_id, n_preds, total_units = generate_predictions_from_macro(
                scope_skus=sku_list,
                mode=analysis_mode,
                meta=meta,
                user_id=user_id,
                include_held=include_held,
                included_store_ids=included_store_ids,
                exhaust_cd_stock=exhaust_cd_stock,
            )
            
            session.pop('distribution_request_skus', None)
            session.pop('distribution_request_mode', None)
            session.pop('distribution_request_meta', None)
            
            try:
                os.remove(filepath)
            except:
                pass
            
            scope_msg = ''
            if included_store_ids:
                scope_msg = f' (limitada a {len(included_store_ids)} tiendas seleccionadas)'
            if exhaust_cd_stock:
                scope_msg += ' · Modo: No dejar saldos en CD'
            msg = f'Distribución generada: {n_preds} predicciones para {len(sku_list)} SKUs ({total_units:,} unidades){scope_msg}'
            
            num_stores = db.session.query(func.count(func.distinct(Prediction.store_id))).filter(
                Prediction.run_id == run_id,
                Prediction.quantity > 0
            ).scalar() or 0
            num_skus = db.session.query(func.count(func.distinct(Prediction.product_id))).filter(
                Prediction.run_id == run_id,
                Prediction.quantity > 0
            ).scalar() or 0
            
            # Create a DRAFT plan immediately so the distributor can review
            # and edit quantities before sending to authorization.
            run_obj = Run.query.filter_by(run_id=run_id).first()
            plan_id_for_review = None
            if run_obj:
                try:
                    draft_plan = _create_plan_from_run_draft(run_obj, user_id=user_id, status='DRAFT')
                    plan_id_for_review = draft_plan.id
                    logger.info(f'[PLAN] redirecting to review plan_id={plan_id_for_review}')
                except Exception as e:
                    logger.error(f'[PLAN] ERROR creating draft plan: {e}')

            if plan_id_for_review:
                review_url = url_for('distribution.distribution_review', plan_id=plan_id_for_review)
                if is_ajax:
                    return jsonify({'ok': True, 'message': msg, 'category': 'success', 'redirect_url': review_url})
                flash(msg, 'success')
                return redirect(review_url)

            # Fallback if plan creation failed
            if is_ajax:
                return jsonify({
                    'ok': True,
                    'message': msg,
                    'category': 'success',
                    'redirect_url': url_for('distribution.runs')
                })
            flash(msg, 'success')
            return redirect(url_for('distribution.runs'))
            
        except Exception as e:
            db.session.rollback()
            try:
                os.remove(filepath)
            except:
                pass
            if is_ajax:
                return jsonify({'ok': False, 'message': f'Error procesando archivo: {str(e)[:200]}', 'category': 'danger'}), 400
            flash(f'Error procesando archivo: {str(e)[:200]}', 'danger')
            return redirect(url_for('uploads.upload'))

    pending_skus = session.get('distribution_request_skus', [])
    pending_mode = session.get('distribution_request_mode', 'sma3_min3')
    pending_meta = session.get('distribution_request_meta', {})
    all_stores = Store.query.order_by(Store.name).all()
    return render_template('upload.html', require_stock_confirm=require_stock_confirm,
                           pending_skus=pending_skus, pending_mode=pending_mode, pending_meta=pending_meta,
                           ai_enabled=AI_ENABLED, all_stores=all_stores)


@bp.route('/generate_from_pending', methods=['POST'])
@login_required
@require_permission('sales:upload')
def generate_from_pending():
    """Generate distribution from pending SKUs stored in session."""
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    
    sku_list = session.get('distribution_request_skus', [])
    analysis_mode = session.get('distribution_request_mode', 'sma3_min3')
    meta = session.get('distribution_request_meta', {})
    
    if not sku_list:
        if is_ajax:
            return jsonify({'ok': False, 'message': 'No hay SKUs pendientes para generar.', 'category': 'warning'}), 400
        flash('No hay SKUs pendientes para generar.', 'warning')
        return redirect(url_for('uploads.upload'))
    
    user_id = current_user.id if current_user.is_authenticated else None

    # Honor included store selection from the form (optional)
    store_scope = request.form.get('store_scope', 'all')
    included_store_ids: set | None = None
    if store_scope == 'custom':
        raw_ids = request.form.getlist('included_stores')
        try:
            included_store_ids = {int(x) for x in raw_ids if str(x).strip().isdigit()}
        except Exception:
            included_store_ids = set()
        # Custom scope requires at least one valid store; otherwise reject
        # (do NOT silently fall back to all stores).
        if not included_store_ids:
            msg = 'Selecciona al menos una tienda destino o usa "Todas las tiendas".'
            if is_ajax:
                return jsonify({'ok': False, 'message': msg, 'category': 'warning'}), 400
            flash(msg, 'warning')
            return redirect(url_for('uploads.upload'))

    # Ensure responsable defaults to the current user when missing
    if not (meta or {}).get('responsable'):
        meta = dict(meta or {})
        meta['responsable'] = current_user.username if current_user.is_authenticated else None

    logger.debug(
        f"[DISTRIBUTION] generate_from_pending: skus={len(sku_list)} mode={analysis_mode}"
        + (f" stores={len(included_store_ids)}" if included_store_ids else "")
    )

    exhaust_cd_stock = request.form.get('exhaust_cd_stock') == '1'

    try:
        run_id, n_preds, total_units = generate_predictions_from_macro(
            scope_skus=sku_list,
            mode=analysis_mode,
            meta=meta,
            user_id=user_id,
            include_held=False,
            included_store_ids=included_store_ids,
            exhaust_cd_stock=exhaust_cd_stock,
        )
        
        session.pop('distribution_request_skus', None)
        session.pop('distribution_request_mode', None)
        session.pop('distribution_request_meta', None)
        
        msg = f'Distribución generada: {n_preds} predicciones para {len(sku_list)} SKUs ({total_units:,} unidades)'
        
        num_stores = db.session.query(func.count(func.distinct(Prediction.store_id))).filter(
            Prediction.run_id == run_id,
            Prediction.quantity > 0
        ).scalar() or 0
        num_skus = db.session.query(func.count(func.distinct(Prediction.product_id))).filter(
            Prediction.run_id == run_id,
            Prediction.quantity > 0
        ).scalar() or 0
        
        # Create a DRAFT plan immediately so the distributor can review
        # and edit quantities before sending to authorization.
        run_obj_p = Run.query.filter_by(run_id=run_id).first()
        plan_id_for_review_p = None
        if run_obj_p:
            try:
                draft_plan_p = _create_plan_from_run_draft(run_obj_p, user_id=user_id, status='DRAFT')
                plan_id_for_review_p = draft_plan_p.id
                logger.info(f'[PLAN] redirecting to review plan_id={plan_id_for_review_p}')
            except Exception as e_p:
                logger.error(f'[PLAN] ERROR creating draft plan: {e_p}')

        if plan_id_for_review_p:
            review_url_p = url_for('distribution.distribution_review', plan_id=plan_id_for_review_p)
            if is_ajax:
                return jsonify({'ok': True, 'message': msg, 'category': 'success', 'redirect_url': review_url_p})
            flash(msg, 'success')
            return redirect(review_url_p)

        # Fallback if plan creation failed
        if is_ajax:
            return jsonify({'ok': True, 'message': msg, 'category': 'success', 'redirect_url': url_for('distribution.runs')})
        flash(msg, 'success')
        return redirect(url_for('distribution.runs'))

    except Exception as e:
        db.session.rollback()
        if is_ajax:
            return jsonify({'ok': False, 'message': f'Error generando distribución: {str(e)[:200]}', 'category': 'danger'}), 400
        flash(f'Error generando distribución: {str(e)[:200]}', 'danger')
        return redirect(url_for('uploads.upload'))


@bp.route('/sales_macro_upload', methods=['GET', 'POST'])
@login_required
@require_permission('sales_macro:upload')
def sales_macro_upload():
    """Upload full catalog sales data for macro layer visibility and cold-start."""
    import os
    
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    
    stats = {}
    agg_count = db.session.query(func.count(SalesWeeklyAgg.id)).scalar() or 0
    if agg_count > 0:
        stats['total_skus'] = db.session.query(func.count(func.distinct(SalesWeeklyAgg.product_id))).scalar() or 0
        stats['total_stores'] = db.session.query(func.count(func.distinct(SalesWeeklyAgg.store_id))).scalar() or 0
        stats['total_weeks'] = db.session.query(func.count(func.distinct(SalesWeeklyAgg.week_start))).scalar() or 0
        stats['total_units'] = db.session.query(func.sum(SalesWeeklyAgg.units)).scalar() or 0
        
        min_week = db.session.query(func.min(SalesWeeklyAgg.week_start)).scalar()
        max_week = db.session.query(func.max(SalesWeeklyAgg.week_start)).scalar()
        if min_week and max_week:
            stats['date_range'] = f"{min_week.strftime('%d/%m/%Y')} - {max_week.strftime('%d/%m/%Y')}"
    
    if request.method == 'POST':
        file = request.files.get('file')
        if not file:
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Sube un archivo CSV o Excel.', 'category': 'warning'}), 400
            flash('Sube un archivo CSV o Excel.', 'warning')
            return redirect(url_for('uploads.sales_macro_upload'))

        filename = file.filename.lower()
        if not (filename.endswith('.csv') or filename.endswith('.xlsx') or filename.endswith('.xls')):
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Formato no soportado. Usa .csv o .xlsx', 'category': 'danger'}), 400
            flash('Formato no soportado. Usa .csv o .xlsx', 'danger')
            return redirect(url_for('uploads.sales_macro_upload'))
        
        upload_dir = os.path.join(BASE_DIR, 'instance', 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        saved_filename = f"macro_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = os.path.join(upload_dir, saved_filename)
        file.save(filepath)
        
        load_mode = request.form.get('load_mode', 'replace_range')
        user_id = current_user.id if current_user.is_authenticated else None
        
        payload = {
            'filepath': filepath,
            'load_mode': load_mode,
            'user_id': user_id,
            'original_filename': file.filename
        }
        
        job_id = create_and_run_job(
            job_type='upload_macro_sales',
            task_func=process_macro_sales_upload,
            payload=payload,
            user_id=user_id
        )
        
        if is_ajax:
            return jsonify({
                'ok': True,
                'job_id': job_id,
                'redirect_url': url_for('uploads.sales_macro_upload'),
                'message': 'Archivo recibido. Procesando ventas macro...',
                'category': 'success'
            })
        
        return redirect(url_for('job_status_view', job_id=job_id))

    return render_template('upload_sales_macro.html', stats=stats if stats else None)


@bp.route('/stock', methods=['GET', 'POST'])
@login_required
@require_permission('stock_store:upload')
def upload_stock():
    if request.method == 'POST':
        f = request.files.get('file')
        if not f:
            flash('Sube un archivo CSV o Excel', 'warning')
            return redirect(url_for('uploads.upload_stock'))

        filename = f.filename.lower()
        try:
            if filename.endswith('.csv'):
                df = pd.read_csv(f, dtype=str)
            elif filename.endswith('.xlsx') or filename.endswith('.xls'):
                df = pd.read_excel(f, dtype=str)
            else:
                flash('Formato no soportado. Usa .csv o .xlsx', 'danger')
                return redirect(url_for('uploads.upload_stock'))
        except Exception as e:
            flash(f'Error leyendo archivo de stock: {e}', 'danger')
            return redirect(url_for('uploads.upload_stock'))

        # normalizar encabezados
        df.columns = [str(c).strip() for c in df.columns]
        cols_lower = {c.lower(): c for c in df.columns}

        sku_col = cols_lower.get('sku') or cols_lower.get('codigo')
        prod_col = cols_lower.get('producto') or cols_lower.get('product') or cols_lower.get('product_name') or cols_lower.get('nombre')
        cat_col = cols_lower.get('category') or cols_lower.get('categoria')

        if not sku_col:
            session['upload_error'] = {
                'title': 'Error en el archivo',
                'message': 'El archivo debe tener columna "SKU" o "Codigo".',
                'column': 'SKU'
            }
            return redirect(url_for('uploads.upload_stock'))

        # columnas de tiendas = todo lo que no es SKU, Producto, ni Category
        excluded_cols = [sku_col, prod_col, cat_col] if cat_col else [sku_col, prod_col]
        excluded_cols = [c for c in excluded_cols if c]  # filter None
        store_cols = [c for c in df.columns if c not in excluded_cols]
        if not store_cols:
            session['upload_error'] = {
                'title': 'Error en el archivo',
                'message': 'No se encontraron columnas de tiendas. Cada columna después de SKU/Producto debe ser una tienda.',
                'column': 'Columnas de tiendas'
            }
            return redirect(url_for('uploads.upload_stock'))

        # limpieza básica
        df[sku_col] = df[sku_col].apply(normalize_sku)
        if prod_col:
            df[prod_col] = df[prod_col].astype('string').str.strip()
        
        # Optional category column normalization
        if cat_col:
            df[cat_col] = df[cat_col].astype('string').str.strip()
            df[cat_col] = df[cat_col].replace(['', 'nan', 'None', 'NaN', '<NA>'], None)

        # pasar columnas de tiendas a int
        for sc in store_cols:
            df[sc] = pd.to_numeric(df[sc], errors='coerce').fillna(0).astype(int)

        fecha_doc_str = request.form.get('fecha_doc', '').strip()
        if fecha_doc_str:
            try:
                snapshot_date = date.fromisoformat(fecha_doc_str)
            except ValueError:
                snapshot_date = date.today()
        else:
            snapshot_date = date.today()

        try:
            # --- Replace-all: delete + insert en una sola transacción ---
            # Si cualquier paso falla, el rollback restaura el estado previo.
            db.session.query(StockSnapshot).delete(synchronize_session=False)
            db.session.query(InventoryBaseline).filter_by(scope='store').delete(synchronize_session=False)
            db.session.query(InventoryEvent).filter(
                InventoryEvent.store_id.isnot(None)
            ).delete(synchronize_session=False)
            db.session.flush()

            created = 0
            updated = 0

            # Cache productos y tiendas para no golpear la BD por cada celda
            existing_products = {}
            for p in Product.query.all():
                existing_products[p.sku] = p
                existing_products[normalize_sku(p.sku)] = p

            existing_stores = {s.name: s for s in Store.query.all()}
            existing_snapshots = {}

            for _, row in df.iterrows():
                sku = row[sku_col]
                if not sku:
                    continue

                pname = row[prod_col] if prod_col and pd.notna(row[prod_col]) else sku
                cat_val = None
                if cat_col:
                    raw_cat = row.get(cat_col)
                    if raw_cat and pd.notna(raw_cat) and str(raw_cat) not in ['', 'nan', 'None', 'NaN', '<NA>']:
                        cat_val = str(raw_cat).strip()

                prod = existing_products.get(sku)
                if not prod:
                    prod = Product(sku=sku, name=str(pname))
                    if cat_val:
                        prod.category = cat_val
                    db.session.add(prod)
                    db.session.flush()
                    existing_products[sku] = prod
                elif cat_val:
                    if not prod.category:
                        prod.category = cat_val
                    elif prod.category != cat_val:
                        logger.debug(f"[UPLOAD] category mismatch SKU={sku} existing={prod.category} incoming={cat_val}")

                for sc in store_cols:
                    store_name = sc
                    qty = int(row[sc])

                    store = existing_stores.get(store_name)
                    if not store:
                        store = Store(name=store_name)
                        db.session.add(store)
                        db.session.flush()
                        existing_stores[store_name] = store

                    key = (prod.id, store.id)
                    snapshot = existing_snapshots.get(key)
                    if snapshot:
                        snapshot.quantity = qty
                        updated += 1
                    else:
                        ss = StockSnapshot(
                            as_of_date=snapshot_date,
                            product_id=prod.id,
                            store_id=store.id,
                            quantity=qty
                        )
                        db.session.add(ss)
                        existing_snapshots[key] = ss
                        created += 1

            db.session.add(InventoryBaseline(scope='store', baseline_date=snapshot_date))
            db.session.commit()
            logger.info(f'[UPLOAD] store stock replace_all complete rows={created} date={snapshot_date}')

        except Exception as upload_err:
            db.session.rollback()
            logger.error(f'[UPLOAD] store stock replace_all FAILED — rolled back: {upload_err}')
            session['upload_error'] = {
                'title': 'Error al cargar stock de tiendas',
                'message': f'El archivo no pudo procesarse y el stock anterior fue restaurado: {str(upload_err)[:300]}'
            }
            return redirect(url_for('uploads.upload_stock'))

        upload_stats = {
            'created': created,
            'updated': updated,
            'total_rows': len(df),
            'store_count': len(store_cols),
            'as_of_date': str(snapshot_date)
        }

        log_audit(
            action="stock_store.upload",
            message=f"Stock tiendas cargado (replace-all): {created} nuevos, fecha={snapshot_date}",
            entity_type="StockSnapshot",
            metadata={"filename": filename, **upload_stats}
        )

        session['upload_success'] = {
            'type': 'stock_store',
            'title': 'Stock Tiendas Cargado',
            'message': f'{len(df):,} filas procesadas. {created:,} registros cargados al {snapshot_date}.',
            'stats': upload_stats
        }
        return redirect(url_for('uploads.upload_stock'))

    # GET - check for upload success/error
    upload_success = session.pop('upload_success', None)
    upload_error = session.pop('upload_error', None)
    return render_template('upload_stock.html',
                           upload_success=upload_success,
                           upload_error=upload_error)


@bp.route('/reset_sales', methods=['POST'])
@login_required
@require_permission('admin:reset')
def reset_sales():
    try:
        dr_count = db.session.query(DistributionRecord).count()
        agg_count = db.session.query(SalesWeeklyAgg).count()
        db.session.query(DistributionRecord).delete(synchronize_session=False)
        db.session.query(SalesWeeklyAgg).delete(synchronize_session=False)
        db.session.commit()
        logger.info(f'[RESET] sales reset complete dr={dr_count} agg={agg_count}')
        log_audit(
            action="reset.sales",
            message=f"Ventas reiniciadas: {dr_count} DistributionRecord, {agg_count} SalesWeeklyAgg eliminados",
            entity_type="DistributionRecord",
            metadata={"deleted_dr": dr_count, "deleted_agg": agg_count}
        )
        flash('Ventas reiniciadas correctamente', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al reiniciar ventas: {e}', 'danger')
    return redirect(url_for('uploads.upload'))


@bp.route('/reset_store_stock', methods=['POST'])
@login_required
@require_permission('admin:reset')
def reset_store_stock():
    try:
        ss_count = db.session.query(StockSnapshot).count()
        bl_count = db.session.query(InventoryBaseline).filter_by(scope='store').count()
        ev_count = db.session.query(InventoryEvent).filter(InventoryEvent.store_id.isnot(None)).count()
        db.session.query(StockSnapshot).delete(synchronize_session=False)
        db.session.query(InventoryBaseline).filter_by(scope='store').delete(synchronize_session=False)
        db.session.query(InventoryEvent).filter(
            InventoryEvent.store_id.isnot(None)
        ).delete(synchronize_session=False)
        db.session.commit()
        logger.info(f'[RESET] store stock reset complete snapshots={ss_count} baselines={bl_count} events={ev_count}')
        log_audit(
            action="reset.stock_store",
            message=f"Stock tiendas reiniciado: {ss_count} snapshots, {bl_count} baselines, {ev_count} eventos eliminados",
            entity_type="StockSnapshot",
            metadata={"deleted_snapshots": ss_count, "deleted_baselines": bl_count, "deleted_events": ev_count}
        )
        flash('Stock de tiendas reiniciado correctamente', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al reiniciar stock de tiendas: {e}', 'danger')
    return redirect(url_for('uploads.upload_stock'))


@bp.route('/reset_predictions', methods=['POST'])
@login_required
@require_permission('admin:reset')
def reset_predictions():
    count = db.session.query(Prediction).count()
    db.session.query(Prediction).delete()
    # Las predicciones se borran por completo (no quedan en un run rechazado
    # con historial) → la reserva de stock CD asociada también se elimina,
    # en vez de crear un evento de reversión, para no dejar rastro de una
    # reserva que ya no tiene ninguna predicción real detrás.
    ev_count = (
        db.session.query(InventoryEvent)
        .filter(InventoryEvent.event_type == 'DISTRIBUTION_RESERVED',
                InventoryEvent.ref_type == 'prediction_run')
        .delete(synchronize_session=False)
    )
    db.session.commit()
    log_audit(
        action="reset.predictions",
        message=f"Eliminadas {count} predicciones y {ev_count} reservas de stock CD asociadas",
        entity_type="Prediction",
        metadata={"deleted_count": count, "reservation_events_deleted": ev_count}
    )
    flash('✅ Se eliminaron todas las distribuciones sugeridas.', 'warning')
    return redirect(url_for('dashboard.dashboard'))


@bp.route('/reset_stock_cd', methods=['POST'])
@login_required
@require_permission('admin:reset')
def reset_stock_cd():
    try:
        cd_count = db.session.query(StockCD).count()
        bl_count = db.session.query(InventoryBaseline).filter_by(scope='cd').count()
        ev_count = db.session.query(InventoryEvent).filter(InventoryEvent.store_id.is_(None)).count()
        wms_inv_count = db.session.query(WmsInventory).count()
        wms_mov_count = db.session.query(WmsMovement).count()
        wms_line_count = db.session.query(WmsMoveLine).count()
        wms_run_count = db.session.query(WmsMoveRun).count()
        db.session.query(WmsMoveLine).delete(synchronize_session=False)
        db.session.query(WmsMoveRun).delete(synchronize_session=False)
        db.session.query(WmsMovement).delete(synchronize_session=False)
        db.session.query(WmsInventory).delete(synchronize_session=False)
        db.session.query(InventoryEvent).filter(
            InventoryEvent.store_id.is_(None)
        ).delete(synchronize_session=False)
        db.session.query(InventoryBaseline).filter_by(scope='cd').delete(synchronize_session=False)
        db.session.query(StockCD).delete(synchronize_session=False)
        db.session.commit()
        logger.info(f'[RESET] cd stock reset complete cd={cd_count} baselines={bl_count} events={ev_count} wms_inv={wms_inv_count} wms_mov={wms_mov_count} wms_lines={wms_line_count} wms_runs={wms_run_count}')
        log_audit(
            action="reset.stock_cd",
            message=f"Stock CD reiniciado: {cd_count} StockCD, {bl_count} baselines, {ev_count} eventos, {wms_inv_count} WmsInventory, {wms_mov_count} movimientos eliminados",
            entity_type="StockCD",
            metadata={"deleted_cd": cd_count, "deleted_baselines": bl_count, "deleted_events": ev_count,
                      "deleted_wms_inv": wms_inv_count, "deleted_wms_mov": wms_mov_count,
                      "deleted_wms_lines": wms_line_count, "deleted_wms_runs": wms_run_count}
        )
        flash('Stock CD reiniciado correctamente', 'success')
    except Exception as e:
        db.session.rollback()
        flash(f'Error al reiniciar stock CD: {e}', 'danger')
    return redirect(url_for('uploads.upload_stock_cd'))

def process_stock_cd_upload(job_id, payload):
    """
    Background task to process Stock CD upload with bulk operations. Uses isolated session.
    Also seeds/updates WMS inventory by location when WMS columns are present.

    Modes:
    - append: Add quantities to existing SKUs, create new ones. Does NOT touch SKUs not in file.
    - replace_today: Delete StockCD for snapshot_date, then insert. WMS stays additive.
    - replace_all: Clear all StockCD + WmsInventory + WmsMovement for warehouse, then load.
    """
    import math

    filepath = payload.get('filepath')
    modo = payload.get('modo', 'replace_today')
    fecha_doc_str = payload.get('fecha_doc')
    user_id = payload.get('user_id')
    original_filename = payload.get('original_filename', 'unknown')

    session = get_isolated_session()
    try:
        update_job_status(job_id, progress=5, message='Determinando fecha de snapshot...')

        if fecha_doc_str:
            snapshot_date = date.fromisoformat(fecha_doc_str)
        else:
            max_date_row = session.query(func.max(StockCD.as_of_date)).scalar()
            snapshot_date = max_date_row if max_date_row else date.today()

        update_job_status(job_id, progress=10, message='Leyendo archivo...')

        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath, dtype=str)
        else:
            df = pd.read_excel(filepath, dtype=str)

        total_rows = len(df)
        update_job_status(job_id, progress=15, message=f'Procesando {total_rows} filas...')

        df.columns = [str(c).strip().lower() for c in df.columns]

        if 'units' in df.columns and 'quantity' not in df.columns:
            df.rename(columns={'units': 'quantity'}, inplace=True)

        if 'sku' not in df.columns or 'quantity' not in df.columns:
            update_job_status(job_id, status='error', progress=100,
                              message='Archivo debe tener columnas sku y quantity (o units)')
            return

        df['sku'] = df['sku'].apply(normalize_sku)
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce').fillna(0).astype(int)

        neg_rows = (df['quantity'] < 0).sum()
        if neg_rows > 0:
            update_job_status(job_id, status='error', progress=100,
                              message=f'Se encontraron {neg_rows} filas con cantidad negativa. Corrige el archivo.')
            return

        has_pallets = 'pallets' in df.columns
        if has_pallets:
            df['pallets'] = pd.to_numeric(df['pallets'], errors='coerce')
            neg_pallets = (df['pallets'].dropna() < 0).sum()
            if neg_pallets > 0:
                update_job_status(job_id, status='error', progress=100,
                                  message=f'Se encontraron {neg_pallets} filas con pallets negativos.')
                return

        has_max_pallets = 'max_pallets' in df.columns
        if has_max_pallets:
            df['max_pallets'] = pd.to_numeric(df['max_pallets'], errors='coerce')

        has_location = 'location_code' in df.columns
        has_location_field = 'location' in df.columns
        has_box_number = 'box_number' in df.columns
        has_warehouse = 'warehouse' in df.columns
        has_location_type = 'location_type' in df.columns
        has_note = 'note' in df.columns
        has_rack = 'rack' in df.columns
        has_level = 'level' in df.columns
        has_pallet_position = 'pallet_position' in df.columns
        has_stock_bucket = 'stock_bucket' in df.columns
        if has_stock_bucket:
            df['stock_bucket'] = df['stock_bucket'].astype(str).str.strip().str.upper()
            df['stock_bucket'] = df['stock_bucket'].replace({'': 'MAIN', 'NAN': 'MAIN', 'NONE': 'MAIN'})
            invalid_buckets = df[~df['stock_bucket'].isin(('MAIN', 'WEB'))]['stock_bucket'].unique()
            if len(invalid_buckets):
                print(f"[WMS] WARNING: unknown stock_bucket values {invalid_buckets.tolist()} — defaulting to MAIN")
                df['stock_bucket'] = df['stock_bucket'].apply(lambda v: v if v in ('MAIN', 'WEB') else 'MAIN')
        else:
            print("[WMS] stock_bucket column not in file — defaulting all rows to MAIN")

        name_col = None
        for col in ['product_name', 'producto', 'name', 'nombre']:
            if col in df.columns:
                name_col = col
                break

        has_category = 'category' in df.columns
        if has_category:
            df['category'] = df['category'].astype(str).str.strip()
            df['category'] = df['category'].replace(['', 'nan', 'None', 'NaN'], None)

        update_job_status(job_id, progress=25, message='Verificando productos...')

        unique_skus = list(df['sku'].unique())
        sku_to_product_id = {}

        batch_size = 500
        for i in range(0, len(unique_skus), batch_size):
            sku_batch = unique_skus[i:i + batch_size]
            for p in session.query(Product).filter(Product.sku.in_(sku_batch)).all():
                sku_to_product_id[p.sku] = p.id
                sku_to_product_id[normalize_sku(p.sku)] = p.id

        update_job_status(job_id, progress=35, message='Procesando SKUs...')

        sku_category_map = {}
        if has_category:
            for sku in unique_skus:
                match = df[df['sku'] == sku]
                if not match.empty:
                    cat_val = match.iloc[0].get('category')
                    if cat_val and cat_val not in [None, 'None', 'nan', '']:
                        sku_category_map[sku] = cat_val

        new_products = []
        for sku in unique_skus:
            if sku not in sku_to_product_id:
                pname = None
                if name_col:
                    match = df[df['sku'] == sku]
                    if not match.empty and pd.notna(match.iloc[0].get(name_col)):
                        pname = str(match.iloc[0][name_col]).strip()
                prod_data = {'sku': sku, 'name': pname if pname else f"SKU {sku}"}
                if sku in sku_category_map:
                    prod_data['category'] = sku_category_map[sku]
                new_products.append(prod_data)

        if new_products:
            update_job_status(job_id, progress=45, message=f'Creando {len(new_products)} productos nuevos...')
            session.execute(Product.__table__.insert(), new_products)
            session.commit()
            new_skus = [np['sku'] for np in new_products]
            for i in range(0, len(new_skus), batch_size):
                sku_batch = new_skus[i:i + batch_size]
                for p in session.query(Product).filter(Product.sku.in_(sku_batch)).all():
                    sku_to_product_id[p.sku] = p.id

        if has_category and sku_category_map:
            category_updates = 0
            category_mismatches = 0
            existing_skus_to_check = [sku for sku in sku_category_map.keys() if sku in sku_to_product_id]
            for i in range(0, len(existing_skus_to_check), batch_size):
                sku_batch = existing_skus_to_check[i:i + batch_size]
                for prod in session.query(Product).filter(Product.sku.in_(sku_batch)).all():
                    incoming_cat = sku_category_map.get(prod.sku)
                    if incoming_cat:
                        if not prod.category:
                            prod.category = incoming_cat
                            category_updates += 1
                        elif prod.category != incoming_cat:
                            logger.debug(f"Category mismatch for SKU {prod.sku}: existing={prod.category}, incoming={incoming_cat}")
                            category_mismatches += 1
            if category_updates > 0:
                session.commit()
                print(f"Stock CD: Updated category for {category_updates} products, {category_mismatches} mismatches logged")

        update_job_status(job_id, progress=55, message='Preparando WMS y stock...')

        wh_default, loc_default = _ensure_wms_defaults(session=session)
        session.commit()

        wh_cache = {'MAIN': wh_default}
        loc_cache = {(wh_default.id, 'BULK-DEFAULT'): loc_default}

        def _safe_str(val):
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return ''
            return str(val).strip()

        def _resolve_warehouse(code_str):
            code = _safe_str(code_str).upper() or 'MAIN'
            if code in wh_cache:
                return wh_cache[code]
            wh = session.query(WmsWarehouse).filter_by(code=code).first()
            if not wh:
                wh = WmsWarehouse(code=code, name=code)
                session.add(wh)
                session.flush()
            wh_cache[code] = wh
            return wh

        def _resolve_location(wh, loc_code_str, loc_type_str=None, rack_str=None, level_str=None,
                             pallet_pos_str=None, location_str=None, box_number_str=None):
            loc_field = _safe_str(location_str).upper()
            box_field = _safe_str(box_number_str)
            r = _safe_str(rack_str)
            lv = _safe_str(level_str)
            pp = _safe_str(pallet_pos_str)

            if loc_field and box_field:
                derived = build_location_code(loc_field, box_field)
            elif r and lv and pp:
                derived = f"{r}-{lv}-{pp}".upper()
                loc_field = f"{r}-{lv}"
                box_field = pp
            else:
                derived = None

            if derived:
                lc = derived
            else:
                lc = _safe_str(loc_code_str).upper() or 'BULK-DEFAULT'
                if lc and lc != 'BULK-DEFAULT':
                    loc_field_parsed, box_field_parsed = parse_location_code(lc)
                    loc_field = loc_field_parsed or loc_field
                    box_field = box_field_parsed or box_field

            incoming_code_str = _safe_str(loc_code_str).upper()
            if loc_field and box_field and incoming_code_str and incoming_code_str != 'BULK-DEFAULT':
                expected = build_location_code(loc_field, box_field)
                if expected and expected != incoming_code_str:
                    wms_warnings.append(f"Inconsistencia LOCATION_CODE: file={incoming_code_str}, derived={expected}. Usando {expected}.")
                    lc = expected

            key = (wh.id, lc)
            if key in loc_cache:
                return loc_cache[key]
            loc = session.query(WmsLocation).filter_by(warehouse_id=wh.id, location_code=lc).first()
            if not loc:
                lt = _safe_str(loc_type_str).upper() or ('BULK' if lc == 'BULK-DEFAULT' else None)
                loc = WmsLocation(
                    warehouse_id=wh.id, location_code=lc, location_type=lt, is_active=True,
                    location=loc_field or None, box_number=box_field or None,
                    rack=r or None, level=lv or None, pallet_position=pp or None
                )
                session.add(loc)
                session.flush()
            else:
                if loc_field and not loc.location:
                    loc.location = loc_field
                    loc.box_number = box_field or loc.box_number
                if r and not loc.rack:
                    loc.rack = r
                    loc.level = lv or loc.level
                    loc.pallet_position = pp or loc.pallet_position
            loc_cache[key] = loc
            return loc

        created = 0
        updated = 0
        events_created = 0
        wms_created = 0
        wms_updated = 0
        wms_warnings = []
        batch_id = str(uuid.uuid4())
        observation = payload.get('observation', '')

        active_wh = wh_default

        if modo == 'replace_all':
            wh_codes_in_file = set()
            if has_warehouse:
                for v in df['warehouse'].dropna().unique():
                    c = str(v).strip().upper()
                    if c and c not in ('NAN', 'NONE', ''):
                        wh_codes_in_file.add(c)
            if not wh_codes_in_file:
                wh_codes_in_file.add('MAIN')

            wms_reset = payload.get('wms_reset', False) and modo == 'replace_all'
            if wms_reset:
                for wh_code in wh_codes_in_file:
                    wh_obj = _resolve_warehouse(wh_code)
                    session.query(WmsInventory).filter_by(warehouse_id=wh_obj.id).delete()
                print(f"[WMS] replace_all: cleared WmsInventory for warehouse(s) {wh_codes_in_file} (movement history preserved)")

            if len(wh_codes_in_file) == 1:
                active_wh = _resolve_warehouse(list(wh_codes_in_file)[0])

            session.query(StockCD).delete()
            session.commit()
            if not wms_reset:
                print(f"[WMS] replace_all: StockCD cleared, WmsInventory upserted (movement history preserved)")

        elif modo == 'replace_today':
            session.query(StockCD).filter_by(as_of_date=snapshot_date).delete()
            session.commit()

        update_job_status(job_id, progress=65, message='Procesando inventario...')

        if modo == 'append':
            update_job_status(job_id, progress=70, message='Creando eventos y actualizando WMS...')

            event_inserts = []
            for idx, row in df.iterrows():
                sku = row['sku']
                qty = int(row['quantity'])
                pid = sku_to_product_id.get(sku)
                if not pid or qty == 0:
                    continue

                event_inserts.append({
                    'event_type': 'CD_RECEIPT',
                    'event_date': snapshot_date,
                    'product_id': pid,
                    'store_id': None,
                    'qty_delta': qty,
                    'ref_type': 'stock_cd_upload',
                    'ref_id': batch_id,
                    'note': observation if observation else f'Append upload {original_filename}',
                    'created_by_user_id': user_id,
                    'created_at': datetime.utcnow(),
                })
                events_created += 1

                wh = _resolve_warehouse(row.get('warehouse') if has_warehouse else None)
                loc_code = row.get('location_code') if has_location else None
                loc_type = row.get('location_type') if has_location_type else None
                rack_val = row.get('rack') if has_rack else None
                level_val = row.get('level') if has_level else None
                pp_val = row.get('pallet_position') if has_pallet_position else None
                loc_field_val = row.get('location') if has_location_field else None
                box_num_val = row.get('box_number') if has_box_number else None
                loc = _resolve_location(wh, loc_code, loc_type, rack_val, level_val, pp_val,
                                        location_str=loc_field_val, box_number_str=box_num_val)

                if has_max_pallets and pd.notna(row.get('max_pallets')):
                    mp = int(float(row['max_pallets']))
                    if mp > 0:
                        loc.max_pallets = mp

                pallets_val = float(row['pallets']) if has_pallets and pd.notna(row.get('pallets')) else None

                if pallets_val is not None and loc.max_pallets and pallets_val > loc.max_pallets:
                    wms_warnings.append(f"SKU {sku} loc {loc.location_code}: pallets ({pallets_val}) > max_pallets ({loc.max_pallets})")

                bucket = _safe_str(row.get('stock_bucket')).upper() if has_stock_bucket else 'MAIN'
                bucket = bucket if bucket in ('MAIN', 'WEB') else 'MAIN'
                inv = session.query(WmsInventory).filter_by(
                    location_id=loc.id, product_id=pid, stock_bucket=bucket
                ).first()
                if inv:
                    inv.on_hand_units += qty
                    if pallets_val is not None:
                        inv.on_hand_pallets = (inv.on_hand_pallets or 0) + pallets_val
                    wms_updated += 1
                else:
                    inv = WmsInventory(
                        warehouse_id=wh.id, location_id=loc.id, product_id=pid,
                        stock_bucket=bucket, on_hand_units=qty, on_hand_pallets=pallets_val
                    )
                    session.add(inv)
                    wms_created += 1
                print(f"[WMS] stock load sku={sku} location={loc.location_code} "
                      f"box={loc.box_number} bucket={bucket} qty={qty}")

                note_val = _safe_str(row.get('note')) if has_note else ''
                session.add(WmsMovement(
                    movement_type='CD_RECEIPT',
                    product_id=pid,
                    to_location_id=loc.id,
                    units=qty,
                    pallets=pallets_val,
                    note=note_val or f'Upload {original_filename}',
                    created_at=datetime.utcnow(),
                    created_by_user_id=user_id
                ))

            if event_inserts:
                insert_batch = 1000
                for i in range(0, len(event_inserts), insert_batch):
                    chunk = event_inserts[i:i + insert_batch]
                    session.execute(InventoryEvent.__table__.insert(), chunk)
                    progress = 70 + int(15 * (i + len(chunk)) / len(event_inserts))
                    update_job_status(job_id, progress=progress, message=f'Eventos: {i + len(chunk)}/{len(event_inserts)}...')

            session.commit()

            if wms_created or wms_updated:
                _sync_wms_to_stockcd(wh_default.id, snapshot_date, session=session)
                session.commit()

            print(f"[INVENTORY] CD append: {events_created} events, WMS +{wms_created} new, +{wms_updated} updated")

        else:
            update_job_status(job_id, progress=70, message='Insertando stock y WMS...')

            stock_inserts = []
            for idx, row in df.iterrows():
                sku = row['sku']
                qty = int(row['quantity'])
                pid = sku_to_product_id.get(sku)
                if not pid:
                    continue

                stock_inserts.append({
                    'as_of_date': snapshot_date,
                    'product_id': pid,
                    'quantity': qty
                })
                created += 1

                wh = _resolve_warehouse(row.get('warehouse') if has_warehouse else None)
                loc_code = row.get('location_code') if has_location else None
                loc_type = row.get('location_type') if has_location_type else None
                rack_val = row.get('rack') if has_rack else None
                level_val = row.get('level') if has_level else None
                pp_val = row.get('pallet_position') if has_pallet_position else None
                loc_field_val = row.get('location') if has_location_field else None
                box_num_val = row.get('box_number') if has_box_number else None
                loc = _resolve_location(wh, loc_code, loc_type, rack_val, level_val, pp_val,
                                        location_str=loc_field_val, box_number_str=box_num_val)

                if has_max_pallets and pd.notna(row.get('max_pallets')):
                    mp = int(float(row['max_pallets']))
                    if mp > 0:
                        loc.max_pallets = mp

                pallets_val = float(row['pallets']) if has_pallets and pd.notna(row.get('pallets')) else None

                if pallets_val is not None and loc.max_pallets and pallets_val > loc.max_pallets:
                    wms_warnings.append(f"SKU {sku} loc {loc.location_code}: pallets ({pallets_val}) > max_pallets ({loc.max_pallets})")

                bucket = _safe_str(row.get('stock_bucket')).upper() if has_stock_bucket else 'MAIN'
                bucket = bucket if bucket in ('MAIN', 'WEB') else 'MAIN'
                inv = session.query(WmsInventory).filter_by(
                    location_id=loc.id, product_id=pid, stock_bucket=bucket
                ).first()
                if inv:
                    if modo == 'replace_all':
                        inv.on_hand_units = qty
                        inv.on_hand_pallets = pallets_val
                    else:
                        inv.on_hand_units += qty
                        if pallets_val is not None:
                            inv.on_hand_pallets = (inv.on_hand_pallets or 0) + pallets_val
                    wms_updated += 1
                else:
                    inv = WmsInventory(
                        warehouse_id=wh.id, location_id=loc.id, product_id=pid,
                        stock_bucket=bucket, on_hand_units=qty, on_hand_pallets=pallets_val
                    )
                    session.add(inv)
                    wms_created += 1
                print(f"[WMS] stock load sku={sku} location={loc.location_code} "
                      f"box={loc.box_number} bucket={bucket} qty={qty}")

                note_val = _safe_str(row.get('note')) if has_note else ''
                session.add(WmsMovement(
                    movement_type='INITIAL_LOAD',
                    product_id=pid,
                    to_location_id=loc.id,
                    units=qty,
                    pallets=pallets_val,
                    note=note_val or f'Upload {original_filename}',
                    created_at=datetime.utcnow(),
                    created_by_user_id=user_id
                ))

            session.commit()

            if wms_created or wms_updated:
                update_job_status(job_id, progress=88, message='Sincronizando WMS a StockCD...')
                _sync_wms_to_stockcd(active_wh.id, snapshot_date, session=session)
            else:
                if stock_inserts:
                    insert_batch = 1000
                    for i in range(0, len(stock_inserts), insert_batch):
                        batch = stock_inserts[i:i + insert_batch]
                        session.execute(StockCD.__table__.insert(), batch)
                        progress = 70 + int(15 * (i + len(batch)) / len(stock_inserts))
                        update_job_status(job_id, progress=progress, message=f'Insertando {i + len(batch)}/{len(stock_inserts)}...')
                bl = session.query(InventoryBaseline).filter_by(scope='cd').first()
                if bl:
                    bl.baseline_date = snapshot_date
                    bl.created_at = datetime.utcnow()
                else:
                    session.add(InventoryBaseline(scope='cd', baseline_date=snapshot_date))

            session.commit()
            print(f"[INVENTORY] CD {modo}: baseline updated to {snapshot_date}, WMS +{wms_created} new, +{wms_updated} updated")

        if wms_warnings:
            for w in wms_warnings[:10]:
                print(f"[WMS WARNING] {w}")

        update_job_status(job_id, progress=95, message='Finalizando...')

        try:
            os.remove(filepath)
        except:
            pass

        mode_label = {'append': 'sumado (eventos)', 'replace_today': 'reemplazado hoy', 'replace_all': 'reemplazado todo'}.get(modo, modo)
        msg_parts = [f'Stock CD {mode_label} ({snapshot_date})']
        if modo == 'append':
            msg_parts.append(f'Eventos: {events_created}')
        else:
            msg_parts.append(f'Nuevos: {created}')
        if wms_created or wms_updated:
            msg_parts.append(f'WMS: {wms_created} creados, {wms_updated} actualizados')
        if wms_warnings:
            msg_parts.append(f'{len(wms_warnings)} advertencia(s) de pallets')
        update_job_status(
            job_id,
            status='done',
            progress=100,
            message='. '.join(msg_parts),
            result={
                'created': created, 'updated': updated, 'events_created': events_created,
                'total_rows': total_rows, 'snapshot_date': str(snapshot_date), 'batch_id': batch_id,
                'wms_created': wms_created, 'wms_updated': wms_updated, 'wms_warnings': len(wms_warnings)
            }
        )

    except Exception as e:
        session.rollback()
        update_job_status(job_id, status='error', progress=100, message=f'Error: {str(e)[:400]}')
        raise
    finally:
        session.close()



@bp.route('/stock_cd', methods=['GET', 'POST'])
@login_required
@require_permission('stock_cd:upload')
def upload_stock_cd():
    from datetime import date
    import os
    
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'

    if request.method == 'POST':
        file = request.files.get('file')
        if not file:
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Sube un archivo CSV o Excel.', 'category': 'warning'}), 400
            flash('Sube un archivo CSV o Excel.', 'warning')
            return redirect(url_for('uploads.upload_stock_cd'))

        filename = file.filename.lower()
        if not (filename.endswith('.csv') or filename.endswith('.xlsx') or filename.endswith('.xls')):
            if is_ajax:
                return jsonify({'ok': False, 'message': 'Formato no soportado. Usa .csv o .xlsx', 'category': 'danger'}), 400
            flash('Formato no soportado. Usa .csv o .xlsx', 'danger')
            return redirect(url_for('uploads.upload_stock_cd'))
        
        upload_dir = os.path.join(BASE_DIR, 'instance', 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        saved_filename = f"stockcd_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
        filepath = os.path.join(upload_dir, saved_filename)
        file.save(filepath)
        
        modo = request.form.get('mode', 'replace_today')
        fecha_doc_str = request.form.get('fecha_doc', '').strip()
        wms_reset = request.form.get('wms_reset') == '1'
        user_id = current_user.id if current_user.is_authenticated else None
        
        payload = {
            'filepath': filepath,
            'modo': modo,
            'fecha_doc': fecha_doc_str if fecha_doc_str else None,
            'user_id': user_id,
            'original_filename': file.filename,
            'wms_reset': wms_reset,
        }
        
        job_id = create_and_run_job(
            job_type='upload_stock_cd',
            task_func=process_stock_cd_upload,
            payload=payload,
            user_id=user_id
        )
        
        if is_ajax:
            flash('Stock CD cargado exitosamente.', 'success')
            return jsonify({
                'ok': True,
                'job_id': job_id,
                'redirect_url': url_for('dashboard.dashboard'),
                'message': 'Archivo recibido. Procesando...',
                'category': 'success'
            })
        
        return redirect(url_for('job_status_view', job_id=job_id))

    return render_template('upload_stock_cd.html')

def _stock_query_build_filtered_data(search, category_filter, show_with_stock,
                                      show_broken, show_blocked, show_no_movement,
                                      show_overstock, force_load_all=False):
    NO_MOVEMENT_DAYS = 60
    OVERSTOCK_WOC = 12
    BATCH_SIZE = 500

    q = Product.query
    if search:
        norm_search = normalize_sku(search)
        like_pat = f"%{search}%"
        q = q.filter(
            db.or_(
                Product.sku.ilike(like_pat),
                Product.sku == norm_search,
                Product.name.ilike(like_pat),
                Product.category.ilike(like_pat),
            )
        )
    if category_filter:
        q = q.filter(Product.category == category_filter)

    has_status_filter = show_broken or show_blocked or show_no_movement or show_overstock
    needs_stock_data = force_load_all or show_with_stock or show_broken or show_overstock or has_status_filter

    all_pids = [r[0] for r in q.with_entities(Product.id).order_by(Product.id).all()]

    cd_stock_map = {}
    store_total_map = defaultdict(int)
    store_count_map = defaultdict(int)
    lifecycle_map = {}
    weekly_demand_map = {}
    blocked_set = set()

    if all_pids and (needs_stock_data or show_no_movement or force_load_all):
        cd_stock_map = get_cd_stock_map()

        for i in range(0, len(all_pids), BATCH_SIZE):
            batch = all_pids[i:i + BATCH_SIZE]
            store_op = get_store_operational_stock_bulk(product_ids=batch)
            for (sid, pid), qty_val in store_op.items():
                if qty_val > 0:
                    store_total_map[pid] += qty_val
                    store_count_map[pid] += 1

        for i in range(0, len(all_pids), BATCH_SIZE):
            batch = all_pids[i:i + BATCH_SIZE]
            lc_rows = db.session.query(
                SkuLifecycle.product_id,
                SkuLifecycle.days_since_last_sale_global,
                SkuLifecycle.days_since_last_purchase_global
            ).filter(SkuLifecycle.product_id.in_(batch)).all()
            for row in lc_rows:
                lifecycle_map[row.product_id] = {
                    'duv': row.days_since_last_sale_global,
                    'duc': row.days_since_last_purchase_global,
                }

        if show_broken or show_overstock or force_load_all:
            analysis_end = get_analysis_end_date()
            demand_cutoff = analysis_end - timedelta(weeks=12)
            for i in range(0, len(all_pids), BATCH_SIZE):
                batch = all_pids[i:i + BATCH_SIZE]
                demand_rows = db.session.query(
                    SalesWeeklyAgg.product_id,
                    db.func.sum(SalesWeeklyAgg.units)
                ).filter(
                    SalesWeeklyAgg.product_id.in_(batch),
                    SalesWeeklyAgg.week_start >= demand_cutoff
                ).group_by(SalesWeeklyAgg.product_id).all()
                for pid, total_units in demand_rows:
                    weekly_demand_map[pid] = (total_units or 0) / 12.0

        if show_blocked:
            for i in range(0, len(all_pids), BATCH_SIZE):
                batch = all_pids[i:i + BATCH_SIZE]
                bl_rows = Product.query.filter(
                    Product.id.in_(batch), Product.is_on_hold == True
                ).with_entities(Product.id).all()
                for r in bl_rows:
                    blocked_set.add(r[0])

    if show_with_stock:
        all_pids = [pid for pid in all_pids if cd_stock_map.get(pid, 0) + store_total_map.get(pid, 0) > 0]

    if has_status_filter:
        status_matched = set()
        for pid in all_pids:
            if show_blocked and pid in blocked_set:
                status_matched.add(pid)
            if show_broken:
                if store_total_map.get(pid, 0) == 0 and weekly_demand_map.get(pid, 0) > 0:
                    status_matched.add(pid)
            if show_no_movement:
                lc = lifecycle_map.get(pid, {})
                if lc.get('duv') is not None and lc['duv'] >= NO_MOVEMENT_DAYS:
                    status_matched.add(pid)
            if show_overstock:
                wd = weekly_demand_map.get(pid, 0)
                if wd > 0:
                    total = cd_stock_map.get(pid, 0) + store_total_map.get(pid, 0)
                    if (total / wd) >= OVERSTOCK_WOC:
                        status_matched.add(pid)
        all_pids = [pid for pid in all_pids if pid in status_matched]

    return (all_pids, cd_stock_map, store_total_map, store_count_map,
            lifecycle_map, weekly_demand_map, NO_MOVEMENT_DAYS, OVERSTOCK_WOC)


def _stock_query_compute_row(p, cd_stock_map, store_total_map, store_count_map,
                              lifecycle_map, weekly_demand_map,
                              no_movement_days, overstock_woc):
    cd = cd_stock_map.get(p.id, 0)
    st = store_total_map.get(p.id, 0)
    lc = lifecycle_map.get(p.id, {})
    wd = weekly_demand_map.get(p.id, 0)
    total = cd + st
    woc = round(total / wd, 1) if wd > 0 else None

    if p.is_on_hold:
        status = 'blocked'
    elif lc.get('duv') is not None and lc['duv'] >= no_movement_days:
        status = 'risk'
    elif total == 0:
        status = 'risk'
    elif woc is not None and woc >= overstock_woc:
        status = 'risk'
    else:
        status = 'ok'

    return {
        'id': p.id,
        'sku': p.sku,
        'name': p.name or '',
        'category': p.category or '',
        'cd_stock': cd,
        'store_stock': st,
        'total_stock': total,
        'stores_with_stock': store_count_map.get(p.id, 0),
        'duv': lc.get('duv'),
        'duc': lc.get('duc'),
        'woc': woc,
        'status': status,
        'is_on_hold': p.is_on_hold,
    }


@bp.route('/stock_query', methods=['GET'])
@login_required
@require_permission('stock:query')
def stock_query():
    detail_sku = (request.args.get("detail_sku") or "").strip()
    if detail_sku:
        detail_sku = normalize_sku(detail_sku)
        return _stock_query_detail_json(detail_sku, 60)

    search = (request.args.get("search") or "").strip()
    category_filter = (request.args.get("category") or "").strip()
    show_with_stock = request.args.get("with_stock") == "1"
    show_broken = request.args.get("broken") == "1"
    show_blocked = request.args.get("blocked") == "1"
    show_no_movement = request.args.get("no_movement") == "1"
    show_overstock = request.args.get("overstock") == "1"
    page = max(1, request.args.get("page", 1, type=int))
    per_page = request.args.get("per_page", 10, type=int)
    if per_page not in (10, 25, 50):
        per_page = 10

    has_any_filter = show_with_stock or show_broken or show_blocked or show_no_movement or show_overstock

    if has_any_filter:
        (filtered_pids, cd_stock_map, store_total_map, store_count_map,
         lifecycle_map, weekly_demand_map, NO_MOVEMENT_DAYS,
         OVERSTOCK_WOC) = _stock_query_build_filtered_data(
            search, category_filter, show_with_stock,
            show_broken, show_blocked, show_no_movement, show_overstock)

        total_count = len(filtered_pids)
        pagination = Pagination(page, per_page, total_count, [])
        start_idx = (page - 1) * per_page
        page_pids = filtered_pids[start_idx:start_idx + per_page]
    else:
        NO_MOVEMENT_DAYS = 60
        OVERSTOCK_WOC = 12
        q = Product.query
        if search:
            norm_search = normalize_sku(search)
            like_pat = f"%{search}%"
            q = q.filter(
                db.or_(
                    Product.sku.ilike(like_pat),
                    Product.sku == norm_search,
                    Product.name.ilike(like_pat),
                    Product.category.ilike(like_pat),
                )
            )
        if category_filter:
            q = q.filter(Product.category == category_filter)

        total_count = q.count()
        pagination = Pagination(page, per_page, total_count, [])
        page_pids = [r[0] for r in q.with_entities(Product.id).order_by(Product.id).offset((page - 1) * per_page).limit(per_page).all()]

        cd_stock_map = get_cd_stock_map() if page_pids else {}
        store_total_map = defaultdict(int)
        store_count_map = defaultdict(int)
        lifecycle_map = {}
        weekly_demand_map = {}

        BATCH_SIZE = 500
        if page_pids:
            for i in range(0, len(page_pids), BATCH_SIZE):
                batch = page_pids[i:i + BATCH_SIZE]
                store_op = get_store_operational_stock_bulk(product_ids=batch)
                for (sid, pid), qty_val in store_op.items():
                    if qty_val > 0:
                        store_total_map[pid] += qty_val
                        store_count_map[pid] += 1

            for i in range(0, len(page_pids), BATCH_SIZE):
                batch = page_pids[i:i + BATCH_SIZE]
                lc_rows = db.session.query(
                    SkuLifecycle.product_id,
                    SkuLifecycle.days_since_last_sale_global,
                    SkuLifecycle.days_since_last_purchase_global
                ).filter(SkuLifecycle.product_id.in_(batch)).all()
                for row in lc_rows:
                    lifecycle_map[row.product_id] = {
                        'duv': row.days_since_last_sale_global,
                        'duc': row.days_since_last_purchase_global,
                    }

            analysis_end = get_analysis_end_date()
            demand_cutoff = analysis_end - timedelta(weeks=12)
            for i in range(0, len(page_pids), BATCH_SIZE):
                batch = page_pids[i:i + BATCH_SIZE]
                demand_rows = db.session.query(
                    SalesWeeklyAgg.product_id,
                    db.func.sum(SalesWeeklyAgg.units)
                ).filter(
                    SalesWeeklyAgg.product_id.in_(batch),
                    SalesWeeklyAgg.week_start >= demand_cutoff
                ).group_by(SalesWeeklyAgg.product_id).all()
                for pid, total_units in demand_rows:
                    weekly_demand_map[pid] = (total_units or 0) / 12.0

    page_products = Product.query.filter(Product.id.in_(page_pids)).all() if page_pids else []
    pid_order = {pid: i for i, pid in enumerate(page_pids)}
    page_products.sort(key=lambda p: pid_order.get(p.id, 0))

    rows = [_stock_query_compute_row(p, cd_stock_map, store_total_map, store_count_map,
                                      lifecycle_map, weekly_demand_map,
                                      NO_MOVEMENT_DAYS, OVERSTOCK_WOC)
            for p in page_products]

    categories = [r[0] for r in db.session.query(Product.category).filter(Product.category.isnot(None), Product.category != '').distinct().order_by(Product.category).all()]

    kpi_total_products = Product.query.count()
    kpi_blocked = Product.query.filter(Product.is_on_hold == True).count()

    return render_template(
        "stock_query.html",
        rows=rows,
        pagination=pagination,
        page=page,
        per_page=per_page,
        search=search,
        category_filter=category_filter,
        show_with_stock=show_with_stock,
        show_broken=show_broken,
        show_blocked=show_blocked,
        show_no_movement=show_no_movement,
        show_overstock=show_overstock,
        categories=categories,
        kpi_total_products=kpi_total_products,
        kpi_blocked=kpi_blocked,
    )


@bp.route('/stock_query/export', methods=['GET'])
@login_required
@require_permission('stock:query')
def stock_query_export():
    MAX_EXPORT_ROWS = 200000

    search = (request.args.get("search") or "").strip()
    category_filter = (request.args.get("category") or "").strip()
    show_with_stock = request.args.get("with_stock") == "1"
    show_broken = request.args.get("broken") == "1"
    show_blocked = request.args.get("blocked") == "1"
    show_no_movement = request.args.get("no_movement") == "1"
    show_overstock = request.args.get("overstock") == "1"

    (filtered_pids, cd_stock_map, store_total_map, store_count_map,
     lifecycle_map, weekly_demand_map, NO_MOVEMENT_DAYS,
     OVERSTOCK_WOC) = _stock_query_build_filtered_data(
        search, category_filter, show_with_stock,
        show_broken, show_blocked, show_no_movement, show_overstock,
        force_load_all=True)

    if len(filtered_pids) > MAX_EXPORT_ROWS:
        flash(f'El resultado tiene {len(filtered_pids):,} filas, lo que excede el máximo de {MAX_EXPORT_ROWS:,}. Refine los filtros.', 'warning')
        return redirect(url_for('uploads.stock_query', **request.args))

    BATCH_SIZE = 500
    products_by_id = {}
    for i in range(0, len(filtered_pids), BATCH_SIZE):
        batch = filtered_pids[i:i + BATCH_SIZE]
        for p in Product.query.filter(Product.id.in_(batch)).all():
            products_by_id[p.id] = p

    export_rows = []
    for pid in filtered_pids:
        p = products_by_id.get(pid)
        if not p:
            continue
        r = _stock_query_compute_row(p, cd_stock_map, store_total_map, store_count_map,
                                      lifecycle_map, weekly_demand_map,
                                      NO_MOVEMENT_DAYS, OVERSTOCK_WOC)
        status_label = {'blocked': 'Bloqueado', 'risk': 'Riesgo', 'ok': 'OK'}.get(r['status'], r['status'])
        export_rows.append({
            'SKU': r['sku'],
            'Producto': r['name'],
            'Categoría': r['category'],
            'Stock CD': r['cd_stock'],
            'Stock Tiendas': r['store_stock'],
            'Stock Total': r['total_stock'],
            'Tiendas c/Stock': r['stores_with_stock'],
            'WOC': r['woc'],
            'DUV (días)': r['duv'],
            'DUC (días)': r['duc'],
            'Estado': status_label,
        })

    df = pd.DataFrame(export_rows)
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Stock Query')
    output.seek(0)

    today_str = date.today().strftime('%Y%m%d')
    filename = f'FastDSO_StockQuery_{today_str}.xlsx'
    return send_file(output, as_attachment=True, download_name=filename,
                     mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')


def _stock_query_detail_json(sku, no_movement_days):
    product = Product.query.filter_by(sku=sku).first()
    if not product:
        return jsonify({'error': f'No existe producto con SKU: {sku}'}), 404

    cd_stock_all = get_cd_stock_map()
    cd_stock = cd_stock_all.get(product.id, 0)
    store_stock_bulk = get_store_operational_stock_bulk(product_ids=[product.id])

    store_rows = []
    store_total = 0
    all_stores = Store.query.order_by(Store.name).all()
    store_map = {s.id: s.name for s in all_stores}

    lc = SkuLifecycle.query.filter_by(product_id=product.id).first()
    duv = lc.days_since_last_sale_global if lc else None
    duc = lc.days_since_last_purchase_global if lc else None

    analysis_end = get_analysis_end_date()
    demand_cutoff = analysis_end - timedelta(weeks=12)
    weekly_demand_row = db.session.query(
        db.func.sum(SalesWeeklyAgg.units)
    ).filter(
        SalesWeeklyAgg.product_id == product.id,
        SalesWeeklyAgg.week_start >= demand_cutoff
    ).scalar() or 0
    weekly_demand = weekly_demand_row / 12.0

    store_woc_data = {}
    if weekly_demand > 0:
        store_demand_rows = db.session.query(
            SalesWeeklyAgg.store_id,
            db.func.sum(SalesWeeklyAgg.units)
        ).filter(
            SalesWeeklyAgg.product_id == product.id,
            SalesWeeklyAgg.week_start >= demand_cutoff
        ).group_by(SalesWeeklyAgg.store_id).all()
        for sid, total_u in store_demand_rows:
            wd = (total_u or 0) / 12.0
            if wd > 0:
                store_woc_data[sid] = wd

    for sid, sname in store_map.items():
        qty = store_stock_bulk.get((sid, product.id), 0)
        if qty > 0:
            store_total += qty
        wd = store_woc_data.get(sid, 0)
        swoc = round(qty / wd, 1) if wd > 0 else None
        store_rows.append({'store': sname, 'qty': qty, 'woc': swoc, 'is_zero': qty == 0})

    store_rows.sort(key=lambda r: (-r['qty'], r['store']))

    total = cd_stock + store_total
    woc = round(total / weekly_demand, 1) if weekly_demand > 0 else None

    OVERSTOCK_WOC = 12
    if product.is_on_hold:
        status = 'blocked'
    elif duv is not None and duv >= no_movement_days:
        status = 'risk'
    elif total == 0:
        status = 'risk'
    elif woc is not None and woc >= OVERSTOCK_WOC:
        status = 'risk'
    else:
        status = 'ok'

    cd_snapshots = []
    cd_rows = db.session.query(
        StockCD.as_of_date, StockCD.quantity, StockCD.quality_status
    ).filter_by(product_id=product.id).order_by(StockCD.as_of_date.desc()).limit(20).all()
    for row in cd_rows:
        cd_snapshots.append({
            'date': row.as_of_date.isoformat() if row.as_of_date else '',
            'qty': int(row.quantity),
            'status': row.quality_status,
        })

    chart_cutoff = analysis_end - timedelta(weeks=12)
    sales_rows = db.session.query(
        SalesWeeklyAgg.week_start,
        db.func.sum(SalesWeeklyAgg.units)
    ).filter(
        SalesWeeklyAgg.product_id == product.id,
        SalesWeeklyAgg.week_start >= chart_cutoff
    ).group_by(SalesWeeklyAgg.week_start).order_by(SalesWeeklyAgg.week_start).all()

    chart_labels = [r[0].isoformat() for r in sales_rows]
    chart_values = [int(r[1] or 0) for r in sales_rows]

    hold_info = None
    if product.is_on_hold:
        hold_info = {
            'reason': product.hold_reason or 'Sin especificar',
            'source': product.hold_source or 'Manual',
            'created_at': product.hold_created_at.strftime('%Y-%m-%d %H:%M') if product.hold_created_at else None,
        }

    return jsonify({
        'sku': product.sku,
        'name': product.name or '',
        'category': product.category or '',
        'cd_stock': cd_stock,
        'store_stock': store_total,
        'total_stock': total,
        'stores_with_stock': sum(1 for r in store_rows if not r['is_zero']),
        'total_stores': len(store_rows),
        'woc': woc,
        'duv': duv,
        'duc': duc,
        'status': status,
        'is_on_hold': product.is_on_hold,
        'hold_info': hold_info,
        'store_breakdown': store_rows,
        'cd_snapshots': cd_snapshots,
        'chart_labels': chart_labels,
        'chart_values': chart_values,
    })


@bp.route('/product/<int:product_id>/clear_hold', methods=['POST'])
@login_required
def clear_product_hold(product_id):
    """Admin action to clear a product hold."""
    if current_user.role != 'Admin':
        flash('Solo administradores pueden liberar holds de SKU', 'danger')
        return redirect(url_for('uploads.stock_query'))
    
    product = Product.query.get_or_404(product_id)
    
    if not product.is_on_hold:
        flash(f'SKU {product.sku} no está en hold', 'warning')
        return redirect(url_for('uploads.stock_query', sku=product.sku))
    
    clear_reason = request.form.get('clear_reason', '').strip()
    if not clear_reason:
        flash('Debe proporcionar un motivo para liberar el hold', 'danger')
        return redirect(url_for('uploads.stock_query', sku=product.sku))
    
    old_reason = product.hold_reason
    old_source = product.hold_source
    
    product.is_on_hold = False
    product.hold_reason = None
    product.hold_source = None
    product.hold_created_at = None
    
    log_audit(
        action='product.hold_cleared',
        status='success',
        message=f'Hold liberado para SKU {product.sku}. Motivo anterior: {old_reason}. Motivo liberación: {clear_reason}',
        entity_type='Product',
        entity_id=product.id,
        metadata={
            'sku': product.sku,
            'previous_hold_reason': old_reason,
            'previous_hold_source': old_source,
            'clear_reason': clear_reason
        }
    )
    
    db.session.commit()
    flash(f'Hold liberado exitosamente para SKU {product.sku}', 'success')
    return redirect(url_for('uploads.stock_query', sku=product.sku))


@bp.route('/export_predictions', methods=['GET'])
@login_required
@require_permission('distribution:export')
def export_predictions():
    from io import BytesIO
    import pandas as pd

    run_id = request.args.get("run_id", "").strip()
    debug_mode = request.args.get("debug", "0") == "1"
    
    is_admin = current_user.role in ('Admin', 'Management')
    include_debug = debug_mode and is_admin
    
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
        flash('No hay predicciones para exportar.', 'warning')
        return redirect(url_for('dashboard.dashboard'))

    preds = (
        db.session.query(Prediction, Product, Store)
        .join(Product, Prediction.product_id == Product.id)
        .join(Store, Prediction.store_id == Store.id)
        .filter(Prediction.run_id == run_id)
        .filter(Prediction.quantity > 0)
        .order_by(Product.sku.asc(), Store.name.asc())
        .all()
    )

    rows = []
    for p, prod, st in preds:
        folio = ""
        responsable = ""
        categoria = ""
        fecha_doc = ""

        parts = (p.model_name or "").split("—", 1)
        base_model = parts[0].strip()
        meta_part = parts[1].strip() if len(parts) > 1 else ""

        if meta_part:
            meta_items = [m.strip() for m in meta_part.split("|")]
            for item in meta_items:
                low = item.lower()
                if low.startswith("folio:"):
                    folio = item.split(":", 1)[1].strip()
                elif low.startswith("resp:"):
                    responsable = item.split(":", 1)[1].strip()
                elif low.startswith("cat:"):
                    categoria = item.split(":", 1)[1].strip()
                elif low.startswith("fecha doc:"):
                    fecha_doc = item.split(":", 1)[1].strip()

        row = {
            "SKU": str(prod.sku),
            "Producto": prod.name,
            "Tienda": st.name,
            "Cantidad sugerida": p.quantity,
            "Modelo": base_model,
            "Folio": folio,
            "Responsable": responsable,
            "Categoría": categoria,
            "Fecha documento": fecha_doc,
            "Corrida": run_id[:8],
        }
        
        if include_debug:
            debug_data = p.get_debug()
            row["w0_units"] = debug_data.get('w0_units', '')
            row["w1_units"] = debug_data.get('w1_units', '')
            row["sma_mean"] = debug_data.get('sma_mean', '')
            row["weeks_target"] = debug_data.get('weeks_target', '')
            row["target_units"] = debug_data.get('target_units', '')
            row["stock_store_used"] = debug_data.get('stock_store_used', '')
            row["cd_stock_used"] = debug_data.get('cd_stock_used', '')
            row["suggested_before_caps"] = debug_data.get('suggested_before_caps', '')
            row["suggested_final"] = debug_data.get('suggested_final', '')
            row["reason_code"] = debug_data.get('reason_code', '')
            row["store_rank"] = debug_data.get('store_rank', '')
            row["total_sales_in_window"] = debug_data.get('total_sales_in_window', '')
        
        rows.append(row)

    if not rows:
        flash('No hay filas para exportar.', 'warning')
        return redirect(url_for('dashboard.dashboard'))

    df = pd.DataFrame(rows)
    df["SKU"] = df["SKU"].astype(str)

    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Distribucion")
        ws = writer.sheets["Distribucion"]
        for cell in ws["A"]:
            cell.number_format = "@"

    output.seek(0)
    today = date.today()
    suffix = "_DEBUG" if include_debug else ""
    fname = f"FastDSO_Distribution_{run_id[:8]}_{today.strftime('%Y%m%d')}{suffix}.xlsx"
    return send_file(
        output,
        as_attachment=True,
        download_name=fname,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

