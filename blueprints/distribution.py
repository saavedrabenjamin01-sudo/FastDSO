"""Blueprint distribución FastDSO."""
import io
import json
from collections import defaultdict
from datetime import date, datetime, timedelta

import pandas as pd
from flask import (Blueprint, abort, flash, jsonify, redirect,  # noqa: F401
                   render_template, request, send_file, url_for)
from flask import current_app
from flask_login import current_user, login_required
from sqlalchemy import func, or_

from extensions import db
from models import (DistributionAdjustmentLog, DistributionPlan,
                    DistributionPlanLine, DistributionRecord, ForecastResult,
                    InventoryEvent, PlanActivityLog, PLAN_URGENCIES, Prediction,
                    PredictionRun, Product, Run, SalesWeeklyAgg,
                    Store)
from utils import (Pagination, clear_simulation, get_cd_operational_stock_bulk,
                   get_cd_stock_map, get_simulation_results,
                   get_store_operational_stock_bulk, has_active_simulation,
                   log_audit, normalize_sku, paginate_list,
                   require_permission, store_simulation_results)

bp = Blueprint('distribution', __name__)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _parse_distribution_manual_file(file):
    import csv
    import re as _re
    filename = file.filename.lower()
    rows = []

    if filename.endswith('.xlsx') or filename.endswith('.xls'):
        import openpyxl
        wb = openpyxl.load_workbook(file, read_only=True, data_only=True)
        ws = wb.active
        headers_raw = [str(c.value or '').strip().lower() for c in next(ws.iter_rows(min_row=1, max_row=1))]
        for row in ws.iter_rows(min_row=2, values_only=True):
            rows.append(dict(zip(headers_raw, [c if c is not None else '' for c in row])))
        wb.close()
    elif filename.endswith('.csv'):
        text = file.read().decode('utf-8-sig')
        reader = csv.DictReader(io.StringIO(text))
        for r in reader:
            rows.append({k.strip().lower(): v.strip() if isinstance(v, str) else v for k, v in r.items()})
    else:
        return [], "Formato no soportado. Use CSV o XLSX."

    if not rows:
        return [], "Archivo vacío."

    col_map = {}
    sample_keys = list(rows[0].keys())
    for k in sample_keys:
        kn = k.strip().lower()
        if kn in ('sku', 'codigo', 'código', 'product_code', 'code'):
            col_map['sku'] = k
        elif kn in ('quantity', 'qty', 'cantidad', 'units', 'unidades', 'qty_total'):
            col_map['qty'] = k
        elif kn in ('store', 'tienda', 'store_name', 'sucursal', 'destino'):
            col_map['store'] = k
        elif kn in ('product_name', 'producto', 'nombre', 'name', 'descripcion', 'descripción'):
            col_map['product_name'] = k
        elif kn in ('category', 'categoria', 'categoría', 'cat'):
            col_map['category'] = k
        elif kn in ('note', 'nota', 'notes', 'notas', 'observacion', 'observación'):
            col_map['note'] = k

    if 'sku' not in col_map:
        return [], "No se encontró columna SKU (aceptados: sku, codigo, código, code)."
    if 'qty' not in col_map:
        return [], "No se encontró columna de cantidad (aceptados: quantity, qty, cantidad, units, unidades)."
    if 'store' not in col_map:
        return [], "No se encontró columna de tienda (aceptados: store, tienda, sucursal, destino)."

    def _normalize_store_name(s):
        s = str(s).strip()
        s = _re.sub(r'\s+', ' ', s)
        return s

    agg = {}
    ignored_zero = 0
    skipped_invalid = 0
    store_display = {}
    for r in rows:
        raw_sku = str(r.get(col_map['sku'], '')).strip()
        sku = normalize_sku(raw_sku)
        if not sku:
            skipped_invalid += 1
            continue

        raw_store = _normalize_store_name(r.get(col_map['store'], ''))
        if not raw_store:
            skipped_invalid += 1
            continue

        raw_qty = r.get(col_map['qty'], '')
        try:
            qty = int(float(str(raw_qty)))
        except (ValueError, TypeError):
            skipped_invalid += 1
            continue
        if qty < 0:
            skipped_invalid += 1
            continue
        if qty == 0:
            ignored_zero += 1
            continue

        store_norm = raw_store.strip().lower()
        if store_norm not in store_display:
            store_display[store_norm] = raw_store

        key = (sku, store_norm)
        entry = agg.setdefault(key, {
            'sku': sku, 'store': store_display[store_norm], 'qty': 0,
            'product_name': '', 'category': '', 'note': ''
        })
        entry['qty'] += qty
        if col_map.get('product_name'):
            val = str(r.get(col_map['product_name'], '')).strip()
            if val and not entry['product_name']:
                entry['product_name'] = val
        if col_map.get('category'):
            val = str(r.get(col_map['category'], '')).strip()
            if val and not entry['category']:
                entry['category'] = val
        if col_map.get('note'):
            val = str(r.get(col_map['note'], '')).strip()
            if val and not entry['note']:
                entry['note'] = val

    result = list(agg.values())
    return result, None, ignored_zero, skipped_invalid


def compute_run_summary(run_id):
    """
    Compute summary for a distribution run for approval modal.
    Returns: {sku_count, total_units, top_skus, stores_count, category}
    """
    predictions = (
        db.session.query(
            Prediction.product_id,
            Product.sku,
            Product.name,
            db.func.sum(Prediction.quantity).label('total_qty')
        )
        .join(Product, Prediction.product_id == Product.id)
        .filter(Prediction.run_id == run_id)
        .filter(Prediction.quantity > 0)
        .group_by(Prediction.product_id, Product.sku, Product.name)
        .order_by(db.func.sum(Prediction.quantity).desc())
        .all()
    )

    if not predictions:
        return {
            'sku_count': 0,
            'total_units': 0,
            'top_skus': [],
            'stores_count': 0,
            'category': None
        }

    total_units = sum(p.total_qty for p in predictions)
    top_skus = [{'sku': p.sku, 'name': p.name[:30] + '...' if len(p.name) > 30 else p.name, 'qty': p.total_qty} for p in predictions[:5]]

    stores_count = db.session.query(db.func.count(db.func.distinct(Prediction.store_id))).filter(
        Prediction.run_id == run_id,
        Prediction.quantity > 0
    ).scalar() or 0

    run = Run.query.filter_by(run_id=run_id).first()
    category = run.categoria if run else None

    return {
        'sku_count': len(predictions),
        'total_units': total_units,
        'top_skus': top_skus,
        'stores_count': stores_count,
        'category': category
    }


def _create_plan_from_run_draft(run, user_id, status='DRAFT'):
    """Create a DistributionPlan + lines from a run's predictions.

    Called immediately after generation so the distributor can review/edit
    before sending to authorization.  Lines are seeded with:
        qty_planned  = engine output
        qty_suggested = engine output
        qty_final    = engine output
        is_manually_adjusted = False
    """
    folio = run.folio or f"PLAN-{run.run_id[:8].upper()}"
    existing_folio = DistributionPlan.query.filter_by(folio=folio).first()
    if existing_folio:
        folio = f"{folio}-{datetime.utcnow().strftime('%H%M%S')}"

    plan = DistributionPlan(
        folio=folio,
        source_run_id=run.run_id,
        source='AUTO',
        status=status,
        urgency=run.urgency or 'MEDIUM',
        notes_commercial=run.submit_note,
        created_by_user_id=user_id,
        created_at=datetime.utcnow(),
        exhaust_cd_stock=getattr(run, 'exhaust_cd_stock', False) or False,
    )
    db.session.add(plan)
    db.session.flush()

    predictions = (
        Prediction.query
        .filter_by(run_id=run.run_id)
        .filter(Prediction.quantity > 0)
        .all()
    )
    for pred in predictions:
        line = DistributionPlanLine(
            plan_id=plan.id,
            product_id=pred.product_id,
            store_id=pred.store_id,
            qty_planned=pred.quantity,
            qty_suggested=pred.quantity,
            qty_final=pred.quantity,
            is_manually_adjusted=False,
        )
        db.session.add(line)

    db.session.add(PlanActivityLog(
        plan_id=plan.id,
        action='CREATED_FOR_REVIEW',
        user_id=user_id,
        comment=f'Plan {folio} creado en borrador con {len(predictions)} líneas. Pendiente de revisión y autorización.',
    ))
    db.session.commit()
    current_app.logger.debug(f'[PLAN] auto distribution created plan_id={plan.id} status={status}')
    return plan


def _check_plan_over_allocation(plan):
    """Detect SKUs whose total qty_final across all stores exceeds the
    physical CD stock available for distribution (MAIN bucket). The legacy
    StockCD table represents this MAIN-bucket inventory; WEB-bucket stock
    is reserved for e-commerce and is intentionally NOT counted here.

    Returns a list of dicts: {sku, allocated, cd_available, over}.
    """
    over_list = []
    if not plan:
        return over_list

    # Sum allocated qty per product_id for the plan.
    alloc_by_pid = defaultdict(int)
    for ln in plan.lines:
        if not ln.product_id:
            continue
        eff = ln.qty_final if ln.qty_final is not None else (ln.qty_planned or 0)
        alloc_by_pid[ln.product_id] += int(eff or 0)

    if not alloc_by_pid:
        return over_list

    pids = list(alloc_by_pid.keys())
    cd_operational = get_cd_operational_stock_bulk(product_ids=pids)
    sku_by_pid = {
        r[0]: r[1]
        for r in db.session.query(Product.id, Product.sku).filter(Product.id.in_(pids)).all()
    }

    for pid, allocated in alloc_by_pid.items():
        cd = cd_operational.get(pid, 0)
        sku = sku_by_pid.get(pid)
        if sku is None:
            prod = db.session.get(Product, pid)
            sku = prod.sku if prod else f'#{pid}'
        if allocated > cd:
            over_list.append({
                'sku': sku,
                'allocated': allocated,
                'cd_available': cd,
                'over': allocated - cd,
            })
    over_list.sort(key=lambda x: -x['over'])
    return over_list


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@bp.route('/distribution/manual', methods=['GET', 'POST'])
@login_required
@require_permission('runs:view')
def distribution_manual():
    if request.method == 'GET':
        return render_template('distribution_manual.html', step='upload')

    action = request.form.get('action', 'parse')

    if action == 'parse':
        file = request.files.get('file')
        if not file or not file.filename:
            flash('Seleccione un archivo CSV o XLSX.', 'danger')
            return render_template('distribution_manual.html', step='upload')

        result = _parse_distribution_manual_file(file)
        if len(result) == 2:
            parsed, error = result
            ignored_zero = 0
            skipped_invalid = 0
        elif len(result) == 3:
            parsed, error, ignored_zero = result
            skipped_invalid = 0
        else:
            parsed, error, ignored_zero, skipped_invalid = result
        if error:
            flash(error, 'danger')
            return render_template('distribution_manual.html', step='upload')
        if not parsed:
            flash('No se encontraron líneas válidas en el archivo.', 'warning')
            return render_template('distribution_manual.html', step='upload')

        all_skus = list(set(item['sku'] for item in parsed))
        product_map = {}
        for i in range(0, len(all_skus), 500):
            chunk = all_skus[i:i+500]
            for p in Product.query.filter(Product.sku.in_(chunk)).all():
                product_map[p.sku] = p

        all_store_names = list(set(item['store'] for item in parsed))
        store_map = {}
        store_norm_map = {}
        for i in range(0, len(all_store_names), 500):
            chunk = all_store_names[i:i+500]
            for s in Store.query.filter(Store.name.in_(chunk)).all():
                store_map[s.name] = s
                store_norm_map[s.name.strip().lower()] = s
        if len(store_map) < len(all_store_names):
            all_stores_db = Store.query.all()
            for s in all_stores_db:
                norm = s.name.strip().lower()
                if norm not in store_norm_map:
                    store_norm_map[norm] = s

        unknown_stores = set()
        for item in parsed:
            if item['store'] not in store_map:
                norm = item['store'].strip().lower()
                if norm in store_norm_map:
                    store_map[item['store']] = store_norm_map[norm]
                else:
                    unknown_stores.add(item['store'])

        if unknown_stores:
            unknown_list = sorted(unknown_stores)[:20]
            extra = len(unknown_stores) - 20 if len(unknown_stores) > 20 else 0
            msg = f"Se encontraron {len(unknown_stores)} tienda(s) no reconocida(s): " + ", ".join(f'"{s}"' for s in unknown_list)
            if extra > 0:
                msg += f" ... y {extra} más"
            msg += ". Verifique los nombres contra el catálogo de tiendas."
            flash(msg, 'danger')
            return render_template('distribution_manual.html', step='upload', unknown_stores=unknown_list)

        cd_stock = get_cd_stock_map()
        preview_lines = []
        total_units = 0
        skus_new = 0
        skus_low_stock = 0

        sku_cd_checked = set()
        for item in parsed:
            product = product_map.get(item['sku'])
            store = store_map.get(item['store'])
            status = 'OK'
            warnings_list = []

            if not product:
                if item['sku'] not in sku_cd_checked:
                    skus_new += 1
                    sku_cd_checked.add(item['sku'])
                warnings_list.append('SKU nuevo (se creará)')
                cd_qty = 0
            else:
                pid = product.id
                cd_qty = cd_stock.get(pid, 0)
                if item['sku'] not in sku_cd_checked and item['qty'] > cd_qty:
                    skus_low_stock += 1
                    sku_cd_checked.add(item['sku'])
                if not item['product_name']:
                    item['product_name'] = product.name
                if not item['category']:
                    item['category'] = product.category or ''

            if warnings_list:
                status = 'WARN'

            total_units += item['qty']
            preview_lines.append({
                'sku': item['sku'],
                'store': item['store'],
                'store_id': store.id if store else None,
                'product_name': item['product_name'] or item['sku'],
                'category': item['category'] or '',
                'qty': item['qty'],
                'status': status,
                'warnings': '; '.join(warnings_list),
                'note': item['note'],
                'cd_stock': cd_qty
            })

        distinct_skus = len(set(l['sku'] for l in preview_lines))
        distinct_stores = len(set(l['store'] for l in preview_lines))
        urgency = request.form.get('urgency', 'MEDIUM')
        observation = request.form.get('observation', '').strip()

        return render_template(
            'distribution_manual.html',
            step='preview',
            preview_lines=preview_lines[:20],
            total_preview=len(preview_lines),
            total_units=total_units,
            total_skus=distinct_skus,
            total_stores=distinct_stores,
            skus_new=skus_new,
            skus_low_stock=skus_low_stock,
            ignored_zero=ignored_zero,
            skipped_invalid=skipped_invalid,
            urgency=urgency,
            observation=observation,
            lines_json=json.dumps(preview_lines)
        )

    elif action == 'create':
        lines_json = request.form.get('lines_json', '[]')
        urgency = request.form.get('urgency', 'MEDIUM')
        observation = request.form.get('observation', '').strip()

        try:
            all_lines = json.loads(lines_json)
        except (json.JSONDecodeError, TypeError):
            flash('Error al procesar datos. Intente de nuevo.', 'danger')
            return redirect(url_for('distribution.distribution_manual'))

        valid_lines = [l for l in all_lines if l.get('qty', 0) > 0 and l.get('store_id')]
        if not valid_lines:
            flash('No hay líneas con cantidad y tienda válida.', 'warning')
            return redirect(url_for('distribution.distribution_manual'))

        all_skus = list(set(l['sku'] for l in valid_lines))
        product_map = {}
        for i in range(0, len(all_skus), 500):
            chunk = all_skus[i:i+500]
            for p in Product.query.filter(Product.sku.in_(chunk)).all():
                product_map[p.sku] = p

        for l in valid_lines:
            if l['sku'] not in product_map:
                stub = Product(
                    sku=l['sku'],
                    name=l.get('product_name') or l['sku'],
                    category=l.get('category') or None
                )
                db.session.add(stub)
                db.session.flush()
                product_map[l['sku']] = stub
            else:
                product = product_map[l['sku']]
                if l.get('product_name') and (not product.name or product.name == product.sku):
                    product.name = l['product_name']
                if l.get('category') and not product.category:
                    product.category = l['category']

        now = datetime.utcnow()
        folio = f"MAN-{now.strftime('%Y%m%d-%H%M%S')}"
        existing = DistributionPlan.query.filter_by(folio=folio).first()
        if existing:
            folio = f"{folio}-{now.strftime('%f')[:4]}"

        plan = DistributionPlan(
            folio=folio,
            source='MANUAL',
            status='APPROVED',
            urgency=urgency if urgency in PLAN_URGENCIES else 'MEDIUM',
            notes_commercial=observation or None,
            created_by_user_id=current_user.id,
            created_at=now,
            approved_at=now,
            approved_by_user_id=current_user.id
        )
        db.session.add(plan)
        db.session.flush()

        total_units_created = 0
        lines_created = 0
        for l in valid_lines:
            product = product_map[l['sku']]
            line = DistributionPlanLine(
                plan_id=plan.id,
                product_id=product.id,
                store_id=l['store_id'],
                qty_planned=l['qty'],
                qty_suggested=l['qty'],
                qty_final=l['qty'],
                is_manually_adjusted=False,
                line_notes=l.get('note') or None
            )
            db.session.add(line)
            total_units_created += l['qty']
            lines_created += 1

        activity = PlanActivityLog(
            plan_id=plan.id,
            action='MANUAL_CREATED',
            user_id=current_user.id,
            comment=f'Folio manual creado con {lines_created} líneas, {len(set(l["sku"] for l in valid_lines))} SKUs, {total_units_created} uds'
        )
        db.session.add(activity)
        db.session.commit()

        wave_msg = ''
        try:
            from app import ensure_wave_for_plan
            wave = ensure_wave_for_plan(plan.id, current_user_id=current_user.id)
            wave_msg = f' | Pick Wave #{wave.id} ({wave.status})'
        except Exception as e:
            current_app.logger.error(f"[WMS] ERROR creating pick wave for manual plan {plan.id}: {e}")
            try:
                db.session.commit()
            except Exception:
                db.session.rollback()
            wave_msg = f' | Pick Wave no creada: {str(e)[:100]}'

        log_audit(
            action='distribution.manual.created',
            entity_type='distribution_plan',
            entity_id=plan.id,
            status='success',
            message=f'Folio manual {folio}: {lines_created} líneas, {total_units_created} uds{wave_msg}'
        )

        flash(f'Folio {folio} creado. {lines_created} líneas, {total_units_created} unidades.{wave_msg}', 'success')
        return redirect(url_for('planner.planner_detail', plan_id=plan.id))

    return redirect(url_for('distribution.distribution_manual'))


@bp.route('/distributions')
@login_required
@require_permission('distribution:export')
def distributions():
    """Distribuciones — módulo de historial y exportación de planes de distribución."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    per_page = per_page if per_page in [10, 20, 50] else 20

    status_filter = request.args.get('status', '').strip()
    responsable_filter = request.args.get('responsable', '').strip()
    search = request.args.get('search', '').strip()
    date_from = request.args.get('date_from', '').strip()
    date_to = request.args.get('date_to', '').strip()

    q = DistributionPlan.query

    if status_filter:
        q = q.filter(DistributionPlan.status == status_filter)

    if search:
        q = q.filter(
            or_(
                DistributionPlan.folio.ilike(f'%{search}%'),
                DistributionPlan.source_run_id.ilike(f'%{search}%'),
            )
        )

    if date_from:
        try:
            dt_from = datetime.strptime(date_from, '%Y-%m-%d')
            q = q.filter(DistributionPlan.created_at >= dt_from)
        except ValueError:
            pass

    if date_to:
        try:
            dt_to = datetime.strptime(date_to, '%Y-%m-%d') + timedelta(days=1)
            q = q.filter(DistributionPlan.created_at < dt_to)
        except ValueError:
            pass

    q = q.order_by(DistributionPlan.created_at.desc())
    pagination = q.paginate(page=page, per_page=per_page, error_out=False)

    run_ids = [p.source_run_id for p in pagination.items if p.source_run_id]
    run_map = {}
    if run_ids:
        runs_q = Run.query.filter(Run.run_id.in_(run_ids)).all()
        run_map = {r.run_id: r for r in runs_q}

    plan_rows = []
    for p in pagination.items:
        src_run = run_map.get(p.source_run_id) if p.source_run_id else None
        resp = (src_run.responsable if src_run and src_run.responsable
                else (p.created_by.username if p.created_by else '—'))
        if responsable_filter and responsable_filter.lower() not in resp.lower():
            continue
        plan_rows.append({
            'plan': p,
            'responsable': resp,
            'mode': (src_run.mode if src_run and src_run.mode else (p.source or '—')),
            'exhaust_cd': bool(
                getattr(src_run, 'exhaust_cd_stock', False) or
                getattr(p, 'exhaust_cd_stock', False)
            ),
            'total_stores': p.total_stores(),
            'total_skus': p.total_skus(),
            'total_units': p.total_units(),
        })

    all_statuses = ['DRAFT', 'DRAFT_REVIEW', 'APPROVED', 'IN_PROGRESS', 'PACKED', 'DISPATCHED', 'CLOSED', 'BLOCKED']

    return render_template(
        'distributions.html',
        plan_rows=plan_rows,
        pagination=pagination,
        status_filter=status_filter,
        responsable_filter=responsable_filter,
        search=search,
        date_from=date_from,
        date_to=date_to,
        per_page=per_page,
        all_statuses=all_statuses,
    )


@bp.route('/runs', methods=['GET'])
@login_required
@require_permission('runs:view')
def runs():
    """Display history of all runs with pagination, search, and filter chips."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 10, type=int)
    search = (request.args.get('search') or '').strip()
    run_type_filter = (request.args.get('run_type') or '').strip()

    open_approval = request.args.get('open_approval') == '1'
    approval_run_id = request.args.get('run_id', '').strip()

    per_page = per_page if per_page in [10, 25, 50] else 10

    runs_q = Run.query

    if run_type_filter:
        runs_q = runs_q.filter(Run.run_type == run_type_filter)

    if search:
        runs_q = runs_q.filter(
            or_(
                Run.run_id.ilike(f"%{search}%"),
                Run.folio.ilike(f"%{search}%"),
                Run.responsable.ilike(f"%{search}%"),
                Run.categoria.ilike(f"%{search}%"),
                Run.run_type.ilike(f"%{search}%")
            )
        )

    total = runs_q.count()
    runs_list = (
        runs_q
        .order_by(Run.created_at.desc())
        .offset((page - 1) * per_page)
        .limit(per_page)
        .all()
    )
    pagination = Pagination(page, per_page, total, runs_list)

    pending_approvals = Run.query.filter_by(status='PENDING_APPROVAL').order_by(Run.submitted_at.desc()).all() if current_user.has_permission('runs:approve') else []
    pending_count = len(pending_approvals)

    approval_modal_data = None
    if open_approval and approval_run_id and current_user.has_permission('runs:submit'):
        approval_run = Run.query.filter_by(run_id=approval_run_id).first()
        if approval_run and approval_run.status in ['DRAFT', 'completed'] and approval_run.run_type == 'distribution':
            approval_modal_data = {
                'run_id': approval_run_id,
                'folio': approval_run.folio or approval_run_id[:8],
                'summary': compute_run_summary(approval_run_id)
            }

    return render_template(
        'runs.html',
        runs=runs_list,
        pagination=pagination,
        search=search,
        per_page=per_page,
        run_type_filter=run_type_filter,
        pending_approvals=pending_approvals,
        pending_count=pending_count,
        can_approve=current_user.has_permission('runs:approve'),
        can_submit=current_user.has_permission('runs:submit'),
        approval_modal_data=approval_modal_data
    )


@bp.route('/run/<run_id>', methods=['GET'])
@login_required
@require_permission('runs:view')
def view_run(run_id):
    """View details of a specific run."""
    run = Run.query.filter_by(run_id=run_id).first_or_404()

    if run.run_type == 'distribution':
        predictions = (
            db.session.query(Prediction, Product, Store)
            .join(Product, Prediction.product_id == Product.id)
            .join(Store, Prediction.store_id == Store.id)
            .filter(Prediction.run_id == run_id)
            .filter(Prediction.quantity > 0)
            .order_by(Prediction.quantity.desc())
            .limit(100)
            .all()
        )
        from app import AI_ENABLED
        return render_template('run_detail.html', run=run, predictions=predictions, ai_enabled=AI_ENABLED)

    elif run.run_type == 'forecast_v2':
        forecast_results = (
            ForecastResult.query
            .filter_by(run_id=run_id)
            .order_by(ForecastResult.suggested.desc())
            .limit(100)
            .all()
        )
        from app import AI_ENABLED
        return render_template('run_detail.html', run=run, forecast_results=forecast_results, ai_enabled=AI_ENABLED)

    elif run.run_type == 'sales_upload':
        sales_summary = (
            db.session.query(
                Product.sku,
                Product.name,
                db.func.sum(DistributionRecord.quantity).label('total_qty')
            )
            .join(Product, DistributionRecord.product_id == Product.id)
            .filter(DistributionRecord.run_id == run_id)
            .group_by(Product.id, Product.sku, Product.name)
            .order_by(db.func.sum(DistributionRecord.quantity).desc())
            .limit(50)
            .all()
        )
        from app import AI_ENABLED
        return render_template('run_detail.html', run=run, sales_summary=sales_summary, ai_enabled=AI_ENABLED)

    from app import AI_ENABLED
    return render_template('run_detail.html', run=run, ai_enabled=AI_ENABLED)


@bp.route('/runs/<run_id>/activate', methods=['POST'])
@login_required
@require_permission('runs:view')
def activate_run(run_id):
    """Set a run as active (only one active at a time)."""
    if current_user.role not in ['Admin', 'Management']:
        flash('Solo Admin o Management pueden activar corridas.', 'danger')
        return redirect(url_for('distribution.runs'))

    run = Run.query.filter_by(run_id=run_id).first_or_404()

    if run.run_type != 'distribution':
        flash('Solo corridas de distribución pueden ser activadas.', 'warning')
        return redirect(url_for('distribution.runs'))

    Run.query.filter(Run.run_type == 'distribution').update({'is_active': False})
    run.is_active = True
    db.session.commit()

    log_audit(
        action='run.activate',
        entity_type='run',
        entity_id=run.id,
        run_id=run_id,
        status='success',
        message=f'Corrida {run_id[:8]} activada'
    )

    flash(f'Corrida {run_id[:8]} activada exitosamente.', 'success')
    return redirect(url_for('distribution.runs'))


@bp.route('/runs/<run_id>/status', methods=['POST'])
@login_required
@require_permission('runs:view')
def change_run_status(run_id):
    """Change run status (Admin/Manager only)."""
    if current_user.role not in ['Admin', 'Management']:
        flash('Solo Admin o Management pueden cambiar el estado.', 'danger')
        return redirect(url_for('distribution.runs'))

    new_status = request.form.get('status', '').strip()
    allowed_statuses = ['DRAFT', 'SIMULATED', 'APPROVED', 'EXECUTED', 'ARCHIVED', 'completed', 'failed']

    if new_status not in allowed_statuses:
        flash('Estado inválido.', 'danger')
        return redirect(url_for('distribution.runs'))

    run = Run.query.filter_by(run_id=run_id).first_or_404()
    old_status = run.status
    run.status = new_status
    db.session.commit()

    log_audit(
        action='run.status_change',
        entity_type='run',
        entity_id=run.id,
        run_id=run_id,
        status='success',
        message=f'Estado cambiado de {old_status} a {new_status}'
    )

    flash(f'Estado de corrida cambiado a {new_status}.', 'success')
    return redirect(url_for('distribution.runs'))


@bp.route('/runs/<run_id>/submit_for_approval', methods=['POST'])
@login_required
@require_permission('runs:submit')
def submit_for_approval(run_id):
    """Submit a distribution run for manager approval."""
    run = Run.query.filter_by(run_id=run_id).first_or_404()

    if run.run_type != 'distribution':
        flash('Solo se pueden enviar a autorización corridas de distribución', 'warning')
        return redirect(url_for('distribution.runs'))

    if run.status not in ['DRAFT', 'completed']:
        flash('Solo se pueden enviar a autorización corridas en estado BORRADOR', 'warning')
        return redirect(url_for('distribution.runs'))

    urgency = request.form.get('urgency', 'MEDIUM')
    submit_note = request.form.get('submit_note', '').strip()

    if urgency not in ['LOW', 'MEDIUM', 'URGENT']:
        urgency = 'MEDIUM'

    run.status = 'PENDING_APPROVAL'
    run.urgency = urgency
    run.submit_note = submit_note
    run.submitted_by_user_id = current_user.id
    run.submitted_at = datetime.utcnow()
    db.session.commit()

    log_audit(
        action='run.submit_for_approval',
        entity_type='run',
        entity_id=run.id,
        run_id=run_id,
        status='success',
        message=f'Enviado a autorización con urgencia {urgency}'
    )

    flash('Corrida enviada a autorización exitosamente', 'success')
    return redirect(url_for('distribution.runs'))


@bp.route('/runs/<run_id>/approve_and_send', methods=['POST'])
@login_required
@require_permission('runs:approve')
def approve_and_send(run_id):
    """Approve a run and send it to FastPlanner."""
    run = Run.query.filter_by(run_id=run_id).first_or_404()

    if run.run_type != 'distribution':
        flash('Solo se pueden aprobar corridas de distribución', 'warning')
        return redirect(url_for('distribution.runs'))

    if run.status != 'PENDING_APPROVAL':
        flash('Solo se pueden aprobar corridas en estado PENDIENTE DE APROBACIÓN', 'warning')
        return redirect(url_for('distribution.runs'))

    predictions_count = Prediction.query.filter_by(run_id=run.run_id).filter(Prediction.quantity > 0).count()
    if predictions_count == 0:
        flash('No hay cantidades positivas para enviar a bodega', 'warning')
        return redirect(url_for('distribution.runs'))

    # Reuse an existing pre-created DRAFT_REVIEW plan if the distributor already
    # went through the review page and clicked "Enviar a autorizar".
    plan = DistributionPlan.query.filter_by(
        source_run_id=run.run_id, status='DRAFT_REVIEW'
    ).first()

    if plan:
        # Plan was pre-created and reviewed — just stamp approval metadata.
        plan.approved_by_user_id = current_user.id
        plan.approved_at = datetime.utcnow()
        db.session.add(PlanActivityLog(
            plan_id=plan.id,
            action='APPROVED_BY_MANAGER',
            user_id=current_user.id,
            comment=f'Plan aprobado por {current_user.username} (flujo de revisión previa).'
        ))
        current_app.logger.debug(f'[PLAN] reusing existing plan_id={plan.id} status=DRAFT_REVIEW → APPROVED')
    else:
        # Backward-compat: plan was not pre-created (old runs / direct approval).
        folio = run.folio or f"PLAN-{run.run_id[:8].upper()}"
        existing_folio = DistributionPlan.query.filter_by(folio=folio).first()
        if existing_folio:
            folio = f"{folio}-{datetime.utcnow().strftime('%H%M%S')}"

        plan = DistributionPlan(
            folio=folio,
            source_run_id=run.run_id,
            status='DRAFT_REVIEW',
            urgency=run.urgency or 'MEDIUM',
            notes_commercial=run.submit_note,
            created_by_user_id=run.submitted_by_user_id,
            approved_by_user_id=current_user.id,
            created_at=run.submitted_at or datetime.utcnow(),
            approved_at=datetime.utcnow()
        )
        db.session.add(plan)
        db.session.flush()

        predictions = Prediction.query.filter_by(run_id=run.run_id).filter(Prediction.quantity > 0).all()
        for pred in predictions:
            line = DistributionPlanLine(
                plan_id=plan.id,
                product_id=pred.product_id,
                store_id=pred.store_id,
                qty_planned=pred.quantity,
                qty_suggested=pred.quantity,
                qty_final=pred.quantity,
                is_manually_adjusted=False
            )
            db.session.add(line)

        db.session.add(PlanActivityLog(
            plan_id=plan.id,
            action='CREATED_FOR_REVIEW',
            user_id=current_user.id,
            comment=f'Plan creado en revisión por {current_user.username} (flujo clásico).'
        ))
        current_app.logger.debug(f'[PLAN] auto distribution created plan_id={plan.id} status=DRAFT_REVIEW (compat path)')

    run.status = 'APPROVED'
    run.approved_by_user_id = current_user.id
    run.approved_at = datetime.utcnow()
    run.planner_plan_id = plan.id

    db.session.commit()

    log_audit(
        action='run.approved_and_sent',
        entity_type='run',
        entity_id=run.id,
        run_id=run_id,
        status='success',
        message=f'Corrida aprobada. Plan {plan.folio} listo para revisión.'
    )

    flash(f'Corrida aprobada. Plan {plan.folio} listo para revisión antes de enviar al Planner.', 'success')
    return redirect(url_for('distribution.distribution_review', plan_id=plan.id))


@bp.route('/distribution/review/<int:plan_id>')
@login_required
def distribution_review(plan_id):
    """Review page for a DRAFT / DRAFT_REVIEW distribution plan — edit qty_final before sending to Planner."""
    if not current_user.has_permission('distribution:edit') and not current_user.has_permission('runs:approve'):
        abort(403)
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan:
        abort(404)
    if plan.status not in ('DRAFT', 'DRAFT_REVIEW', 'APPROVED'):
        flash('Este plan ya no está en revisión.', 'warning')
        return redirect(url_for('planner.planner'))

    can_edit = plan.status in ('DRAFT', 'DRAFT_REVIEW') and current_user.has_permission('distribution:edit')

    lines = (
        DistributionPlanLine.query
        .filter_by(plan_id=plan.id)
        .join(Product, DistributionPlanLine.product_id == Product.id)
        .join(Store, DistributionPlanLine.store_id == Store.id, isouter=True)
        .order_by(Store.name, Product.sku)
        .all()
    )

    # ── Collect IDs for bulk lookups (avoid N+1) ─────────────────────────
    store_ids = list({l.store_id for l in lines if l.store_id})
    product_ids = list({l.product_id for l in lines if l.product_id})

    # ── CD stock (OK quality only) ────────────────────────────────────────
    # IMPORTANT: For folio distribution we use only the physical CD stock
    # available for outbound shipping (stock_bucket=MAIN). The legacy
    # `StockCD` table represents this MAIN-bucket inventory; WEB-bucket
    # stock lives in WmsInventory and must NOT be counted here, since it
    # is reserved for e-commerce / web fulfillment, not folio distribution.
    cd_stock_map_by_id = get_cd_operational_stock_bulk(product_ids=product_ids)
    # Also keep sku-keyed map for template compatibility
    cd_stock_map = {}
    for line in lines:
        if line.product:
            cd_stock_map[line.product.sku] = cd_stock_map_by_id.get(line.product_id, 0)

    # ── Store stock (operacional: snapshot + InventoryEvent) ──────────────
    store_stock_map = {}
    if store_ids and product_ids:
        operational = get_store_operational_stock_bulk(store_ids=store_ids, product_ids=product_ids)
        store_stock_map = {
            f"{store_id}_{product_id}": qty
            for (store_id, product_id), qty in operational.items()
        }

    # ── Recent sales (last 4 weeks from SalesWeeklyAgg) ──────────────────
    sales_map = {}
    if store_ids and product_ids:
        latest_week = db.session.query(db.func.max(SalesWeeklyAgg.week_start)).scalar()
        if latest_week:
            cutoff = latest_week - timedelta(days=27)
            sales_rows = (
                db.session.query(
                    SalesWeeklyAgg.store_id,
                    SalesWeeklyAgg.product_id,
                    db.func.sum(SalesWeeklyAgg.units),
                )
                .filter(
                    SalesWeeklyAgg.week_start >= cutoff,
                    SalesWeeklyAgg.store_id.in_(store_ids),
                    SalesWeeklyAgg.product_id.in_(product_ids),
                )
                .group_by(SalesWeeklyAgg.store_id, SalesWeeklyAgg.product_id)
                .all()
            )
            sales_map = {f"{r[0]}_{r[1]}": int(r[2] or 0) for r in sales_rows}

    # ── Filter dropdown values ────────────────────────────────────────────
    store_names_list = sorted({l.store.name for l in lines if l.store})
    categories_list = sorted({l.product.category for l in lines if l.product and l.product.category})

    # ── Store summary with warnings ───────────────────────────────────────
    store_summary = {}
    for line in lines:
        store_name = line.store.name if line.store else '—'
        eff = line.effective_qty()
        cd = cd_stock_map_by_id.get(line.product_id, 0)
        sk = f"{line.store_id}_{line.product_id}"
        ss = store_stock_map.get(sk)
        sales = sales_map.get(sk)
        has_warn = (
            (ss is not None and ss <= 0) or
            (cd == 0 and eff > 0) or
            (sales is None or sales == 0)
        )
        if store_name not in store_summary:
            store_summary[store_name] = {
                'skus': set(), 'units': 0, 'warnings': 0,
                'suggested': 0, 'edited': 0,
            }
        store_summary[store_name]['skus'].add(line.product_id)
        store_summary[store_name]['units'] += eff
        store_summary[store_name]['suggested'] += (line.qty_suggested or line.qty_planned)
        if line.is_manually_adjusted:
            store_summary[store_name]['edited'] += 1
        if has_warn:
            store_summary[store_name]['warnings'] += 1

    total_final_units = sum(v['units'] for v in store_summary.values())
    store_rows = sorted(
        [{'store': k,
          'skus': len(v['skus']),
          'units': v['units'],
          'suggested_total': v['suggested'],
          'delta_total': v['units'] - v['suggested'],
          'pct': round(v['units'] / total_final_units * 100, 1) if total_final_units else 0,
          'warnings': v['warnings'],
          'edited': v['edited'],
          'all_zero': v['units'] == 0,
         }
         for k, v in store_summary.items()],
        key=lambda x: -x['units']
    )

    adjusted_count = sum(1 for l in lines if l.is_manually_adjusted)

    # ── Total warnings across all lines ──────────────────────────────────
    total_warnings = sum(r['warnings'] for r in store_rows)

    # ── Group lines by store for accordion view ───────────────────────────
    lines_by_store = {}
    for line in lines:
        sname = line.store.name if line.store else '—'
        if sname not in lines_by_store:
            lines_by_store[sname] = []
        lines_by_store[sname].append(line)

    # ── Group lines by SKU + per-SKU allocation pool ─────────────────────
    # Pool model: each SKU is a shared pool. cd_available is the MAIN-bucket
    # CD stock; allocated is the sum of qty_final across all destination
    # stores for the same SKU; free = cd_available - allocated.
    lines_by_sku = {}
    sku_meta = {}  # sku -> {product_name, category, product_id}
    for line in lines:
        if not line.product:
            continue
        sku = line.product.sku
        if sku not in lines_by_sku:
            lines_by_sku[sku] = []
            sku_meta[sku] = {
                'product_id': line.product_id,
                'product_name': line.product.name or '—',
                'category': line.product.category or '',
            }
        lines_by_sku[sku].append(line)

    sku_pool_rows = []
    sku_overalloc_count = 0
    total_suggested_units = 0
    for sku, sku_lines in lines_by_sku.items():
        meta = sku_meta[sku]
        pid = meta['product_id']
        cd = cd_stock_map_by_id.get(pid, 0)
        allocated = sum(l.effective_qty() for l in sku_lines)
        suggested_total = sum((l.qty_suggested or l.qty_planned or 0) for l in sku_lines)
        total_suggested_units += suggested_total
        free = cd - allocated
        over = allocated > cd
        if over:
            sku_overalloc_count += 1
        sku_pool_rows.append({
            'sku': sku,
            'product_name': meta['product_name'],
            'category': meta['category'],
            'product_id': pid,
            'cd_available': cd,
            'allocated': allocated,
            'suggested_total': suggested_total,
            'free': free,
            'over': over,
            'lines': sku_lines,
            'store_count': len(sku_lines),
        })
    sku_pool_rows.sort(key=lambda r: (-r['allocated'], r['sku']))

    visible_skus = len(lines_by_sku)

    # ── Header metadata: model + responsable + fecha + estado ────────────
    source_run = None
    if plan.source_run_id:
        source_run = Run.query.filter_by(run_id=plan.source_run_id).first()
    plan_responsable = (source_run.responsable if source_run and source_run.responsable
                        else (plan.created_by.username if plan.created_by else '—'))
    plan_mode = (source_run.mode if source_run and source_run.mode else '—')
    plan_fecha = (source_run.created_at.strftime('%d/%m/%Y') if source_run and source_run.created_at
                  else (plan.created_at.strftime('%d/%m/%Y') if plan.created_at else '—'))

    # ── Exhaust mode metadata ──────────────────────────────────────────────
    plan_exhaust_cd = bool(
        getattr(source_run, 'exhaust_cd_stock', False)
        or getattr(plan, 'exhaust_cd_stock', False)
    )
    # Remanente CD = sum of (cd_available - currently_allocated) per SKU
    # A positive value means we could not fully exhaust CD stock.
    exhaust_cd_remainder = sum(
        max(row['cd_available'] - row['allocated'], 0)
        for row in sku_pool_rows
    )

    return render_template(
        'distribution_review.html',
        plan=plan,
        lines=lines,
        lines_by_store=lines_by_store,
        sku_pool_rows=sku_pool_rows,
        store_rows=store_rows,
        total_final_units=total_final_units,
        total_suggested_units=total_suggested_units,
        adjusted_count=adjusted_count,
        cd_stock_map=cd_stock_map,
        cd_stock_map_by_id=cd_stock_map_by_id,
        store_stock_map=store_stock_map,
        sales_map=sales_map,
        store_names_list=store_names_list,
        categories_list=categories_list,
        total_warnings=total_warnings,
        sku_overalloc_count=sku_overalloc_count,
        visible_skus=visible_skus,
        plan_responsable=plan_responsable,
        plan_mode=plan_mode,
        plan_fecha=plan_fecha,
        plan_exhaust_cd=plan_exhaust_cd,
        exhaust_cd_remainder=exhaust_cd_remainder,
        can_edit=can_edit,
    )


@bp.route('/distribution/review/<int:plan_id>/save', methods=['POST'])
@login_required
@require_permission('distribution:edit')
def distribution_review_save(plan_id):
    """Save adjusted qty_final values for all lines in the plan."""
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan or plan.status not in ('DRAFT', 'DRAFT_REVIEW'):
        abort(400)

    changed = 0
    for key, value in request.form.items():
        if not key.startswith('qty_final_'):
            continue
        try:
            line_id = int(key.split('_')[-1])
            new_qty = int(value)
            if new_qty < 0:
                new_qty = 0
        except (ValueError, IndexError):
            continue

        line = db.session.get(DistributionPlanLine, line_id)
        if not line or line.plan_id != plan.id:
            continue

        old_qty = line.qty_final if line.qty_final is not None else line.qty_planned
        if old_qty == new_qty:
            continue

        db.session.add(DistributionAdjustmentLog(
            plan_id=plan.id,
            line_id=line.id,
            old_qty_final=old_qty,
            new_qty_final=new_qty,
            changed_by_user_id=current_user.id,
        ))

        line.qty_final = new_qty
        line.is_manually_adjusted = (new_qty != (line.qty_suggested or line.qty_planned))

        note = request.form.get(f'note_{line_id}', '').strip()
        if note:
            line.adjustment_note = note

        current_app.logger.debug(f'[PLAN] line saved sku={line.product.sku if line.product else "?"} store={line.store.name if line.store else "?"} qty_final={new_qty}')
        changed += 1

    if changed:
        db.session.add(PlanActivityLog(
            plan_id=plan.id,
            action='QUANTITIES_ADJUSTED',
            user_id=current_user.id,
            comment=f'{changed} línea(s) ajustada(s) manualmente por {current_user.username}'
        ))
    db.session.commit()
    current_app.logger.info(f'[PLAN] saved adjustments plan_id={plan.id} folio={plan.folio} changed={changed}')

    flash(f'Ajustes guardados: {changed} línea(s) modificada(s).', 'success' if changed else 'info')

    # ── Soft warning (non-blocking): over-allocation vs CD MAIN stock ──
    over_list = _check_plan_over_allocation(plan)
    if over_list:
        sample = ', '.join(f"{r['sku']} (+{r['over']})" for r in over_list[:5])
        more = '…' if len(over_list) > 5 else ''
        flash(
            f'⚠ Atención: {len(over_list)} SKU(s) exceden el stock CD disponible: {sample}{more}. '
            f'Revisa antes de enviar a autorizar.',
            'warning'
        )

    return redirect(url_for('distribution.distribution_review', plan_id=plan_id))


@bp.route('/distribution/review/<int:plan_id>/submit_for_auth', methods=['POST'])
@login_required
@require_permission('distribution:edit')
def distribution_review_submit_auth(plan_id):
    """Move a DRAFT plan to DRAFT_REVIEW (awaiting manager approval) and
    submit its linked run for approval.  This is triggered by the
    'Enviar a autorizar' button on the review page."""
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan or plan.status != 'DRAFT':
        flash('Este plan ya fue enviado a autorización o no está en borrador.', 'warning')
        return redirect(url_for('distribution.distribution_review', plan_id=plan_id))

    # Persist any qty_final edits submitted in the same form POST.
    changed = 0
    for key, value in request.form.items():
        if not key.startswith('qty_final_'):
            continue
        try:
            line_id = int(key.split('_')[-1])
            new_qty = max(0, int(value))
        except (ValueError, IndexError):
            continue
        line = db.session.get(DistributionPlanLine, line_id)
        if not line or line.plan_id != plan.id:
            continue
        old_qty = line.qty_final if line.qty_final is not None else line.qty_planned
        if old_qty != new_qty:
            db.session.add(DistributionAdjustmentLog(
                plan_id=plan.id,
                line_id=line.id,
                old_qty_final=old_qty,
                new_qty_final=new_qty,
                changed_by_user_id=current_user.id,
            ))
            line.qty_final = new_qty
            line.is_manually_adjusted = (new_qty != (line.qty_suggested or line.qty_planned))
            note = request.form.get(f'note_{line_id}', '').strip()
            if note:
                line.adjustment_note = note
            changed += 1

    # Advance plan to DRAFT_REVIEW (locked for editing by non-approvers).
    plan.status = 'DRAFT_REVIEW'
    urgency = request.form.get('urgency', 'MEDIUM')
    if urgency not in ('LOW', 'MEDIUM', 'URGENT'):
        urgency = 'MEDIUM'
    submit_note = request.form.get('submit_note', '').strip()

    db.session.add(PlanActivityLog(
        plan_id=plan.id,
        action='SENT_FOR_AUTH',
        user_id=current_user.id,
        comment=f'Plan enviado a autorización por {current_user.username}. Urgencia: {urgency}. {changed} líneas ajustadas.',
    ))

    # Also submit the linked run for approval so it appears in the manager's queue.
    if plan.source_run_id:
        run = Run.query.filter_by(run_id=plan.source_run_id).first()
        if run and run.status in ('DRAFT', 'completed'):
            run.status = 'PENDING_APPROVAL'
            run.urgency = urgency
            run.submit_note = submit_note
            run.submitted_by_user_id = current_user.id
            run.submitted_at = datetime.utcnow()
            current_app.logger.info(f'[PLAN] sent to authorization plan_id={plan.id} status=READY_FOR_AUTH (run={run.run_id} → PENDING_APPROVAL)')

    db.session.commit()

    log_audit(
        action='distribution.plan.submit_for_auth',
        entity_type='distribution_plan',
        entity_id=plan.id,
        status='success',
        message=f'Plan {plan.folio} enviado a autorización con urgencia {urgency}.'
    )

    flash(f'Plan {plan.folio} enviado a autorización. Un responsable deberá aprobarlo para enviarlo al Planner.', 'success')

    # ── Soft warning (non-blocking): over-allocation vs CD MAIN stock ──
    over_list = _check_plan_over_allocation(plan)
    if over_list:
        sample = ', '.join(f"{r['sku']} (+{r['over']})" for r in over_list[:5])
        more = '…' if len(over_list) > 5 else ''
        flash(
            f'⚠ El plan se envió a autorización con {len(over_list)} SKU(s) por sobre el stock CD: '
            f'{sample}{more}. El responsable deberá validar la cobertura antes de aprobar.',
            'warning'
        )

    return redirect(url_for('distribution.runs'))


@bp.route('/distribution/review/<int:plan_id>/confirm', methods=['POST'])
@login_required
@require_permission('runs:approve')
def distribution_review_confirm(plan_id):
    """Confirm the reviewed plan — set APPROVED and create WMS wave."""
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan or plan.status != 'DRAFT_REVIEW':
        abort(400)

    active_lines = [l for l in plan.lines if (l.qty_final or l.qty_planned or 0) > 0]
    if not active_lines:
        flash('El plan no tiene ninguna línea con cantidad > 0. Ajusta antes de confirmar.', 'danger')
        return redirect(url_for('distribution.distribution_review', plan_id=plan_id))

    plan.status = 'APPROVED'
    db.session.add(PlanActivityLog(
        plan_id=plan.id,
        action='CONFIRMED_AND_SENT',
        user_id=current_user.id,
        comment=f'Plan confirmado y enviado a FastPlanner por {current_user.username}'
    ))
    db.session.commit()

    wave_msg = ''
    try:
        from app import ensure_wave_for_plan
        wave = ensure_wave_for_plan(plan.id, current_user_id=current_user.id)
        wave_msg = f' | WMS Pick Wave #{wave.id} creada ({wave.status})'
    except Exception as e:
        current_app.logger.error(f"[WMS] ERROR creating pick wave for plan {plan.id}: {e}")
        wave_msg = f' | WMS Pick Wave no creada: {str(e)}'
        flash(f'Plan enviado al Planner pero la Pick Wave WMS no se pudo generar: {str(e)}', 'warning')

    log_audit(
        action='distribution.review.confirmed',
        entity_type='distribution_plan',
        entity_id=plan.id,
        status='success',
        message=f'Plan {plan.folio} confirmado y enviado al Planner{wave_msg}'
    )

    flash(f'Plan {plan.folio} enviado al FastPlanner{wave_msg}', 'success')
    return redirect(url_for('planner.planner'))


@bp.route('/distribution/plan/<int:plan_id>/export')
@login_required
@require_permission('distribution:export')
def export_distribution_plan(plan_id):
    """Export a distribution plan to Excel using qty_final as the source of truth."""
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan:
        abort(404)

    lines = (
        DistributionPlanLine.query
        .filter_by(plan_id=plan.id)
        .join(Product, DistributionPlanLine.product_id == Product.id)
        .join(Store, DistributionPlanLine.store_id == Store.id, isouter=True)
        .order_by(Product.sku, Store.name)
        .all()
    )

    source_run = None
    if plan.source_run_id:
        source_run = Run.query.filter_by(run_id=plan.source_run_id).first()
    responsable = (source_run.responsable if source_run and source_run.responsable
                   else (plan.created_by.username if plan.created_by else '—'))

    current_app.logger.debug(f'[PLAN] export using qty_final plan_id={plan.id} folio={plan.folio} lines={len(lines)}')

    rows = []
    for line in lines:
        eff = line.effective_qty()
        sug = line.qty_suggested if line.qty_suggested is not None else line.qty_planned
        rows.append({
            'Folio': plan.folio,
            'SKU': str(line.product.sku) if line.product else '—',
            'Producto': (line.product.name or '—') if line.product else '—',
            'Categoría': (line.product.category or '—') if line.product else '—',
            'Tienda': line.store.name if line.store else '—',
            'Qty sugerida': sug or 0,
            'Qty final': eff,
            'Ajustado': 'Sí' if line.is_manually_adjusted else 'No',
            'Nota ajuste': line.adjustment_note or '',
            'Responsable': responsable,
            'Fecha': plan.created_at.strftime('%Y-%m-%d') if plan.created_at else '',
            'Estado': plan.status,
        })

    if not rows:
        rows.append({k: '' for k in [
            'Folio', 'SKU', 'Producto', 'Categoría', 'Tienda',
            'Qty sugerida', 'Qty final', 'Ajustado', 'Nota ajuste',
            'Responsable', 'Fecha', 'Estado'
        ]})

    df = pd.DataFrame(rows)
    df['SKU'] = df['SKU'].astype(str)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Distribución')
        ws = writer.sheets['Distribución']
        for cell in ws['A']:
            cell.number_format = '@'

    output.seek(0)
    fname = f'FastDSO_Plan_{plan.folio}_{date.today().strftime("%Y%m%d")}.xlsx'
    return send_file(
        output,
        as_attachment=True,
        download_name=fname,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    )


@bp.route('/runs/<run_id>/reject', methods=['POST'])
@login_required
@require_permission('runs:approve')
def reject_run(run_id):
    """Reject a run pending approval."""
    run = Run.query.filter_by(run_id=run_id).first_or_404()

    if run.run_type != 'distribution':
        flash('Solo se pueden rechazar corridas de distribución', 'warning')
        return redirect(url_for('distribution.runs'))

    if run.status != 'PENDING_APPROVAL':
        flash('Solo se pueden rechazar corridas en estado PENDIENTE DE APROBACIÓN', 'warning')
        return redirect(url_for('distribution.runs'))

    reject_comment = request.form.get('reject_comment', '').strip()
    if not reject_comment:
        flash('Se requiere un comentario para rechazar', 'warning')
        return redirect(url_for('distribution.runs'))

    # Restaurar el stock CD reservado por esta corrida (ver InventoryEvent
    # 'DISTRIBUTION_RESERVED' creado en generate_predictions_from_macro).
    reserved_by_product = (
        db.session.query(Prediction.product_id, func.sum(Prediction.quantity))
        .filter(Prediction.run_id == run_id)
        .group_by(Prediction.product_id)
        .all()
    )
    for product_id, qty in reserved_by_product:
        qty = int(qty or 0)
        if qty <= 0:
            continue
        db.session.add(InventoryEvent(
            event_type='DISTRIBUTION_REJECTED_RESTORE',
            event_date=date.today(),
            product_id=product_id,
            store_id=None,
            qty_delta=qty,
            ref_type='prediction_run',
            ref_id=run_id,
            note=f'Restauración por rechazo de corrida {run_id[:8]}',
            created_by_user_id=current_user.id,
        ))

    run.status = 'REJECTED'
    run.rejected_by_user_id = current_user.id
    run.rejected_at = datetime.utcnow()
    run.reject_comment = reject_comment
    db.session.commit()

    log_audit(
        action='run.rejected',
        entity_type='run',
        entity_id=run.id,
        run_id=run_id,
        status='success',
        message=f'Rechazado: {reject_comment[:50]}'
    )

    flash('Corrida rechazada', 'info')
    return redirect(url_for('distribution.runs'))


@bp.route('/runs/compare', methods=['GET'])
@login_required
@require_permission('runs:view')
def compare_runs():
    """Compare two distribution runs side by side."""
    left_id = request.args.get('left', '').strip()
    right_id = request.args.get('right', '').strip()

    distribution_runs = (
        Run.query
        .filter(Run.run_type == 'distribution')
        .order_by(Run.created_at.desc())
        .limit(50)
        .all()
    )

    left_run = None
    right_run = None
    comparison_data = []
    left_kpis = {}
    right_kpis = {}
    delta_kpis = {}

    if left_id and right_id:
        left_run = Run.query.filter_by(run_id=left_id).first()
        right_run = Run.query.filter_by(run_id=right_id).first()

        if left_run and right_run:
            left_preds = (
                db.session.query(
                    Product.sku,
                    Product.name,
                    Store.name.label('store_name'),
                    Prediction.quantity
                )
                .join(Product, Prediction.product_id == Product.id)
                .join(Store, Prediction.store_id == Store.id)
                .filter(Prediction.run_id == left_id)
                .all()
            )

            right_preds = (
                db.session.query(
                    Product.sku,
                    Product.name,
                    Store.name.label('store_name'),
                    Prediction.quantity
                )
                .join(Product, Prediction.product_id == Product.id)
                .join(Store, Prediction.store_id == Store.id)
                .filter(Prediction.run_id == right_id)
                .all()
            )

            left_map = {(str(p.sku), p.store_name): (p.name, p.quantity) for p in left_preds}
            right_map = {(str(p.sku), p.store_name): (p.name, p.quantity) for p in right_preds}

            all_keys = set(left_map.keys()) | set(right_map.keys())

            for key in all_keys:
                sku, store = key
                left_name, left_qty = left_map.get(key, ('', 0))
                right_name, right_qty = right_map.get(key, ('', 0))
                name = left_name or right_name
                delta = right_qty - left_qty

                comparison_data.append({
                    'sku': sku,
                    'name': name,
                    'store': store,
                    'left_qty': left_qty,
                    'right_qty': right_qty,
                    'delta': delta
                })

            comparison_data.sort(key=lambda x: abs(x['delta']), reverse=True)

            left_total = sum(p.quantity for p in left_preds)
            right_total = sum(p.quantity for p in right_preds)
            left_skus = len(set(p.sku for p in left_preds))
            right_skus = len(set(p.sku for p in right_preds))
            left_stores = len(set(p.store_name for p in left_preds))
            right_stores = len(set(p.store_name for p in right_preds))

            left_kpis = {'total_units': left_total, 'distinct_skus': left_skus, 'distinct_stores': left_stores}
            right_kpis = {'total_units': right_total, 'distinct_skus': right_skus, 'distinct_stores': right_stores}
            delta_kpis = {
                'total_units': right_total - left_total,
                'distinct_skus': right_skus - left_skus,
                'distinct_stores': right_stores - left_stores
            }

    return render_template(
        'runs_compare.html',
        distribution_runs=distribution_runs,
        left_id=left_id,
        right_id=right_id,
        left_run=left_run,
        right_run=right_run,
        comparison_data=comparison_data[:200],
        left_kpis=left_kpis,
        right_kpis=right_kpis,
        delta_kpis=delta_kpis
    )


@bp.route('/clear_simulation/<sim_type>', methods=['GET'])
@login_required
def clear_simulation_route(sim_type):
    """Clear simulation data and redirect."""
    if sim_type == 'all':
        clear_simulation(None)
        flash('Todas las simulaciones limpiadas.', 'info')
    else:
        clear_simulation(sim_type)
        flash('Simulación limpiada.', 'info')
    redirect_to = request.args.get('redirect', 'dashboard')
    return redirect(url_for(redirect_to))
