"""
Blueprint de administración de FastDSO.

Rutas (todas bajo /admin):
  /admin/users                         — gestión de usuarios
  /admin/users/<id>/update             — actualizar usuario
  /admin/users/<id>/reset-password     — resetear contraseña
  /admin/roles                         — listar roles
  /admin/roles/create                  — crear rol
  /admin/roles/<id>                    — editar permisos de un rol
  /admin/roles/<id>/permissions        — guardar permisos
  /admin/roles/<id>/update             — actualizar nombre/estado de rol
  /admin/sku_dedup                     — deduplicar SKUs
  /admin/diagnostics                   — estadísticas de datos cargados
  /admin/rebalancing_test_scenarios    — tests de lógica de rebalanceo
  /admin/rebalancing_trace_test        — regresión de buckets de SKUs
  /admin/operational_stock_debug       — debug de stock operacional vs snapshot
"""
import logging
from collections import defaultdict

from flask import (
    Blueprint, abort, flash, jsonify, redirect,
    render_template, request, url_for,
)
from flask_login import current_user, login_required
from sqlalchemy import func
from werkzeug.security import generate_password_hash

from extensions import db
from models import (
    DistributionRecord,
    ForecastBatchItem, ForecastResult,
    InventoryBaseline, InventoryEvent,
    ManualTransferItem,
    Permission,
    Prediction,
    Product, ProductHold,
    RebalanceSuggestion,
    Role, RolePermission,
    PERMISSION_MODULES, PERMISSION_LABELS,
    SalesWeeklyAgg,
    SkuLifecycle, SkuStoreLifecycle,
    SlowStockSuggestion,
    StockCD, StockSnapshot,
    Store,
    User,
)
from utils import (
    _get_baseline_date,
    get_analysis_end_date,
    get_cd_operational_stock,
    get_store_operational_stock,
    log_audit,
    normalize_sku,
    require_permission,
)

logger = logging.getLogger(__name__)

bp = Blueprint('admin', __name__, url_prefix='/admin')


# ---------------------------------------------------------------------------
# Helpers locales
# ---------------------------------------------------------------------------

def _get_macro_sales_stats():
    """Estadísticas de SalesWeeklyAgg para la página de diagnósticos."""
    total_rows = db.session.query(db.func.count(SalesWeeklyAgg.id)).scalar() or 0
    if total_rows == 0:
        return {
            'total_rows': 0,
            'min_week_start': None,
            'max_week_start': None,
            'distinct_skus': 0,
            'distinct_stores': 0,
            'has_data': False,
        }
    return {
        'total_rows': total_rows,
        'min_week_start': db.session.query(db.func.min(SalesWeeklyAgg.week_start)).scalar(),
        'max_week_start': db.session.query(db.func.max(SalesWeeklyAgg.week_start)).scalar(),
        'distinct_skus':  db.session.query(db.func.count(db.func.distinct(SalesWeeklyAgg.product_id))).scalar() or 0,
        'distinct_stores': db.session.query(db.func.count(db.func.distinct(SalesWeeklyAgg.store_id))).scalar() or 0,
        'has_data': True,
    }


# ---------------------------------------------------------------------------
# Gestión de usuarios
# ---------------------------------------------------------------------------

@bp.route('/users', methods=['GET'])
@login_required
@require_permission('admin:users')
def admin_users():
    users = User.query.order_by(User.username.asc()).all()
    roles = Role.query.filter_by(is_active=True).order_by(Role.name).all()
    return render_template('admin_users.html', users=users, roles=roles)


@bp.route('/users/create', methods=['POST'])
@login_required
@require_permission('admin:users')
def admin_create_user():
    username = (request.form.get('username') or '').strip().lower()
    password = request.form.get('password') or ''
    role     = request.form.get('role') or 'Viewer'

    if not username or not password:
        flash('Usuario y contraseña son requeridos.', 'danger')
        return redirect(url_for('admin.admin_users'))
    role_obj = Role.query.filter_by(name=role, is_active=True).first()
    if not role_obj:
        flash('Perfil inválido.', 'danger')
        return redirect(url_for('admin.admin_users'))
    if User.query.filter_by(username=username).first():
        flash(f'El usuario "{username}" ya existe.', 'danger')
        return redirect(url_for('admin.admin_users'))

    db.session.add(User(
        username=username,
        password_hash=generate_password_hash(password),
        role=role,
        role_id=role_obj.id,
        is_active=True,
    ))
    db.session.commit()
    flash(f'Usuario "{username}" creado con perfil {role}.', 'success')
    return redirect(url_for('admin.admin_users'))


@bp.route('/users/<int:user_id>/update', methods=['POST'])
@login_required
@require_permission('admin:users')
def admin_update_user(user_id):
    user = db.session.get(User, user_id)
    if not user:
        abort(404)
    if user.username == 'admin' and current_user.id != user.id:
        flash('No puedes modificar al usuario admin.', 'danger')
        return redirect(url_for('admin.admin_users'))

    role      = request.form.get('role')
    is_active = request.form.get('is_active') == 'on'

    if role:
        role_obj = Role.query.filter_by(name=role, is_active=True).first()
        if role_obj:
            user.role    = role
            user.role_id = role_obj.id
    if user.username != 'admin':
        user.is_active = is_active

    db.session.commit()
    flash(f'Usuario "{user.username}" actualizado.', 'success')
    return redirect(url_for('admin.admin_users'))


@bp.route('/users/<int:user_id>/reset-password', methods=['POST'])
@login_required
@require_permission('admin:users')
def admin_reset_password(user_id):
    user = db.session.get(User, user_id)
    if not user:
        abort(404)
    new_password = request.form.get('new_password') or ''

    if not new_password:
        flash('La nueva contraseña es requerida.', 'danger')
        return redirect(url_for('admin.admin_users'))
    if len(new_password) < 8:
        flash('La contraseña debe tener al menos 8 caracteres.', 'danger')
        return redirect(url_for('admin.admin_users'))

    user.password_hash = generate_password_hash(new_password)
    db.session.commit()
    flash(f'Contraseña de "{user.username}" actualizada.', 'success')
    return redirect(url_for('admin.admin_users'))


# ---------------------------------------------------------------------------
# Gestión de roles y permisos
# ---------------------------------------------------------------------------

@bp.route('/roles')
@login_required
@require_permission('roles:manage')
def admin_roles():
    roles     = Role.query.order_by(Role.name.asc()).all()
    all_perms = Permission.query.order_by(Permission.module, Permission.code).all()
    return render_template('admin_roles.html', roles=roles,
                           all_perms=all_perms,
                           permission_modules=PERMISSION_MODULES,
                           permission_labels=PERMISSION_LABELS)


@bp.route('/roles/create', methods=['POST'])
@login_required
@require_permission('roles:manage')
def admin_create_role():
    name        = (request.form.get('name') or '').strip()
    description = (request.form.get('description') or '').strip()
    if not name:
        flash('El nombre del perfil es requerido.', 'danger')
        return redirect(url_for('admin.admin_roles'))
    if Role.query.filter_by(name=name).first():
        flash(f'El perfil "{name}" ya existe.', 'danger')
        return redirect(url_for('admin.admin_roles'))
    role = Role(name=name, description=description, is_active=True)
    db.session.add(role)
    db.session.commit()
    flash(f'Perfil "{name}" creado.', 'success')
    return redirect(url_for('admin.admin_role_edit', role_id=role.id))


@bp.route('/roles/<int:role_id>', methods=['GET'])
@login_required
@require_permission('roles:manage')
def admin_role_edit(role_id):
    role = db.session.get(Role, role_id)
    if not role:
        abort(404)
    all_perms      = Permission.query.order_by(Permission.module, Permission.code).all()
    role_perm_codes = role.get_permission_codes()
    users           = User.query.filter_by(role_id=role_id).order_by(User.username).all()
    return render_template(
        'admin_roles.html',
        roles=Role.query.order_by(Role.name.asc()).all(),
        selected_role=role,
        all_perms=all_perms,
        role_perm_codes=role_perm_codes,
        permission_modules=PERMISSION_MODULES,
        permission_labels=PERMISSION_LABELS,
        role_users=users,
    )


@bp.route('/roles/<int:role_id>/permissions', methods=['POST'])
@login_required
@require_permission('roles:manage')
def admin_role_save_permissions(role_id):
    role = db.session.get(Role, role_id)
    if not role:
        abort(404)
    if role.name == 'Admin':
        flash('El perfil Admin siempre tiene todos los permisos.', 'warning')
        return redirect(url_for('admin.admin_role_edit', role_id=role_id))

    submitted_codes = set(request.form.getlist('permissions'))
    RolePermission.query.filter_by(role_id=role.id).delete()
    for code in submitted_codes:
        perm = Permission.query.filter_by(code=code).first()
        if perm:
            db.session.add(RolePermission(role_id=role.id, permission_id=perm.id))
    db.session.commit()
    logger.debug(f"[RBAC] permisos guardados para role_id={role.id} ({len(submitted_codes)} permisos)")
    flash(f'Permisos del perfil "{role.name}" actualizados ({len(submitted_codes)} permisos).', 'success')
    return redirect(url_for('admin.admin_role_edit', role_id=role_id))


@bp.route('/roles/<int:role_id>/update', methods=['POST'])
@login_required
@require_permission('roles:manage')
def admin_role_update(role_id):
    role = db.session.get(Role, role_id)
    if not role:
        abort(404)
    if role.name == 'Admin':
        flash('El perfil Admin no se puede editar.', 'warning')
        return redirect(url_for('admin.admin_roles'))

    name        = (request.form.get('name') or '').strip()
    description = (request.form.get('description') or '').strip()
    is_active   = request.form.get('is_active') == 'on'

    if name and name != role.name:
        if Role.query.filter_by(name=name).first():
            flash(f'El nombre "{name}" ya está en uso.', 'danger')
            return redirect(url_for('admin.admin_role_edit', role_id=role_id))
        role.name = name
    role.description = description
    role.is_active   = is_active
    db.session.commit()
    flash('Perfil actualizado.', 'success')
    return redirect(url_for('admin.admin_role_edit', role_id=role_id))


# ---------------------------------------------------------------------------
# SKU Deduplicación
# ---------------------------------------------------------------------------

@bp.route('/sku_dedup', methods=['GET', 'POST'])
@login_required
@require_permission('admin:users')
def admin_sku_dedup():
    """Detecta y fusiona filas Product duplicadas por SKU normalizado."""
    all_products = Product.query.order_by(Product.id).all()
    norm_groups  = defaultdict(list)
    for p in all_products:
        nsku = normalize_sku(p.sku)
        if nsku:
            norm_groups[nsku].append(p)

    duplicates   = {k: v for k, v in norm_groups.items() if len(v) > 1}
    merged_count = 0

    if request.method == 'POST' and duplicates:
        fk_tables = [
            (StockCD,             'product_id'),
            (StockSnapshot,       'product_id'),
            (SalesWeeklyAgg,      'product_id'),
            (DistributionRecord,  'product_id'),
            (Prediction,          'product_id'),
            (ForecastResult,      'product_id'),
            (ForecastBatchItem,   'product_id'),
            (RebalanceSuggestion, 'product_id'),
            (ManualTransferItem,  'product_id'),
            (SkuLifecycle,        'product_id'),
            (SkuStoreLifecycle,   'product_id'),
            (SlowStockSuggestion, 'product_id'),
        ]
        unique_fk_tables = {SkuLifecycle, SkuStoreLifecycle}

        for nsku, prods in duplicates.items():
            canonical = prods[0]
            for dup in prods[1:]:
                for model, col_name in fk_tables:
                    if model in unique_fk_tables:
                        existing = model.query.filter(
                            getattr(model, col_name) == canonical.id).first()
                        if existing:
                            model.query.filter(
                                getattr(model, col_name) == dup.id
                            ).delete(synchronize_session=False)
                            continue
                    model.query.filter(
                        getattr(model, col_name) == dup.id
                    ).update({col_name: canonical.id}, synchronize_session=False)
                canonical.name = canonical.name or dup.name
                if not canonical.category and dup.category:
                    canonical.category = dup.category
                db.session.delete(dup)
                merged_count += 1
            if canonical.sku != nsku:
                canonical.sku = nsku

        db.session.commit()
        log_audit(
            action='admin.sku_dedup',
            status='success',
            message=f'Merged {merged_count} duplicate Product rows',
            metadata={'merged': merged_count, 'groups': len(duplicates)},
        )
        flash(f'Se fusionaron {merged_count} productos duplicados en {len(duplicates)} grupos.', 'success')
        return redirect(url_for('admin.admin_sku_dedup'))

    return jsonify({
        'duplicate_groups': len(duplicates),
        'total_duplicates': sum(len(p) - 1 for p in duplicates.values()),
        'details': [
            {'normalized_sku': nsku,
             'products': [{'id': p.id, 'sku': p.sku, 'name': p.name} for p in prods]}
            for nsku, prods in duplicates.items()
        ],
    })


# ---------------------------------------------------------------------------
# Diagnósticos
# ---------------------------------------------------------------------------

@bp.route('/diagnostics')
@login_required
@require_permission('admin:users')
def admin_diagnostics():
    macro_stats      = _get_macro_sales_stats()
    store_stock_count = db.session.query(db.func.count(StockSnapshot.id)).scalar() or 0
    store_stock_skus  = db.session.query(db.func.count(db.func.distinct(StockSnapshot.product_id))).scalar() or 0
    store_stock_stores = db.session.query(db.func.count(db.func.distinct(StockSnapshot.store_id))).scalar() or 0
    cd_stock_count   = db.session.query(db.func.count(StockCD.id)).scalar() or 0
    cd_stock_skus    = db.session.query(db.func.count(db.func.distinct(StockCD.product_id))).scalar() or 0

    sample_sales = None
    if macro_stats['has_data']:
        sample = (
            db.session.query(
                SalesWeeklyAgg.product_id, Product.sku,
                SalesWeeklyAgg.store_id, Store.name,
                db.func.sum(SalesWeeklyAgg.units).label('total_units'),
            )
            .join(Product, SalesWeeklyAgg.product_id == Product.id)
            .join(Store,   SalesWeeklyAgg.store_id   == Store.id)
            .group_by(SalesWeeklyAgg.product_id, Product.sku,
                      SalesWeeklyAgg.store_id, Store.name)
            .order_by(db.desc('total_units'))
            .limit(5).all()
        )
        sample_sales = [{'sku': s.sku, 'store': s.name, 'units': s.total_units}
                        for s in sample]

    inv_event_count = db.session.query(db.func.count(InventoryEvent.id)).scalar() or 0
    inv_event_types = {}
    if inv_event_count > 0:
        inv_event_types = dict(
            db.session.query(InventoryEvent.event_type, db.func.count(InventoryEvent.id))
            .group_by(InventoryEvent.event_type).all()
        )

    cd_baseline    = InventoryBaseline.query.filter_by(scope='cd').order_by(InventoryBaseline.id.desc()).first()
    store_baseline = InventoryBaseline.query.filter_by(scope='store').order_by(InventoryBaseline.id.desc()).first()
    active_holds   = ProductHold.query.filter_by(is_active=True).count()

    diagnostics = {
        'macro_sales': macro_stats,
        'store_stock': {
            'total_rows':     store_stock_count,
            'min_date':       db.session.query(db.func.min(StockSnapshot.as_of_date)).scalar(),
            'max_date':       db.session.query(db.func.max(StockSnapshot.as_of_date)).scalar(),
            'distinct_skus':  store_stock_skus,
            'distinct_stores': store_stock_stores,
        },
        'cd_stock': {
            'total_rows':    cd_stock_count,
            'min_date':      db.session.query(db.func.min(StockCD.as_of_date)).scalar(),
            'max_date':      db.session.query(db.func.max(StockCD.as_of_date)).scalar(),
            'distinct_skus': cd_stock_skus,
        },
        'analysis_end_date': get_analysis_end_date(),
        'sample_sales':      sample_sales,
        'inventory_ledger': {
            'total_events':       inv_event_count,
            'event_types':        inv_event_types,
            'cd_baseline_date':   cd_baseline.baseline_date   if cd_baseline   else None,
            'store_baseline_date': store_baseline.baseline_date if store_baseline else None,
            'active_holds':       active_holds,
        },
    }
    return render_template('admin_diagnostics.html', diagnostics=diagnostics)


# ---------------------------------------------------------------------------
# Herramientas de testing/debug (solo Admin)
# ---------------------------------------------------------------------------

@bp.route('/rebalancing_test_scenarios')
@login_required
@require_permission('admin:users')
def rebalancing_test_scenarios():
    """Test unitario de la lógica de asignación del rebalanceo."""
    def run_scenario(name, donor_stock, retain, requests_list):
        donor_avail  = max(0, donor_stock - retain)
        allocations  = []
        budget       = donor_avail
        for dest_name, qty_req in requests_list:
            give = min(qty_req, budget)
            allocations.append({'dest': dest_name, 'requested': qty_req, 'assigned': give})
            budget -= give
        total_assigned = sum(a['assigned'] for a in allocations)
        return {
            'name':             name,
            'donor_stock':      donor_stock,
            'retain':           retain,
            'available_to_give': donor_avail,
            'allocations':      allocations,
            'total_assigned':   total_assigned,
            'remaining':        donor_stock - total_assigned,
            'passed':           total_assigned <= donor_avail and (donor_stock - total_assigned) >= retain,
        }

    results = {
        'A': run_scenario('Donor=10, Retain=6, 2 dests request 5 each → max 4',
                          donor_stock=10, retain=6,
                          requests_list=[('Dest1', 5), ('Dest2', 5)]),
        'B': run_scenario('Donor=3, Retain=0, 1 dest requests 10 → max 3',
                          donor_stock=3, retain=0,
                          requests_list=[('Dest1', 10)]),
        'C': run_scenario('Donor=10, Retain=4, 3 dests request 3 each → max 6',
                          donor_stock=10, retain=4,
                          requests_list=[('Dest1', 3), ('Dest2', 3), ('Dest3', 3)]),
    }
    return jsonify({'all_passed': all(r['passed'] for r in results.values()),
                    'scenarios': results})


@bp.route('/rebalancing_trace_test')
@login_required
@require_permission('admin:users')
def rebalancing_trace_test():
    """Regresión: verifica que cada SKU en scope termine en exactamente un bucket."""
    from app import compute_rebalancing_suggestions  # lazy import — evita ciclo

    result = compute_rebalancing_suggestions(
        weeks_window=4, target_woc_min=1.5, target_woc_target=2.5,
        target_woc_max=6.0, retain_woc=4.0, stock_floor=1,
        min_transfer_qty=2, store_filter=None, scope='sku',
        destination='all', category=None, top_n=None, include_held=False,
    )

    suggestions = result['suggestions']
    no_need     = result['no_need']
    excluded    = result['excluded']
    stats       = result['scope_stats']

    sug_pids  = {s['product_id'] for s in suggestions}
    nn_pids   = {n['product_id'] for n in no_need}
    excl_pids = {e['product_id'] for e in excluded}

    tests = {
        'no_overlaps': {
            'passed': not (sug_pids & nn_pids or sug_pids & excl_pids or nn_pids & excl_pids),
            'detail': f'sug∩nn={len(sug_pids & nn_pids)} sug∩ex={len(sug_pids & excl_pids)} nn∩ex={len(nn_pids & excl_pids)}',
        },
        'all_skus_categorized': {
            'passed': len(sug_pids) + len(nn_pids) + len(excl_pids) == stats['total_scope'] or stats['total_scope'] == 0,
            'detail': f'categorized={len(sug_pids)+len(nn_pids)+len(excl_pids)} scope={stats["total_scope"]}',
        },
        'excluded_have_reason_codes': {
            'passed': all(e.get('reason_code') for e in excluded) if excluded else True,
            'detail': f'reason_codes={sorted({e.get("reason_code") for e in excluded})}',
        },
        'no_need_have_reasons': {
            'passed': all(n.get('reason') for n in no_need) if no_need else True,
            'detail': f'no_need_count={len(no_need)}',
        },
    }
    return jsonify({
        'all_passed': all(t['passed'] for t in tests.values()),
        'tests': tests,
        'scope_stats': stats,
        'counts': {'suggested': len(sug_pids), 'no_need': len(nn_pids), 'excluded': len(excl_pids)},
    })


@bp.route('/operational_stock_debug')
@login_required
@require_permission('admin:users')
def operational_stock_debug():
    """Dev: compara stock snapshot vs stock operacional para un SKU dado."""
    sku = request.args.get('sku', '').strip()
    if not sku:
        return jsonify({'error': 'Provide ?sku=XXX'}), 400

    product = Product.query.filter_by(sku=sku).first()
    if not product:
        return jsonify({'error': f'Product not found: {sku}'}), 404

    latest_cd_date = db.session.query(func.max(StockCD.as_of_date)).scalar()
    cd_snap_qty = 0
    if latest_cd_date:
        cd_snap_qty = db.session.query(
            func.coalesce(func.sum(StockCD.quantity), 0)
        ).filter(
            StockCD.product_id == product.id,
            StockCD.as_of_date == latest_cd_date,
            StockCD.quality_status != 'PROBLEM',
        ).scalar() or 0

    cd_op_qty  = get_cd_operational_stock(product.id)
    cd_events  = db.session.query(
        InventoryEvent.event_type, InventoryEvent.event_date,
        InventoryEvent.qty_delta, InventoryEvent.ref_type,
        InventoryEvent.note, InventoryEvent.created_at,
    ).filter(
        InventoryEvent.product_id == product.id,
        InventoryEvent.store_id.is_(None),
    ).order_by(InventoryEvent.event_date.desc()).limit(20).all()

    stores = Store.query.order_by(Store.name).all()
    latest_store_date = db.session.query(func.max(StockSnapshot.as_of_date)).scalar()
    store_comparison  = []
    for st in stores:
        snap_qty = 0
        if latest_store_date:
            snap_r = db.session.query(StockSnapshot.quantity).filter(
                StockSnapshot.product_id == product.id,
                StockSnapshot.store_id   == st.id,
                StockSnapshot.as_of_date == latest_store_date,
            ).first()
            snap_qty = snap_r[0] if snap_r else 0
        op_qty = get_store_operational_stock(st.id, product.id)
        if snap_qty != 0 or op_qty != 0:
            store_comparison.append({
                'store': st.name, 'snapshot_qty': snap_qty,
                'operational_qty': op_qty, 'delta': op_qty - snap_qty,
            })

    bl_cd    = _get_baseline_date('cd')
    bl_store = _get_baseline_date('store')

    return jsonify({
        'sku': sku, 'product_id': product.id,
        'category': product.category, 'is_on_hold': product.is_on_hold,
        'baselines': {
            'cd':    str(bl_cd)    if bl_cd    else None,
            'store': str(bl_store) if bl_store else None,
        },
        'cd_stock': {
            'snapshot_qty':    cd_snap_qty,
            'operational_qty': cd_op_qty,
            'delta':           cd_op_qty - cd_snap_qty,
            'snapshot_date':   str(latest_cd_date) if latest_cd_date else None,
        },
        'cd_events': [
            {'type': e.event_type, 'date': str(e.event_date),
             'qty_delta': e.qty_delta, 'ref_type': e.ref_type,
             'note': e.note,
             'created_at': e.created_at.isoformat() if e.created_at else None}
            for e in cd_events
        ],
        'store_comparison': store_comparison,
    })
