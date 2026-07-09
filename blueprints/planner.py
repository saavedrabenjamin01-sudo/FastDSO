"""Blueprint FastPlanner Kanban FastDSO."""
import io
import json
import logging
import math
import os
import uuid
from collections import defaultdict
from datetime import date, datetime

import pandas as pd
from flask import (Blueprint, flash, jsonify, redirect, render_template,
                   request, send_file, url_for)
from flask_login import current_user, login_required
from sqlalchemy import func

from extensions import db
from models import (DistributionPlan, DistributionPlanLine, InventoryEvent,
                    PlanActivityLog, PlannerWmsEventLog, Product, ProductHold,
                    Run, StockCD, StockSnapshot, Store, StoreTransferLine,
                    StoreTransferRun, User, WmsPickWave, WmsPickTask)
from models import PLAN_URGENCIES, WMS_WAVE_ACTIVE_STATUSES
from utils import (get_cd_operational_stock_bulk, get_store_operational_stock_bulk,
                   log_audit, require_permission, is_wms_mobile_user)

logger = logging.getLogger(__name__)
bp = Blueprint('planner', __name__)


# ─── Planner <-> WMS Orchestration Helpers ──────────────────────────────────

def _planner_wms_log(plan_id, event_type, wave_id=None, old_status=None, new_status=None,
                     assigned_user_id=None, created_by_user_id=None, note=None):
    """Write a PlannerWmsEventLog entry. Does not commit."""
    try:
        entry = PlannerWmsEventLog(
            plan_id=plan_id,
            wave_id=wave_id,
            event_type=event_type,
            old_status=old_status,
            new_status=new_status,
            assigned_user_id=assigned_user_id,
            created_by_user_id=created_by_user_id,
            note=note,
        )
        db.session.add(entry)
    except Exception as e:
        logger.warning(f"[PLANNER-WMS] WARNING: could not write event log {event_type}: {e}")


def ensure_wave_for_plan(plan_id, current_user_id=None):
    """
    Ensure the plan has an active WMS pick wave.
    Returns the wave. Raises RuntimeError on unrecoverable failure.
    """
    from app import wms_create_pick_wave_for_plan
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan:
        raise RuntimeError(f"Plan {plan_id} not found")

    if plan.wms_wave_id:
        wave = db.session.get(WmsPickWave, plan.wms_wave_id)
        if wave and wave.status != 'CANCELLED':
            logger.debug(f"[PLANNER-WMS] wave ensured plan={plan_id} wave={wave.id} (existing link)")
            return wave

    existing_wave = (
        db.session.query(WmsPickWave)
        .filter_by(plan_id=plan_id)
        .filter(WmsPickWave.status != 'CANCELLED')
        .order_by(WmsPickWave.created_at.desc())
        .first()
    )
    if existing_wave:
        plan.wms_wave_id = existing_wave.id
        plan.wms_status = existing_wave.status
        _planner_wms_log(plan_id, 'WAVE_CREATED', wave_id=existing_wave.id,
                         new_status=existing_wave.status, created_by_user_id=current_user_id,
                         note='Wave vinculada retroactivamente')
        db.session.commit()
        logger.info(f"[PLANNER-WMS] wave ensured plan={plan_id} wave={existing_wave.id} (backlinked)")
        return existing_wave

    try:
        wave, _total_req, _total_res = wms_create_pick_wave_for_plan(
            plan_id,
            priority=plan.urgency or 'MEDIUM',
            warehouse_code='MAIN',
            user=db.session.get(User, current_user_id) if current_user_id else None
        )
        plan.wms_wave_id = wave.id
        plan.wms_status = wave.status
        _planner_wms_log(plan_id, 'WAVE_CREATED', wave_id=wave.id,
                         new_status=wave.status, created_by_user_id=current_user_id)
        db.session.commit()
        logger.info(f"[PLANNER-WMS] wave ensured plan={plan_id} wave={wave.id} (newly created)")
        return wave
    except Exception as exc:
        db.session.rollback()
        _planner_wms_log(plan_id, 'WAVE_CREATION_FAILED', created_by_user_id=current_user_id,
                         note=str(exc)[:500])
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
        logger.error(f"[PLANNER-WMS] wave creation FAILED plan={plan_id}: {exc}")
        raise RuntimeError(f"No se pudo crear la pick wave: {exc}") from exc


def assign_picker_to_plan_wave(plan_id, picker_user_id, manager_user_id=None):
    """
    Assign a picker operator to the plan's WMS wave.
    Returns the wave.
    """
    wave = ensure_wave_for_plan(plan_id, current_user_id=manager_user_id)
    plan = db.session.get(DistributionPlan, plan_id)
    picker = db.session.get(User, picker_user_id)
    if not picker:
        raise ValueError(f"Usuario picker {picker_user_id} no encontrado")

    old_assigned = wave.assigned_to
    event_type = 'PICKER_REASSIGNED' if old_assigned and old_assigned != picker_user_id else 'PICKER_ASSIGNED'

    wave.assigned_to = picker_user_id
    wave.assigned_at = datetime.utcnow()
    if wave.status in ('READY_TO_ASSIGN', 'RELEASED'):
        wave.status = 'ASSIGNED'

    old_wms_status = plan.wms_status
    plan.assigned_to_user_id = picker_user_id
    if not plan.started_at:
        plan.started_at = datetime.utcnow()
    plan.wms_status = wave.status

    _planner_wms_log(plan_id, event_type, wave_id=wave.id,
                     old_status=old_wms_status, new_status=wave.status,
                     assigned_user_id=picker_user_id, created_by_user_id=manager_user_id,
                     note=f'Picker: {picker.username}')
    db.session.commit()
    logger.info(f'[PLANNER-WMS] picker assigned but plan stays in Aprobados '
                f'plan={plan_id} wave={wave.id} board_field=status value={plan.status} picker={picker.username}')
    return wave


def sync_plan_from_wave(wave_id, event_type=None, note=None, actor_user_id=None):
    """
    Mirror WMS wave status into the linked DistributionPlan.
    Manual waves (wave_source != PLANNER, plan_id=None) are skipped silently.
    """
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        return
    if not wave.plan_id:
        logger.debug(f"[PLANNER-WMS] sync skipped: wave={wave_id} is manual (source={wave.wave_source}), no plan linked")
        return
    plan = db.session.get(DistributionPlan, wave.plan_id)
    if not plan:
        return

    old_wms_status = plan.wms_status
    old_plan_status = plan.status
    plan.wms_status = wave.status
    if wave.assigned_to:
        plan.assigned_to_user_id = wave.assigned_to
    if not plan.wms_wave_id:
        plan.wms_wave_id = wave.id

    status_note = note
    if wave.status == 'ASSIGNED':
        logger.debug(f'[PLANNER-WMS] picker assigned but plan stays in Aprobados '
                     f'plan={plan.id} wave={wave_id} board_field=status value={plan.status}')

    elif wave.status == 'IN_PROGRESS' and plan.status == 'APPROVED':
        plan.status = 'IN_PROGRESS'
        plan.started_at = plan.started_at or datetime.utcnow()
        db.session.add(PlanActivityLog(
            plan_id=plan.id,
            action='TAKEN',
            user_id=actor_user_id,
            comment=f'Plan movido a En Progreso automáticamente porque wave #{wave_id} inició picking'
        ))
        status_note = (note or '') + f' | plan.status: {old_plan_status} → IN_PROGRESS'
        logger.info(f'[PLANNER-WMS] plan {plan.id} moved to En Progreso because wave {wave_id} started')

    elif wave.status in ('PICKED', 'CLOSED') and plan.status in ('APPROVED', 'IN_PROGRESS'):
        plan.status = 'PACKED'
        db.session.add(PlanActivityLog(
            plan_id=plan.id,
            action='PACKED',
            user_id=actor_user_id,
            comment=f'Plan movido a Empacado automáticamente porque wave #{wave_id} finalizó picking'
        ))
        status_note = (note or '') + f' | plan.status: {old_plan_status} → PACKED'
        logger.info(f'[PLANNER-WMS] plan {plan.id} moved to Empacado because wave {wave_id} finished')

    elif wave.status == 'NEEDS_REVIEW' and plan.status == 'APPROVED':
        plan.status = 'IN_PROGRESS'
        plan.started_at = plan.started_at or datetime.utcnow()
        db.session.add(PlanActivityLog(
            plan_id=plan.id,
            action='TAKEN',
            user_id=actor_user_id,
            comment=f'Plan movido a En Progreso (NEEDS_REVIEW) porque wave #{wave_id} reportó incidencias'
        ))
        status_note = (note or '') + f' | plan.status: {old_plan_status} → IN_PROGRESS (NEEDS_REVIEW)'
        logger.info(f'[PLANNER-WMS] plan {plan.id} moved to En Progreso (NEEDS_REVIEW) because wave {wave_id} started with issues')

    else:
        logger.debug(f'[PLANNER-WMS] no board column change: plan={plan.id} plan.status={plan.status} wave={wave_id} wave.status={wave.status}')

    _planner_wms_log(plan.id, event_type or 'WMS_STATUS_SYNCED', wave_id=wave.id,
                     old_status=old_wms_status, new_status=wave.status,
                     assigned_user_id=wave.assigned_to,
                     created_by_user_id=actor_user_id, note=status_note)
    db.session.commit()
    logger.info(f"[PLANNER-WMS] sync plan={plan.id} wave={wave_id} wms_status={wave.status} plan_status={plan.status}")


def get_wms_issues_for_plan(plan_id):
    """Return all WmsPickIssue rows for a plan via its linked pick wave(s)."""
    from models import WmsPickIssue
    return (
        db.session.query(WmsPickIssue)
        .join(WmsPickWave, WmsPickIssue.wave_id == WmsPickWave.id)
        .filter(WmsPickWave.plan_id == plan_id)
        .order_by(WmsPickIssue.wave_id, WmsPickIssue.task_id, WmsPickIssue.id)
        .all()
    )


def close_wave_and_update_plan(wave_id, actor_user_id=None):
    """Close the wave and sync the plan status."""
    from app import _wms_rollup_operator_kpi
    wave = db.session.get(WmsPickWave, wave_id)
    if not wave:
        raise RuntimeError(f"Wave {wave_id} not found")
    if wave.status not in ('PICKED', 'DONE'):
        raise ValueError(f"Solo se pueden cerrar waves en estado PICKED (actual: {wave.status})")
    wave.status = 'CLOSED'
    wave.closed_at = datetime.utcnow()
    db.session.commit()
    try:
        if wave.assigned_to and wave.pick_finished_at:
            _wms_rollup_operator_kpi(wave.assigned_to, wave.pick_finished_at.date())
            db.session.commit()
    except Exception:
        db.session.rollback()
    sync_plan_from_wave(wave_id, event_type='WAVE_CLOSED', actor_user_id=actor_user_id)
    logger.info(f"[PLANNER-WMS] wave closed plan={wave.plan_id} wave={wave_id}")


def check_priority_blocking(plan_urgency):
    """Check if a plan is blocked by higher priority plans. Returns (is_blocked, message)."""
    blocking_statuses = ['APPROVED', 'IN_PROGRESS', 'PACKED']
    if plan_urgency in ('MEDIUM', 'LOW'):
        urgent_blockers = DistributionPlan.query.filter(
            DistributionPlan.urgency == 'URGENT',
            DistributionPlan.status.in_(blocking_statuses)
        ).count()
        if urgent_blockers > 0:
            return True, f'Acción bloqueada: hay {urgent_blockers} folio(s) URGENTE(s) pendientes de despacho'
    if plan_urgency == 'LOW':
        medium_blockers = DistributionPlan.query.filter(
            DistributionPlan.urgency == 'MEDIUM',
            DistributionPlan.status.in_(blocking_statuses)
        ).count()
        if medium_blockers > 0:
            return True, f'Acción bloqueada: hay {medium_blockers} folio(s) MEDIO(s) pendientes de despacho'
    return False, ''


def get_actual_picked_qty_by_sku_for_plan(plan_id):
    """
    Return dict {sku: total_qty_picked} based on WmsPickTask rows linked to the plan's wave.
    """
    rows = (
        db.session.query(WmsPickTask.sku, func.sum(WmsPickTask.qty_picked))
        .join(WmsPickWave, WmsPickWave.id == WmsPickTask.wave_id)
        .filter(WmsPickWave.plan_id == plan_id)
        .group_by(WmsPickTask.sku)
        .all()
    )
    return {sku: (qty or 0) for sku, qty in rows}


def allocate_actual_picked_qty_to_store_lines(plan_id, actual_picked_by_sku):
    """
    Proportionally distribute actual_picked_by_sku quantities back to destination stores.
    Returns list of dicts: [{store_id, product_id, sku, product_name, qty_sent, store_name}]
    """
    plan_lines = (
        db.session.query(DistributionPlanLine)
        .filter_by(plan_id=plan_id)
        .filter(DistributionPlanLine.store_id.isnot(None))
        .order_by(DistributionPlanLine.product_id, DistributionPlanLine.id)
        .all()
    )

    product_lines = {}
    for line in plan_lines:
        product_lines.setdefault(line.product_id, []).append(line)

    result = []
    for product_id, lines in product_lines.items():
        if not lines:
            continue
        product = lines[0].product
        sku = product.sku if product else ''
        product_name = product.name if product else sku

        actual_qty = actual_picked_by_sku.get(sku, 0)
        if actual_qty <= 0:
            continue

        effective_qtys = [max(0, ln.effective_qty()) for ln in lines]
        total_planned = sum(effective_qtys)

        if total_planned <= 0:
            continue

        if actual_qty >= total_planned:
            for ln, eq in zip(lines, effective_qtys):
                if eq > 0:
                    result.append({
                        'store_id': ln.store_id,
                        'product_id': product_id,
                        'sku': sku,
                        'product_name': product_name,
                        'qty_sent': eq,
                        'store_name': ln.store.name if ln.store else str(ln.store_id),
                    })
        else:
            bases = []
            fracs = []
            for eq in effective_qtys:
                exact = actual_qty * eq / total_planned
                b = int(math.floor(exact))
                bases.append(b)
                fracs.append(exact - b)
            remainder = actual_qty - sum(bases)
            order = sorted(range(len(fracs)), key=lambda i: -fracs[i])
            for i in range(int(remainder)):
                bases[order[i]] += 1
            for ln, b in zip(lines, bases):
                if b > 0:
                    result.append({
                        'store_id': ln.store_id,
                        'product_id': product_id,
                        'sku': sku,
                        'product_name': product_name,
                        'qty_sent': b,
                        'store_name': ln.store.name if ln.store else str(ln.store_id),
                    })

    return result


def generate_store_transfer_for_plan(plan_id, user=None):
    """
    Generate a StoreTransferRun for a folio being closed.
    Returns (StoreTransferRun, actual_picked_by_sku, shipment_lines)
    Raises ValueError on safety violations (duplicate run, no wave).
    """
    plan = db.session.get(DistributionPlan, plan_id)
    if not plan:
        raise ValueError(f"Plan {plan_id} no encontrado")

    existing_run = db.session.query(StoreTransferRun).filter_by(
        plan_id=plan_id, status='POSTED'
    ).first()
    if existing_run:
        raise ValueError(
            f"Ya existe un envío a tiendas generado para este folio (TransferRun #{existing_run.id}). "
            "No se puede cerrar dos veces."
        )

    wave = None
    if plan.wms_wave_id:
        wave = db.session.get(WmsPickWave, plan.wms_wave_id)
    if not wave:
        wave = (
            db.session.query(WmsPickWave)
            .filter(WmsPickWave.plan_id == plan_id)
            .order_by(WmsPickWave.created_at.desc())
            .first()
        )
    if not wave:
        raise ValueError(
            "Este folio no tiene una ola WMS vinculada. "
            "No se puede generar el envío a tiendas."
        )
    if wave.status not in ('PICKED', 'CLOSED'):
        raise ValueError(
            f"La ola WMS debe estar en estado PICKED o CLOSED para cerrar el folio "
            f"(estado actual: {wave.status})."
        )

    actual_picked_by_sku = get_actual_picked_qty_by_sku_for_plan(plan_id)
    shipment_lines = allocate_actual_picked_qty_to_store_lines(plan_id, actual_picked_by_sku)

    transfer_run = StoreTransferRun(
        plan_id=plan_id,
        created_by_user_id=user.id if user else None,
        status='POSTED',
        total_lines=len(shipment_lines),
        total_units=sum(ln['qty_sent'] for ln in shipment_lines),
        note=f'Cierre folio {plan.folio}',
    )
    db.session.add(transfer_run)
    db.session.flush()

    latest_snap_date = (
        db.session.query(func.max(StockSnapshot.as_of_date)).scalar()
        or date.today()
    )

    for ln in shipment_lines:
        db.session.add(StoreTransferLine(
            transfer_run_id=transfer_run.id,
            store_id=ln['store_id'],
            product_id=ln['product_id'],
            sku=ln['sku'],
            product_name=ln['product_name'],
            qty_sent=ln['qty_sent'],
        ))

        db.session.add(InventoryEvent(
            event_type='STORE_INBOUND_FROM_FOLIO',
            event_date=date.today(),
            product_id=ln['product_id'],
            store_id=ln['store_id'],
            qty_delta=ln['qty_sent'],
            ref_type='store_transfer_run',
            ref_id=str(transfer_run.id),
            note=f"Envío desde folio {plan.folio}",
            created_by_user_id=user.id if user else None,
        ))

        snap = (
            db.session.query(StockSnapshot)
            .filter_by(
                as_of_date=latest_snap_date,
                product_id=ln['product_id'],
                store_id=ln['store_id'],
            )
            .first()
        )
        if snap:
            snap.quantity = max(0, snap.quantity + ln['qty_sent'])
        else:
            db.session.add(StockSnapshot(
                as_of_date=latest_snap_date,
                product_id=ln['product_id'],
                store_id=ln['store_id'],
                quantity=ln['qty_sent'],
            ))

    logger.info(f"[PLANNER] StoreTransferRun #{transfer_run.id} created: "
                f"plan={plan.folio} lines={len(shipment_lines)} "
                f"units={transfer_run.total_units}")

    return transfer_run, actual_picked_by_sku, shipment_lines


def get_assignable_pickers():
    """Return active users whose role grants wms:pick, sorted by username."""
    all_active = db.session.query(User).filter(User.is_active.is_(True)).order_by(User.username).all()
    return [u for u in all_active if u.has_permission('wms:pick')]


# ─── FastPlanner Routes ──────────────────────────────────────────────────────

@bp.route('/planner')
@login_required
@require_permission('planner:view')
def planner():
    """FastPlanner Kanban board for warehouse execution."""
    status_filter = request.args.get('status', '')
    urgency_filter = request.args.get('urgency', '')
    folio_search = request.args.get('folio', '').strip()
    web_source_filter = request.args.get('web_source', '')
    web_urgency_filter = request.args.get('web_urgency', urgency_filter)
    web_picker_filter = request.args.get('web_picker', type=int)

    plans_by_status = {}
    for status in ['APPROVED', 'IN_PROGRESS', 'PACKED', 'DISPATCHED', 'CLOSED']:
        query = DistributionPlan.query.filter_by(status=status)
        if urgency_filter:
            query = query.filter_by(urgency=urgency_filter)
        if folio_search:
            query = query.filter(DistributionPlan.folio.ilike(f'%{folio_search}%'))
        plans_by_status[status] = query.order_by(DistributionPlan.created_at.desc()).all()

    can_operate = current_user.has_permission('planner:operate')
    can_manage = current_user.has_permission('planner:manage') or current_user.has_permission('admin:users')

    operators = get_assignable_pickers() if can_manage else []

    blocking_statuses = ['APPROVED', 'IN_PROGRESS', 'PACKED']
    plan_urgent_blockers = DistributionPlan.query.filter(
        DistributionPlan.urgency == 'URGENT',
        DistributionPlan.status.in_(blocking_statuses)
    ).count()
    medium_blockers = DistributionPlan.query.filter(
        DistributionPlan.urgency == 'MEDIUM',
        DistributionPlan.status.in_(blocking_statuses)
    ).count()

    web_urgent_active = WMS_WAVE_ACTIVE_STATUSES + ('NEEDS_REVIEW',)
    wave_urgent_blockers = db.session.query(WmsPickWave).filter(
        WmsPickWave.urgency_level == 'URGENT',
        WmsPickWave.wave_source.in_(('MANUAL_WEB', 'MANUAL_OTHER')),
        WmsPickWave.status.in_(web_urgent_active)
    ).count()
    urgent_blockers = plan_urgent_blockers + wave_urgent_blockers

    can_start_medium = (urgent_blockers == 0)
    can_start_low = (urgent_blockers == 0 and medium_blockers == 0)

    all_plan_ids = []
    for plans in plans_by_status.values():
        all_plan_ids.extend([p.id for p in plans])
    waves_map = {}
    if all_plan_ids:
        plan_waves = (
            db.session.query(WmsPickWave)
            .filter(WmsPickWave.plan_id.in_(all_plan_ids))
            .order_by(WmsPickWave.created_at.desc())
            .all()
        )
        for w in plan_waves:
            if w.plan_id not in waves_map:
                waves_map[w.plan_id] = w

    web_q = db.session.query(WmsPickWave).filter(
        WmsPickWave.wave_source.in_(('MANUAL_WEB', 'MANUAL_OTHER')),
        WmsPickWave.status.notin_(('CANCELLED',))
    )
    if web_source_filter in ('MANUAL_WEB', 'MANUAL_OTHER'):
        web_q = web_q.filter(WmsPickWave.wave_source == web_source_filter)
    if web_urgency_filter in PLAN_URGENCIES:
        web_q = web_q.filter(WmsPickWave.urgency_level == web_urgency_filter)
    if web_picker_filter:
        web_q = web_q.filter(WmsPickWave.assigned_to == web_picker_filter)
    web_waves_all = web_q.order_by(WmsPickWave.priority_rank, WmsPickWave.created_at.desc()).all()

    _web_active_statuses = ('READY_TO_ASSIGN', 'ASSIGNED', 'NEEDS_REVIEW')
    _web_progress_statuses = ('IN_PROGRESS',)
    _web_done_statuses = ('PICKED', 'CLOSED')
    web_waves_pending  = [w for w in web_waves_all if w.status in _web_active_statuses]
    web_waves_progress = [w for w in web_waves_all if w.status in _web_progress_statuses]
    web_waves_done     = [w for w in web_waves_all if w.status in _web_done_statuses]

    logger.debug(f"[PLANNER-WMS] rendered WEB/manual waves source={web_source_filter or 'ALL'} "
                 f"pending={len(web_waves_pending)} in_progress={len(web_waves_progress)} done={len(web_waves_done)}")

    return render_template(
        'planner.html',
        plans_by_status=plans_by_status,
        status_filter=status_filter,
        urgency_filter=urgency_filter,
        folio_search=folio_search,
        can_operate=can_operate,
        can_manage=can_manage,
        operators=operators,
        PLAN_URGENCIES=PLAN_URGENCIES,
        urgent_blockers=urgent_blockers,
        medium_blockers=medium_blockers,
        can_start_medium=can_start_medium,
        can_start_low=can_start_low,
        waves_map=waves_map,
        web_waves_pending=web_waves_pending,
        web_waves_progress=web_waves_progress,
        web_waves_done=web_waves_done,
        web_source_filter=web_source_filter,
        web_urgency_filter=web_urgency_filter,
        web_picker_filter=web_picker_filter,
    )


@bp.route('/planner/<int:plan_id>')
@login_required
@require_permission('planner:view')
def planner_detail(plan_id):
    """FastPlanner plan detail view."""
    plan = DistributionPlan.query.get_or_404(plan_id)

    page = request.args.get('page', 1, type=int)
    per_page = 10

    lines_query = plan.lines.join(Product).join(Store).order_by(Product.sku, Store.name)
    total_lines = lines_query.count()
    lines = lines_query.offset((page - 1) * per_page).limit(per_page).all()
    total_pages = max(1, (total_lines + per_page - 1) // per_page)

    activities = plan.activity_logs.limit(50).all()
    can_operate = current_user.has_permission('planner:operate')
    can_manage = current_user.has_permission('planner:manage') or current_user.has_permission('admin:users')

    latest_wave = None
    if plan.wms_wave_id:
        latest_wave = db.session.get(WmsPickWave, plan.wms_wave_id)
    if not latest_wave:
        latest_wave = (
            db.session.query(WmsPickWave)
            .filter(WmsPickWave.plan_id == plan.id)
            .order_by(WmsPickWave.created_at.desc())
            .first()
        )

    planner_events = (
        db.session.query(PlannerWmsEventLog)
        .filter_by(plan_id=plan.id)
        .order_by(PlannerWmsEventLog.created_at.desc())
        .limit(20)
        .all()
    )

    operators = get_assignable_pickers() if can_manage else []
    wms_issues = get_wms_issues_for_plan(plan.id)

    actual_picked_by_sku = {}
    store_shipment_preview = []
    existing_transfer_run = None

    if plan.status == 'DISPATCHED' and latest_wave and latest_wave.status in ('PICKED', 'CLOSED'):
        actual_picked_by_sku = get_actual_picked_qty_by_sku_for_plan(plan.id)
        raw_lines = allocate_actual_picked_qty_to_store_lines(plan.id, actual_picked_by_sku)
        store_groups = {}
        for ln in raw_lines:
            sn = ln['store_name']
            if sn not in store_groups:
                store_groups[sn] = {'sku_count': 0, 'total_units': 0}
            store_groups[sn]['sku_count'] += 1
            store_groups[sn]['total_units'] += ln['qty_sent']
        store_shipment_preview = [
            {'store_name': k, 'sku_count': v['sku_count'], 'total_units': v['total_units']}
            for k, v in sorted(store_groups.items(), key=lambda x: -x[1]['total_units'])
        ]

    if plan.store_transfer_run_id:
        existing_transfer_run = db.session.get(StoreTransferRun, plan.store_transfer_run_id)

    return render_template(
        'planner_detail.html',
        plan=plan,
        lines=lines,
        activities=activities,
        page=page,
        total_pages=total_pages,
        total_lines=total_lines,
        can_operate=can_operate,
        can_manage=can_manage,
        latest_wave=latest_wave,
        planner_events=planner_events,
        operators=operators,
        wms_issues=wms_issues,
        actual_picked_by_sku=actual_picked_by_sku,
        store_shipment_preview=store_shipment_preview,
        existing_transfer_run=existing_transfer_run,
    )


@bp.route('/planner/<int:plan_id>/take', methods=['POST'])
@login_required
@require_permission('planner:operate')
def planner_take(plan_id):
    """Take a plan: move from APPROVED to IN_PROGRESS."""
    plan = DistributionPlan.query.get_or_404(plan_id)

    if plan.status != 'APPROVED':
        flash('Solo se pueden tomar planes en estado APROBADO', 'warning')
        return redirect(url_for('planner.planner'))

    is_blocked, block_msg = check_priority_blocking(plan.urgency)
    if is_blocked:
        flash(block_msg, 'danger')
        return redirect(url_for('planner.planner')), 403

    plan.status = 'IN_PROGRESS'
    plan.assigned_to_user_id = current_user.id
    plan.started_at = datetime.utcnow()

    log = PlanActivityLog(
        plan_id=plan.id,
        action='TAKEN',
        user_id=current_user.id,
        comment=f'Plan tomado por {current_user.username}'
    )
    db.session.add(log)
    db.session.commit()

    try:
        assign_picker_to_plan_wave(plan.id, current_user.id, manager_user_id=current_user.id)
    except Exception as e:
        logger.warning(f"[PLANNER-WMS] WARNING: wave assign failed for plan {plan.id}: {e}")

    flash(f'Plan {plan.folio} tomado exitosamente', 'success')
    return redirect(url_for('planner.planner'))


@bp.route('/planner/<int:plan_id>/assign-picker', methods=['POST'])
@login_required
@require_permission('planner:manage')
def planner_assign_picker(plan_id):
    """Manager assigns a picker operator to a plan's WMS wave."""
    plan = DistributionPlan.query.get_or_404(plan_id)
    picker_user_id = request.form.get('picker_user_id', type=int)
    if not picker_user_id:
        flash('Selecciona un operador', 'warning')
        return redirect(url_for('planner.planner_detail', plan_id=plan_id))
    next_dest = request.form.get('next', '')
    picker = db.session.get(User, picker_user_id)
    if not picker or not picker.is_active:
        flash('Operador no válido o inactivo', 'danger')
        return redirect(url_for('planner.planner') if next_dest == 'planner' else url_for('planner.planner_detail', plan_id=plan_id))
    if not picker.has_permission('wms:pick'):
        flash(f'{picker.username} no tiene el permiso de picking requerido (wms:pick)', 'danger')
        return redirect(url_for('planner.planner') if next_dest == 'planner' else url_for('planner.planner_detail', plan_id=plan_id))
    try:
        wave = assign_picker_to_plan_wave(plan_id, picker_user_id, manager_user_id=current_user.id)
        flash(f'Picker {picker.username} asignado a la wave #{wave.id}', 'success')
    except (ValueError, RuntimeError) as e:
        flash(f'Error al asignar picker: {e}', 'danger')
    if next_dest == 'planner':
        return redirect(url_for('planner.planner'))
    return redirect(url_for('planner.planner_detail', plan_id=plan_id))


@bp.route('/planner/<int:plan_id>/ensure-wave', methods=['POST'])
@login_required
@require_permission('planner:manage')
def planner_ensure_wave(plan_id):
    """Manager manually triggers wave creation/recovery for a plan."""
    plan = DistributionPlan.query.get_or_404(plan_id)
    try:
        wave = ensure_wave_for_plan(plan_id, current_user_id=current_user.id)
        flash(f'Pick Wave #{wave.id} ({wave.status}) vinculada al folio {plan.folio}', 'success')
    except RuntimeError as e:
        flash(f'No se pudo crear/recuperar la wave: {e}', 'danger')
    return redirect(url_for('planner.planner_detail', plan_id=plan_id))


@bp.route('/planner/<int:plan_id>/pack', methods=['POST'])
@login_required
@require_permission('planner:operate')
def planner_pack(plan_id):
    """Pack a plan: move from IN_PROGRESS to PACKED."""
    plan = DistributionPlan.query.get_or_404(plan_id)

    if plan.status != 'IN_PROGRESS':
        flash('Solo se pueden empacar planes en estado EN PROGRESO', 'warning')
        return redirect(url_for('planner.planner'))

    is_blocked, block_msg = check_priority_blocking(plan.urgency)
    if is_blocked:
        flash(block_msg, 'danger')
        return redirect(url_for('planner.planner')), 403

    plan.status = 'PACKED'

    log = PlanActivityLog(
        plan_id=plan.id,
        action='PACKED',
        user_id=current_user.id,
        comment=f'Plan empacado por {current_user.username}'
    )
    db.session.add(log)
    db.session.commit()

    flash(f'Plan {plan.folio} marcado como EMPACADO', 'success')
    return redirect(url_for('planner.planner'))


@bp.route('/planner/<int:plan_id>/dispatch', methods=['POST'])
@login_required
@require_permission('planner:operate')
def planner_dispatch(plan_id):
    """Dispatch a plan: move from PACKED to DISPATCHED."""
    plan = DistributionPlan.query.get_or_404(plan_id)

    if plan.status != 'PACKED':
        flash('Solo se pueden despachar planes en estado EMPACADO', 'warning')
        return redirect(url_for('planner.planner'))

    is_blocked, block_msg = check_priority_blocking(plan.urgency)
    if is_blocked:
        flash(block_msg, 'danger')
        return redirect(url_for('planner.planner')), 403

    plan.status = 'DISPATCHED'

    dispatch_batch_id = str(uuid.uuid4())
    dispatch_events = 0
    lines = DistributionPlanLine.query.filter_by(plan_id=plan.id).all()
    for line in lines:
        if line.qty_planned and line.qty_planned > 0:
            db.session.add(InventoryEvent(
                event_type='STORE_RECEIPT',
                event_date=date.today(),
                product_id=line.product_id,
                store_id=line.store_id,
                qty_delta=line.qty_planned,
                ref_type='planner_dispatch',
                ref_id=dispatch_batch_id,
                note=f'Folio {plan.folio}',
                created_by_user_id=current_user.id,
            ))
            dispatch_events += 1

    log = PlanActivityLog(
        plan_id=plan.id,
        action='DISPATCHED',
        user_id=current_user.id,
        comment=f'Plan despachado por {current_user.username}. {dispatch_events} eventos STORE_RECEIPT creados.'
    )
    db.session.add(log)
    db.session.commit()

    logger.info(f"[INVENTORY] Planner dispatch folio={plan.folio}: {dispatch_events} STORE_RECEIPT events (batch={dispatch_batch_id})")

    flash(f'Plan {plan.folio} marcado como DESPACHADO', 'success')
    return redirect(url_for('planner.planner'))


@bp.route('/planner/<int:plan_id>/close', methods=['POST'])
@login_required
@require_permission('planner:operate')
def planner_close(plan_id):
    """Close a plan: move from DISPATCHED to CLOSED."""
    plan = DistributionPlan.query.get_or_404(plan_id)

    if plan.status != 'DISPATCHED':
        flash('Solo se pueden cerrar planes en estado DESPACHADO', 'warning')
        return redirect(url_for('planner.planner'))

    try:
        transfer_run, _actual_picked, _shipment_lines = generate_store_transfer_for_plan(
            plan.id, user=current_user
        )
    except ValueError as _ve:
        flash(str(_ve), 'danger')
        return redirect(url_for('planner.planner_detail', plan_id=plan.id))
    except Exception as _ge:
        db.session.rollback()
        flash(f'Error al generar el envío a tiendas: {_ge}', 'danger')
        return redirect(url_for('planner.planner_detail', plan_id=plan.id))

    exceptions_count = 0
    exceptions_file_name = None
    latest_cd_date = db.session.query(db.func.max(StockCD.as_of_date)).scalar() or date.today()

    wms_issues = get_wms_issues_for_plan(plan.id)
    hold_reason_codes = {'DAMAGED', 'QUALITY_HOLD', 'NOT_FOUND', 'NO_STOCK', 'COUNT_MISMATCH', 'MIXED_SKU'}
    for issue in wms_issues:
        if issue.reason_code not in hold_reason_codes:
            continue
        if not issue.missing_qty or issue.missing_qty <= 0:
            continue
        product = db.session.get(Product, issue.product_id)
        if not product:
            continue

        hold_reason = f'WMS picking ({issue.reason_code}) - Folio {plan.folio}'
        if issue.operator_note:
            hold_reason = f'{issue.operator_note[:80]} - {hold_reason}'

        product.is_on_hold = True
        product.hold_reason = hold_reason
        product.hold_source = 'wms_picking'
        product.hold_created_at = datetime.utcnow()

        existing = StockCD.query.filter_by(
            as_of_date=latest_cd_date,
            product_id=product.id,
            quality_status='PROBLEM'
        ).first()
        if existing:
            existing.quantity += issue.missing_qty
            existing.problem_reason = hold_reason
        else:
            db.session.add(StockCD(
                as_of_date=latest_cd_date,
                product_id=product.id,
                quantity=issue.missing_qty,
                quality_status='PROBLEM',
                problem_reason=hold_reason
            ))

        db.session.add(InventoryEvent(
            event_type='PLANNER_INCIDENT_TO_HOLD',
            event_date=date.today(),
            product_id=product.id,
            store_id=None,
            qty_delta=0,
            ref_type='wms_picking_issue',
            ref_id=str(issue.id),
            note=hold_reason,
            created_by_user_id=current_user.id,
        ))
        db.session.add(ProductHold(
            product_id=product.id,
            is_active=True,
            reason='WMS_PICKING_ISSUE',
            observation=f'{issue.reason_code}: {issue.operator_note or ""} (Wave #{issue.wave_id})',
            created_by_user_id=current_user.id,
        ))
        exceptions_count += 1

    if exceptions_count:
        logger.info(f"[INVENTORY] Planner close folio={plan.folio}: {exceptions_count} WMS issues → ProductHold")

    no_exceptions = request.form.get('no_exceptions') == '1'
    exceptions_file = request.files.get('exceptions_file')
    manual_count = 0

    if not no_exceptions and exceptions_file and exceptions_file.filename:
        try:
            from werkzeug.utils import secure_filename as wz_secure_filename

            exceptions_file.seek(0, 2)
            file_size = exceptions_file.tell()
            exceptions_file.seek(0)
            if file_size > 5 * 1024 * 1024:
                flash('El archivo es demasiado grande. Máximo 5MB.', 'danger')
                return redirect(url_for('planner.planner'))

            filename = exceptions_file.filename.lower()
            if filename.endswith('.xlsx') or filename.endswith('.xls'):
                df = pd.read_excel(exceptions_file)
            elif filename.endswith('.csv'):
                df = pd.read_csv(exceptions_file)
            else:
                flash('Formato de archivo no válido. Use Excel (.xlsx) o CSV', 'danger')
                return redirect(url_for('planner.planner'))

            df.columns = [c.strip().lower() for c in df.columns]
            if 'sku' not in df.columns or 'quantity' not in df.columns:
                flash('El archivo debe contener columnas: sku, quantity', 'danger')
                return redirect(url_for('planner.planner'))

            has_observation_col = 'observation' in df.columns or 'observacion' in df.columns or 'reason' in df.columns
            obs_col = 'observation' if 'observation' in df.columns else ('observacion' if 'observacion' in df.columns else 'reason')

            for _, row in df.iterrows():
                sku = str(row['sku']).strip()
                try:
                    qty = int(row['quantity'])
                except (ValueError, TypeError):
                    continue
                if qty <= 0:
                    continue

                hold_reason = f'Cierre folio {plan.folio}'
                if has_observation_col and pd.notna(row.get(obs_col)):
                    obs_text = str(row[obs_col]).strip()
                    if obs_text:
                        hold_reason = f'{obs_text} (Folio {plan.folio})'

                product = Product.query.filter_by(sku=sku).first()
                if not product:
                    prod_name = str(row.get('product_name', sku)).strip() if 'product_name' in df.columns else sku
                    product = Product(sku=sku, name=prod_name, category=None, eligible_for_distribution=False)
                    db.session.add(product)
                    db.session.flush()

                product.is_on_hold = True
                product.hold_reason = hold_reason
                product.hold_source = 'fastplanner'
                product.hold_created_at = datetime.utcnow()

                existing = StockCD.query.filter_by(
                    as_of_date=latest_cd_date,
                    product_id=product.id,
                    quality_status='PROBLEM'
                ).first()

                if existing:
                    existing.quantity += qty
                    existing.problem_reason = hold_reason
                else:
                    new_stock = StockCD(
                        as_of_date=latest_cd_date,
                        product_id=product.id,
                        quantity=qty,
                        quality_status='PROBLEM',
                        problem_reason=hold_reason
                    )
                    db.session.add(new_stock)

                incident_obs = ''
                if has_observation_col and pd.notna(row.get(obs_col)):
                    incident_obs = str(row[obs_col]).strip()

                db.session.add(InventoryEvent(
                    event_type='PLANNER_INCIDENT_TO_HOLD',
                    event_date=date.today(),
                    product_id=product.id,
                    store_id=None,
                    qty_delta=0,
                    ref_type='planner_close',
                    ref_id=str(plan.id),
                    note=hold_reason,
                    created_by_user_id=current_user.id,
                ))

                db.session.add(ProductHold(
                    product_id=product.id,
                    is_active=True,
                    reason='PLANNER_INCIDENT',
                    observation=incident_obs if incident_obs else hold_reason,
                    created_by_user_id=current_user.id,
                ))

                exceptions_count += 1

            from flask import current_app
            upload_dir = os.path.join(current_app.instance_path, 'uploads', 'planner_exceptions')
            os.makedirs(upload_dir, exist_ok=True)
            timestamp = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
            orig_filename = wz_secure_filename(exceptions_file.filename) or 'exceptions.xlsx'
            safe_filename = f'{plan.folio}_{timestamp}_{orig_filename}'
            file_path = os.path.join(upload_dir, safe_filename)
            exceptions_file.seek(0)
            exceptions_file.save(file_path)
            exceptions_file_name = safe_filename

        except Exception as e:
            flash(f'Error al procesar archivo de excepciones: {str(e)}', 'danger')
            return redirect(url_for('planner.planner'))

    plan.status = 'CLOSED'
    plan.closed_at = datetime.utcnow()
    plan.closed_by_user_id = current_user.id
    plan.exceptions_count = exceptions_count
    plan.exceptions_file_name = exceptions_file_name
    plan.store_transfer_run_id = transfer_run.id

    comment = f'Plan cerrado por {current_user.username}'
    comment += f' — Envío a tiendas generado (TransferRun #{transfer_run.id}, {transfer_run.total_units} uds)'
    if exceptions_count > 0:
        comment += f' con {exceptions_count} excepciones (stock problema + hold)'
    elif no_exceptions:
        comment += ' sin excepciones'

    log = PlanActivityLog(
        plan_id=plan.id,
        action='CLOSED',
        user_id=current_user.id,
        comment=comment
    )
    db.session.add(log)
    db.session.commit()

    if exceptions_count > 0:
        logger.info(f"[INVENTORY] Planner close folio={plan.folio}: {exceptions_count} PLANNER_INCIDENT_TO_HOLD events + ProductHold entries")

    logger.info(f"[PLANNER] folio={plan.folio} CLOSED — transfer_run={transfer_run.id} "
                f"units={transfer_run.total_units} lines={transfer_run.total_lines}")

    msg = (
        f'Folio {plan.folio} cerrado. '
        f'Stock de tiendas actualizado correctamente '
        f'({transfer_run.total_lines} líneas, {transfer_run.total_units} unidades enviadas).'
    )
    if exceptions_count > 0:
        msg += f' {exceptions_count} excepción(es) procesadas como stock problema.'
    flash(msg, 'success')
    return redirect(url_for('planner.planner'))


@bp.route('/planner/<int:plan_id>/notes', methods=['POST'])
@login_required
@require_permission('planner:operate')
def planner_notes(plan_id):
    """Update warehouse notes for a plan."""
    plan = DistributionPlan.query.get_or_404(plan_id)

    notes = request.form.get('notes_warehouse', '').strip()
    plan.notes_warehouse = notes

    log = PlanActivityLog(
        plan_id=plan.id,
        action='NOTES_UPDATED',
        user_id=current_user.id,
        comment='Notas de almacén actualizadas'
    )
    db.session.add(log)
    db.session.commit()

    flash('Notas actualizadas', 'success')
    return redirect(url_for('planner.planner_detail', plan_id=plan_id))


@bp.route('/planner/<int:plan_id>/export_picking')
@login_required
@require_permission('planner:view')
def planner_export_picking(plan_id):
    """Export picking list to Excel."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

    plan = DistributionPlan.query.get_or_404(plan_id)
    lines = plan.lines.join(Product).outerjoin(Store, DistributionPlanLine.store_id == Store.id).order_by(Product.sku, Store.name).all()

    wb = Workbook()
    ws = wb.active
    ws.title = 'Picking List'

    header_fill = PatternFill(start_color='1E3A5F', end_color='1E3A5F', fill_type='solid')
    header_font = Font(bold=True, color='FFFFFF')
    thin_border = Border(
        left=Side(style='thin'),
        right=Side(style='thin'),
        top=Side(style='thin'),
        bottom=Side(style='thin')
    )

    headers = ['SKU', 'Producto', 'Tienda', 'Cantidad', 'Notas']
    for col, header in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=header)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')
        cell.border = thin_border

    logger.debug(f'[PLAN] export using qty_final plan_id={plan.id} folio={plan.folio} lines={len(lines)}')
    for row_idx, line in enumerate(lines, 2):
        ws.cell(row=row_idx, column=1, value=line.product.sku).border = thin_border
        ws.cell(row=row_idx, column=2, value=line.product.name).border = thin_border
        ws.cell(row=row_idx, column=3, value=line.store.name if line.store else '— (CD)').border = thin_border
        ws.cell(row=row_idx, column=4, value=line.effective_qty()).border = thin_border
        ws.cell(row=row_idx, column=5, value=line.line_notes or '').border = thin_border

        ws.cell(row=row_idx, column=1).number_format = '@'

    ws.column_dimensions['A'].width = 15
    ws.column_dimensions['B'].width = 40
    ws.column_dimensions['C'].width = 25
    ws.column_dimensions['D'].width = 12
    ws.column_dimensions['E'].width = 30

    output = io.BytesIO()
    wb.save(output)
    output.seek(0)

    filename = f'picking_{plan.folio}_{date.today().isoformat()}.xlsx'

    return send_file(
        output,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=filename
    )
