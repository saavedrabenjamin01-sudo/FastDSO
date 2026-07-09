"""
Blueprint AI Copilot de FastDSO.

Rutas:
  POST /ai/run/<run_id>/generate       — genera insight para una corrida
  GET  /ai/run/<run_id>/view           — devuelve insight guardado
  GET  /ai/run/latest_params           — parámetros sugeridos del último insight
  GET  /ai/status/<run_id>             — chip de estado (nivel severidad)
  POST /ai/analyze_run/<run_id>        — alias de /generate
  GET  /ai/run/<run_id>/latest         — alias de /view
  GET  /ai/latest_params/<run_id>      — parámetros sugeridos de una corrida
  GET  /ai/global_status               — estado global AI + último insight
  GET  /ai/test                        — test de conexión Ollama
  POST /ai/preview                     — preview de prompt libre (Ollama)
"""
import json
import os
from collections import defaultdict

from flask import Blueprint, jsonify, request
from flask_login import login_required

from ai_providers import ollama_generate, get_provider_info, OLLAMA_MODEL, OLLAMA_BASE_URL
from extensions import db
from models import AiRunInsight, ForecastResult, Prediction, Product, Run, Store
from utils import get_cd_stock_map, get_store_operational_stock_bulk, require_permission

AI_ENABLED  = os.environ.get('AI_ENABLED', 'false').lower() in ('1', 'true', 'yes')
AI_PROVIDER = os.environ.get('AI_PROVIDER', 'openai').lower()
AI_MODEL    = os.environ.get('AI_MODEL', 'gpt-4o-mini')

bp = Blueprint('ai', __name__)

# ---------------------------------------------------------------------------
# Prompts y schema
# ---------------------------------------------------------------------------

_AI_JSON_SCHEMA_DOC = """{
  "executive_summary": {"title": "string", "bullets": ["string (3-6, con números)"]},
  "health": {"data_quality": "high|medium|low", "confidence": "high|medium|low", "notes": ["string"]},
  "anomalies": [{"code": "CAP_HIT|STOCK_COVERS_BLOCK|ZERO_ALLOC_WITH_BREAK|COLD_START_HIGH|OVERSTOCK|NO_MOVE|...", "severity": "high|medium|low", "what": "string", "evidence": ["string con números del snapshot"], "impact": "string"}],
  "actions": [{"title": "string", "why": "string", "how": ["string (2-5 pasos FastDSO)"], "scope": {"skus": ["sku"], "stores": ["store"]}, "cta": {"label": "string", "route": "/forecast?sku=XXX o /stock/slow?sku=XXX"}, "priority": "P0|P1|P2"}],
  "suggested_parameters": [{"name": "target_woc|min_fill|horizon_weeks|top_n|...", "value": "string|number", "reason": "string"}],
  "quick_stats": {"total_units": 0, "distinct_skus": 0, "distinct_stores": 0, "capped_rows": 0, "max_row_qty": 0}
}"""

_AI_SYSTEM_PROMPT = (
    "Eres FastDSO Copilot, analista experto en distribución y planificación retail en Chile. "
    "Responde SOLO con JSON válido. Sin markdown. Sin texto extra fuera del JSON.\n"
    "REGLAS:\n"
    "- Sé específico y cuantifica. Cada anomalía DEBE citar métricas del snapshot de entrada.\n"
    "- Usa conceptos FastDSO: quiebre proyectado, sobrestock, WOC, caps, cold start, tiendas elegibles, sin movimiento.\n"
    "- Acciones deben ser operacionales FastDSO: Forecast SKU, Stock Lento, Alertas, Redistribución.\n"
    "- Max 1200 chars en executive_summary, max 8 anomalías, max 10 acciones.\n"
    "- Todo en español.\n"
    "- NO inventes datos que no estén en el snapshot.\n\n"
    "Esquema JSON requerido (claves exactas):\n" + _AI_JSON_SCHEMA_DOC
)


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _get_openai_client():
    from openai import OpenAI
    api_key  = os.environ.get('AI_INTEGRATIONS_OPENAI_API_KEY')
    base_url = os.environ.get('AI_INTEGRATIONS_OPENAI_BASE_URL')
    if not api_key or not base_url:
        return None
    return OpenAI(api_key=api_key, base_url=base_url)


def build_ai_snapshot_slim(run_id):
    run = Run.query.filter_by(run_id=run_id).first()
    if not run:
        return None

    snap = {
        'run_id':     run.run_id[:12],
        'folio':      (run.folio or '')[:30],
        'created_at': run.created_at.strftime('%Y-%m-%d %H:%M') if run.created_at else '',
        'run_type':   run.run_type or '',
        'mode':       run.mode or '',
        'categoria':  (run.categoria or '')[:30],
    }

    if run.run_type == 'distribution':
        rows = (
            db.session.query(
                Prediction.quantity,
                Prediction.product_id,
                Product.sku,
                Product.name.label('product_name'),
                Product.category.label('category'),
                Store.name.label('store_name'),
                Prediction.debug_json,
            )
            .join(Product, Prediction.product_id == Product.id)
            .join(Store,   Prediction.store_id   == Store.id)
            .filter(Prediction.run_id == run_id)
            .all()
        )

        if not rows:
            snap['kpis']    = {'total_rows': 0, 'total_units': 0, 'distinct_skus': 0, 'distinct_stores': 0}
            snap['message'] = 'Sin predicciones en esta corrida.'
            return snap

        total_units   = sum(r.quantity for r in rows)
        zero_rows     = sum(1 for r in rows if r.quantity == 0)
        max_row_qty   = max(r.quantity for r in rows)
        skus_set      = set()
        stores_set    = set()
        sku_agg       = defaultdict(lambda: {'qty': 0, 'name': '', 'cat': '', 'pid': None})
        store_agg     = defaultdict(int)
        reason_counts = defaultdict(int)
        cold_start_skus = []
        capped_rows   = 0

        for r in rows:
            skus_set.add(r.sku)
            stores_set.add(r.store_name)
            sku_agg[r.sku]['qty']  += r.quantity
            sku_agg[r.sku]['name']  = (r.product_name or '')[:40]
            sku_agg[r.sku]['cat']   = (r.category or '')[:20]
            if sku_agg[r.sku]['pid'] is None:
                sku_agg[r.sku]['pid'] = r.product_id
            store_agg[r.store_name] += r.quantity

            rc = ''
            if r.debug_json:
                try:
                    dbg = json.loads(r.debug_json)
                    rc  = dbg.get('reason_code') or dbg.get('reason') or ''
                    if rc:
                        reason_counts[rc] += 1
                    if dbg.get('capped'):
                        capped_rows += 1
                except Exception:
                    pass

            if 'COLD_START' in rc.upper() and len(cold_start_skus) < 10:
                cold_start_skus.append({'sku': r.sku, 'cat': (r.category or '')[:20]})

        snap['kpis'] = {
            'total_rows':            len(rows),
            'total_units':           total_units,
            'distinct_skus':         len(skus_set),
            'distinct_stores':       len(stores_set),
            'pct_zero_suggestions':  round(zero_rows / max(len(rows), 1) * 100, 1),
            'capped_rows':           capped_rows,
            'max_row_qty':           max_row_qty,
        }

        top_reasons = sorted(reason_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        snap['top_reasons'] = [{'code': c, 'count': n} for c, n in top_reasons]

        top_skus = sorted(sku_agg.items(), key=lambda x: x[1]['qty'], reverse=True)[:15]
        snap['top_skus'] = [
            {'sku': s, 'name': d['name'], 'cat': d['cat'], 'qty': d['qty']}
            for s, d in top_skus
        ]

        top_stores = sorted(store_agg.items(), key=lambda x: x[1], reverse=True)[:10]
        snap['top_stores'] = [{'store': s, 'qty': q} for s, q in top_stores]

        if cold_start_skus:
            seen = set()
            unique_cs = []
            for cs in cold_start_skus:
                if cs['sku'] not in seen:
                    seen.add(cs['sku'])
                    unique_cs.append(cs)
            snap['cold_start_skus'] = unique_cs[:10]

        try:
            cd_stock     = get_cd_stock_map()
            product_ids  = [d['pid'] for s, d in sku_agg.items() if d['pid']]
            store_stock_bulk = get_store_operational_stock_bulk(product_ids=product_ids[:200])

            break_risk          = []
            overstock_candidates = []
            no_move_candidates  = []

            for sku, d in sku_agg.items():
                pid = d['pid']
                if not pid:
                    continue
                cd_qty       = cd_stock.get(pid, 0)
                total_demand = d['qty']

                if total_demand > 0 and cd_qty < total_demand * 0.5:
                    break_risk.append({'sku': sku, 'name': d['name'][:30], 'cd_stock': cd_qty, 'demand': total_demand})
                elif cd_qty > total_demand * 4 and cd_qty > 20:
                    overstock_candidates.append({'sku': sku, 'name': d['name'][:30], 'cd_stock': cd_qty, 'demand': total_demand})
                elif total_demand == 0 and cd_qty > 0:
                    no_move_candidates.append({'sku': sku, 'name': d['name'][:30], 'cd_stock': cd_qty})

            if break_risk:
                break_risk.sort(key=lambda x: x['demand'] - x['cd_stock'], reverse=True)
                snap['break_risk_skus'] = break_risk[:10]
            if overstock_candidates:
                overstock_candidates.sort(key=lambda x: x['cd_stock'], reverse=True)
                snap['overstock_skus'] = overstock_candidates[:10]
            if no_move_candidates:
                no_move_candidates.sort(key=lambda x: x['cd_stock'], reverse=True)
                snap['no_move_skus'] = no_move_candidates[:10]
        except Exception as e:
            snap['_enrichment_error'] = str(e)[:100]

    elif run.run_type == 'forecast_v2':
        rows = (
            db.session.query(
                ForecastResult.sku,
                ForecastResult.name,
                ForecastResult.suggested,
                ForecastResult.reason_code,
            )
            .filter(ForecastResult.run_id == run_id)
            .order_by(ForecastResult.suggested.desc())
            .limit(100)
            .all()
        )
        snap['kpis'] = {
            'total_rows':    len(rows),
            'total_units':   sum(r.suggested for r in rows),
            'distinct_skus': len(set(r.sku for r in rows)),
        }
        snap['top_skus'] = [
            {'sku': r.sku, 'name': (r.name or '')[:40], 'qty': r.suggested, 'reason': (r.reason_code or '')[:20]}
            for r in rows[:15]
        ]

    payload_chars = len(json.dumps(snap, ensure_ascii=False, default=str))
    print(f"[AI] slim snapshot chars={payload_chars}, run_id={run_id[:12]}, rows={snap.get('kpis', {}).get('total_rows', '?')}")
    return snap


def _extract_json_from_text(raw_text):
    clean = raw_text.strip()
    if clean.startswith('```'):
        lines = [l for l in clean.split('\n') if not l.strip().startswith('```')]
        clean = '\n'.join(lines).strip()

    try:
        return json.loads(clean), None
    except json.JSONDecodeError:
        pass

    start = clean.find('{')
    end   = clean.rfind('}')
    if start >= 0 and end > start:
        try:
            return json.loads(clean[start:end+1]), None
        except json.JSONDecodeError as e:
            return None, f'JSON inválido: {str(e)}'

    return None, 'No se encontró JSON en la respuesta'


def _normalize_ai_output(parsed):
    es = parsed.get('executive_summary')
    if not es or not isinstance(es, dict):
        title   = parsed.get('title', 'Análisis de corrida')
        bullets = parsed.get('bullets', [])
        if not bullets and parsed.get('summary'):
            s = parsed['summary']
            if isinstance(s, str):
                bullets = [b.strip().lstrip('- ') for b in s.split('\n') if b.strip()]
            elif isinstance(s, list):
                bullets = s
        es = {'title': str(title), 'bullets': bullets[:6] if isinstance(bullets, list) else []}

    health = parsed.get('health')
    if not health or not isinstance(health, dict):
        health = {'data_quality': 'medium', 'confidence': 'medium', 'notes': []}
    for k in ('data_quality', 'confidence'):
        if health.get(k) not in ('high', 'medium', 'low'):
            health[k] = 'medium'
    if not isinstance(health.get('notes'), list):
        health['notes'] = []

    raw_anomalies = parsed.get('anomalies', parsed.get('issues', []))
    if not isinstance(raw_anomalies, list):
        raw_anomalies = []
    anomalies = []
    for a in raw_anomalies[:8]:
        if isinstance(a, str):
            anomalies.append({'code': '', 'severity': 'low', 'what': a, 'evidence': [], 'impact': ''})
        elif isinstance(a, dict):
            ev = a.get('evidence', [])
            if isinstance(ev, str):
                ev = [ev]
            elif not isinstance(ev, list):
                ev = []
            anomalies.append({
                'code':     str(a.get('code', '')),
                'severity': a.get('severity', 'low') if a.get('severity') in ('high', 'medium', 'low') else 'low',
                'what':     str(a.get('what', a.get('title', ''))),
                'evidence': [str(e) for e in ev[:5]],
                'impact':   str(a.get('impact', '')),
            })

    raw_actions = parsed.get('actions', [])
    if not isinstance(raw_actions, list):
        raw_actions = []
    actions = []
    for act in raw_actions[:10]:
        if isinstance(act, str):
            actions.append({'title': act, 'why': '', 'how': [], 'scope': {'skus': [], 'stores': []}, 'cta': {'label': '', 'route': ''}, 'priority': 'P2'})
        elif isinstance(act, dict):
            how = act.get('how', [])
            if isinstance(how, str):
                how = [how]
            elif not isinstance(how, list):
                how = []
            scope = act.get('scope', {})
            if not isinstance(scope, dict):
                scope = {'skus': [], 'stores': []}
            cta = act.get('cta', {})
            if not isinstance(cta, dict):
                cta = {'label': '', 'route': ''}
            prio = act.get('priority', 'P2')
            if prio not in ('P0', 'P1', 'P2'):
                prio = 'P2'
            actions.append({
                'title': str(act.get('title', '')),
                'why':   str(act.get('why', '')),
                'how':   [str(h) for h in how[:5]],
                'scope': {
                    'skus':   [str(s) for s in (scope.get('skus') or [])[:8]],
                    'stores': [str(s) for s in (scope.get('stores') or [])[:8]],
                },
                'cta': {
                    'label':  str(cta.get('label', '')),
                    'route':  str(cta.get('route', '')),
                    'params': cta.get('params', {}),
                },
                'priority': prio,
            })

    raw_params = parsed.get('suggested_parameters', parsed.get('suggested_params', []))
    if isinstance(raw_params, dict):
        raw_params = [{'name': k, 'value': v, 'reason': ''} for k, v in raw_params.items()]
    elif not isinstance(raw_params, list):
        raw_params = []
    suggested_parameters = []
    for p in raw_params[:10]:
        if isinstance(p, dict):
            suggested_parameters.append({
                'name':   str(p.get('name', '')),
                'value':  p.get('value', ''),
                'reason': str(p.get('reason', '')),
            })

    qs = parsed.get('quick_stats', {})
    if not isinstance(qs, dict):
        qs = {}
    quick_stats = {
        'total_units':    qs.get('total_units', 0),
        'distinct_skus':  qs.get('distinct_skus', 0),
        'distinct_stores':qs.get('distinct_stores', 0),
        'capped_rows':    qs.get('capped_rows', 0),
        'max_row_qty':    qs.get('max_row_qty', 0),
    }

    return {
        'executive_summary':   es,
        'health':              health,
        'anomalies':           anomalies,
        'actions':             actions,
        'suggested_parameters':suggested_parameters,
        'quick_stats':         quick_stats,
    }


def _ai_call_openai(snapshot):
    client = _get_openai_client()
    if not client:
        return None, 'OpenAI client not configured'

    user_msg = json.dumps(snapshot, ensure_ascii=False, default=str)
    try:
        response = client.chat.completions.create(
            model=AI_MODEL,
            messages=[
                {"role": "system", "content": _AI_SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
            max_completion_tokens=4096,
        )
        content = response.choices[0].message.content or ''
        tokens  = response.usage.total_tokens if response.usage else None
        parsed  = json.loads(content)
        return {'data': _normalize_ai_output(parsed), 'tokens': tokens}, None
    except json.JSONDecodeError as e:
        return None, f'Respuesta AI no es JSON válido: {str(e)}'
    except Exception as e:
        return None, f'Error al llamar a OpenAI: {str(e)}'


def _ai_call_ollama(snapshot):
    user_msg = json.dumps(snapshot, ensure_ascii=False, default=str)
    prompt = (
        "Retorna SOLO JSON válido con el esquema indicado. "
        "Sé específico y cuantifica. "
        "Prefiere acciones FastDSO: Forecast SKU, Stock Lento, Alertas, Redistribución.\n\n"
        "Snapshot:\n" + user_msg
    )
    raw_text, error = ollama_generate(prompt, system=_AI_SYSTEM_PROMPT)
    if error:
        return None, f'Error Ollama: {error}'
    parsed, parse_error = _extract_json_from_text(raw_text)
    if parse_error:
        return None, f'Ollama: {parse_error}'
    return {'data': _normalize_ai_output(parsed), 'tokens': None}, None


def ai_call(snapshot):
    if AI_PROVIDER == 'ollama':
        return _ai_call_ollama(snapshot)
    return _ai_call_openai(snapshot)


def get_latest_ai_params(run_id=None):
    if run_id:
        insight = AiRunInsight.query.filter_by(run_id=run_id, status='ok').first()
    else:
        insight = (AiRunInsight.query
                   .filter_by(status='ok')
                   .order_by(AiRunInsight.created_at.desc())
                   .first())
    if not insight or not insight.suggested_params_json:
        return None
    try:
        return json.loads(insight.suggested_params_json)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

@bp.route('/ai/run/<run_id>/generate', methods=['POST'])
@login_required
@require_permission('runs:view')
def ai_generate_insight(run_id):
    if not AI_ENABLED:
        return jsonify({'error': 'AI está deshabilitado. Configure AI_ENABLED=true.'}), 400

    run = Run.query.filter_by(run_id=run_id).first()
    if not run:
        return jsonify({'error': 'Corrida no encontrada.'}), 404

    snapshot = build_ai_snapshot_slim(run_id)
    if not snapshot:
        return jsonify({'error': 'No se pudo construir el snapshot de datos.'}), 400

    result, error = ai_call(snapshot)

    if result and 'data' in result:
        snap_kpis = snapshot.get('kpis', {})
        qs = result['data'].get('quick_stats', {})
        for key in ('total_units', 'distinct_skus', 'distinct_stores', 'capped_rows', 'max_row_qty'):
            if not qs.get(key) and snap_kpis.get(key):
                qs[key] = snap_kpis.get(key, 0)
        result['data']['quick_stats'] = qs

    existing = AiRunInsight.query.filter_by(run_id=run_id).first()
    if not existing:
        existing = AiRunInsight(run_id=run_id)
        db.session.add(existing)

    from datetime import datetime
    existing.created_at = datetime.utcnow()
    existing.model_version = (
        f'ollama ({OLLAMA_MODEL})' if AI_PROVIDER == 'ollama'
        else f'gpt-v1-cross ({AI_MODEL})'
    )

    if error:
        existing.status   = 'failed'
        existing.error_msg = error
        existing.insights_md = existing.anomalies_json = existing.suggested_params_json = None
        existing.tokens_used = None
        db.session.commit()
        return jsonify({'error': error}), 500

    data = result['data']
    existing.status       = 'ok'
    existing.error_msg    = None
    existing.insights_md  = json.dumps(data.get('executive_summary', {}), ensure_ascii=False)
    existing.anomalies_json = json.dumps({
        'anomalies':          data.get('anomalies', []),
        'actions':            data.get('actions', []),
        'health':             data.get('health', {}),
        'quick_stats':        data.get('quick_stats', {}),
        'suggested_parameters': data.get('suggested_parameters', []),
    }, ensure_ascii=False)
    existing.suggested_params_json = json.dumps(data.get('suggested_parameters', []), ensure_ascii=False)
    existing.tokens_used  = result.get('tokens')
    db.session.commit()

    return jsonify({'success': True, 'run_id': run_id})


@bp.route('/ai/run/<run_id>/view', methods=['GET'])
@login_required
@require_permission('runs:view')
def ai_view_insight(run_id):
    insight = AiRunInsight.query.filter_by(run_id=run_id).first()
    if not insight:
        return jsonify({'found': False})

    executive_summary = {}
    if insight.insights_md:
        try:
            es = json.loads(insight.insights_md)
            executive_summary = es if isinstance(es, dict) and 'title' in es \
                else {'title': 'Análisis', 'bullets': [insight.insights_md[:500]]}
        except (json.JSONDecodeError, TypeError):
            executive_summary = {'title': 'Análisis', 'bullets': [insight.insights_md[:500]]}

    anomalies = actions = []
    health = quick_stats = {}
    suggested_parameters = []

    if insight.anomalies_json:
        try:
            parsed = json.loads(insight.anomalies_json)
            if isinstance(parsed, dict):
                anomalies             = parsed.get('anomalies', [])
                actions               = parsed.get('actions', [])
                health                = parsed.get('health', {})
                quick_stats           = parsed.get('quick_stats', {})
                suggested_parameters  = parsed.get('suggested_parameters', [])
            elif isinstance(parsed, list):
                anomalies = parsed
        except Exception:
            pass

    if not suggested_parameters and insight.suggested_params_json:
        try:
            sp = json.loads(insight.suggested_params_json)
            if isinstance(sp, list):
                suggested_parameters = sp
            elif isinstance(sp, dict):
                suggested_parameters = [{'name': k, 'value': v, 'reason': ''} for k, v in sp.items()]
        except Exception:
            pass

    return jsonify({
        'found':               True,
        'status':              insight.status,
        'error_msg':           insight.error_msg,
        'executive_summary':   executive_summary,
        'anomalies':           anomalies,
        'actions':             actions,
        'health':              health,
        'quick_stats':         quick_stats,
        'suggested_parameters':suggested_parameters,
        'model_version':       insight.model_version or '',
        'tokens_used':         insight.tokens_used,
        'created_at':          insight.created_at.strftime('%Y-%m-%d %H:%M') if insight.created_at else '',
    })


@bp.route('/ai/run/latest_params', methods=['GET'])
@login_required
@require_permission('runs:view')
def ai_latest_params():
    insight = (AiRunInsight.query
               .filter_by(status='ok')
               .order_by(AiRunInsight.created_at.desc())
               .first())
    if not insight or not insight.suggested_params_json:
        return jsonify({'found': False})
    try:
        params = json.loads(insight.suggested_params_json)
    except Exception:
        return jsonify({'found': False})
    return jsonify({'found': True, 'suggested_params': params, 'run_id': insight.run_id})


@bp.route('/ai/status/<run_id>', methods=['GET'])
@login_required
def ai_status_chip(run_id):
    insight = AiRunInsight.query.filter_by(run_id=run_id).first()
    if not insight or insight.status != 'ok':
        return jsonify({'has_insight': False})

    anomalies = []
    if insight.anomalies_json:
        try:
            parsed = json.loads(insight.anomalies_json)
            anomalies = parsed.get('anomalies', []) if isinstance(parsed, dict) else parsed
        except Exception:
            pass

    severities = [a.get('severity', 'low') for a in anomalies if isinstance(a, dict)]
    if 'high' in severities:
        level = 'high'
    elif 'medium' in severities or 'med' in severities:
        level = 'medium'
    else:
        level = 'low'

    return jsonify({'has_insight': True, 'level': level, 'count': len(anomalies)})


@bp.route('/ai/analyze_run/<run_id>', methods=['POST'])
@login_required
@require_permission('runs:view')
def ai_analyze_run(run_id):
    return ai_generate_insight(run_id)


@bp.route('/ai/run/<run_id>/latest', methods=['GET'])
@login_required
@require_permission('runs:view')
def ai_latest_insight(run_id):
    return ai_view_insight(run_id)


@bp.route('/ai/latest_params/<run_id>', methods=['GET'])
@login_required
@require_permission('runs:view')
def ai_latest_params_for_run(run_id):
    params = get_latest_ai_params(run_id)
    if not params:
        return jsonify({'found': False})
    return jsonify({'found': True, 'suggested_params': params, 'run_id': run_id})


@bp.route('/ai/global_status', methods=['GET'])
@login_required
def ai_global_status():
    latest = (AiRunInsight.query
              .filter_by(status='ok')
              .order_by(AiRunInsight.created_at.desc())
              .first())
    return jsonify({
        'ai_enabled':     AI_ENABLED,
        'has_any_insight':latest is not None,
        'latest_run_id':  latest.run_id if latest else None,
        'latest_created_at': latest.created_at.strftime('%Y-%m-%d %H:%M')
                             if latest and latest.created_at else None,
    })


@bp.route('/ai/test', methods=['GET'])
@login_required
def ai_test():
    if not AI_ENABLED:
        return jsonify({'ok': False, 'error': 'AI_DISABLED'}), 403
    if AI_PROVIDER != 'ollama':
        return jsonify({'ok': False, 'error': 'AI_PROVIDER_NOT_OLLAMA', 'current_provider': AI_PROVIDER}), 400

    result, error = ollama_generate("Responde en una línea: ¿Qué es supply chain?")
    if error:
        return jsonify({'ok': False, 'error': error}), 502

    return jsonify({'ok': True, 'provider': 'ollama', 'model': OLLAMA_MODEL, 'result': result})


@bp.route('/ai/preview', methods=['POST'])
@login_required
def ai_preview():
    if not AI_ENABLED:
        return jsonify({'ok': False, 'error': 'AI_DISABLED'}), 403
    if AI_PROVIDER != 'ollama':
        return jsonify({'ok': False, 'error': 'AI_PROVIDER_NOT_OLLAMA', 'current_provider': AI_PROVIDER}), 400

    data   = request.get_json(silent=True) or {}
    prompt = data.get('prompt', '').strip()
    if not prompt:
        return jsonify({'ok': False, 'error': 'Missing prompt'}), 400

    result, error = ollama_generate(prompt, system=data.get('system'))
    if error:
        return jsonify({'ok': False, 'error': error}), 502

    return jsonify({'ok': True, 'provider': 'ollama', 'model': OLLAMA_MODEL, 'result': result})
