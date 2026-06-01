# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Proyecto

Portal web para administración y operación de retail multi-tienda en Chile (WMS, distribución inteligente, forecast de compras, análisis de inventario). Objetivo: venderlo como SaaS a otras empresas retail.

## Comandos esenciales

```bash
# Entorno
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # luego editar SECRET_KEY

# Desarrollo
python app.py                 # levanta en http://127.0.0.1:5000
python -c "import app"        # validar sintaxis (sin levantar servidor)

# Tests
python tests/test_routes_smoke.py   # smoke test de rutas críticas

# Generar SECRET_KEY
python -c "import secrets; print(secrets.token_hex(32))"
```

El usuario demo es `admin / admin` (o `admin / adminadmin` si se cambió en pruebas). La BD es `app.db` SQLite en la raíz del proyecto; se autocrea al arrancar.

## Variables de entorno clave (.env)

| Variable | Valores | Notas |
|---|---|---|
| `SECRET_KEY` | hex de 64 chars | **Obligatorio** — la app no arranca sin ella |
| `CSRF_ENABLED` | `1` / `0` | `1` en producción siempre |
| `FLASK_DEBUG` | `1` / `0` | `0` en producción |
| `FLASK_HOST` | `127.0.0.1` / `0.0.0.0` | `0.0.0.0` solo para pruebas mobile en red local |
| `AI_ENABLED` | `1` / `0` | Integración IA (OpenAI / Ollama) |
| `MAX_UNITS_PER_STORE_EVENT` | entero | Límite por tienda por distribución (default 10; ignorado con exhaust_cd_stock) |

## Arquitectura actual

Todo el código vive en **`app.py` (~25.500 líneas)**. La Fase 2 lo refactoriza a Blueprints. Hasta entonces, la estructura lógica interna es:

```
app.py
├── Configuración e infraestructura (líneas 1–2800)
│   ├── RBAC: roles/permisos hardcodeados + tablas dinámicas Role/Permission
│   ├── Modelos SQLAlchemy (todas las tablas)
│   ├── Operational Stock Helpers (get_cd/store_operational_stock_*)
│   ├── Background Jobs (ThreadPoolExecutor, 4 workers)
│   └── Audit Trail (log_audit)
├── Motor de distribución (líneas 2800–4740)
│   ├── generate_predictions() — legacy, capa SalesWeeklyAgg como fallback
│   └── generate_predictions_from_macro() — principal, scope_skus obligatorio
├── Módulos de análisis (líneas 4740–21100)
│   ├── Dashboard / Dashboard Categorías
│   ├── Forecast Compra V2 + batch + categorías
│   ├── Alerts (compute_alerts, caché 45 s)
│   ├── Slow Stock (SLOW_STOCK_PARAMS)
│   ├── Store Health Index (STORE_HEALTH_WEIGHTS)
│   ├── Rebalanceo (store-to-store)
│   └── AI Copilot (ai_providers.py)
├── FastPlanner + WMS (líneas 21100–25500)
│   ├── FastPlanner Kanban (APPROVED→IN_PROGRESS→PACKED→DISPATCHED→CLOSED)
│   ├── Pick Waves / Picking mobile
│   ├── Cycle Counts, Replenishment, Receiving, Packing
│   └── _ensure_wms_defaults() — migración de esquema al arrancar
└── Admin / Auth / Audit (dispersos)
```

El único archivo Python extra es **`ai_providers.py`** (adaptadores Ollama/OpenAI).

## Patrones y convenciones críticas

### Dos capas de ventas
- **`SalesWeeklyAgg`** — capa macro: ventas semanales agregadas por SKU-tienda-semana. Es la fuente principal del motor de distribución, slow stock, alertas y forecast. Se carga via `/sales_macro_upload`.
- **`DistributionRecord`** — capa granular legacy: registros individuales de venta. Solo se usa como fallback cuando no hay datos macro. Se carga via `/upload`.

### Stock operacional (ledger)
El stock real no es `StockCD.quantity` directamente. Se computa como:
```
stock_operacional = baseline (StockSnapshot / StockCD) + sum(InventoryEvent.qty_delta)
```
Siempre usar `get_cd_operational_stock()` / `get_store_operational_stock()` / sus variantes `_bulk`. **Nunca** leer `StockCD.quantity` directamente para lógica de distribución.

### SKU normalization
Usar siempre `normalize_sku(value)` — preserva ceros a la izquierda, convierte notación científica de Excel, elimina `.0` flotantes.

### Run workflow
`Run.status` sigue el ciclo: `DRAFT` → `PENDING_APPROVAL` → `APPROVED` → `REJECTED/CANCELED/completed`.  
Nota: `'completed'` está en minúscula por razones históricas (hay datos en BD). No normalizar sin migración.

### Background jobs
Los uploads pesados (ventas, stock CD) corren en `ThreadPoolExecutor`. El job usa `get_isolated_session()` (sesión SQLAlchemy separada del request) para evitar conflictos de hilo. Seguir el patrón `create_and_run_job(job_type, task_func, payload)`.

### Seguridad (Fase 1 completada)
- CSRF activo (`CSRF_ENABLED=1`) — todos los POST tienen `{{ csrf_token() }}` en templates y `X-CSRFToken` en fetch/AJAX (via `loader.js`).
- RBAC dual: roles estáticos hardcodeados (`ROLE_PERMISSIONS`) + tablas dinámicas `Role/Permission/RolePermission`. Usar siempre `@require_permission('modulo:accion')`.

### Distribución — safety limits
- `TOTAL_UNITS_KILL_SWITCH = 50000` — aborta si el total supera esto (protección global).
- `MAX_UNITS_PER_STORE_EVENT = 10` por defecto. Se eleva a `999999` con `exhaust_cd_stock=True` ("no dejar saldos").
- El safety cap + redistribute solo aplica cuando `exhaust_cd_stock=False`.

### Schema migration al arrancar
`_ensure_wms_defaults()` corre en cada startup y aplica columnas `ALTER TABLE` faltantes (compatibilidad hacia adelante). No usar herramientas de migración externas (Alembic) todavía.

## Restricciones operativas

- **No romper URLs**: las rutas existentes deben mantenerse estables.
- **No tocar lógica de negocio** (forecast, distribución, WMS) sin confirmación explícita.
- **No commits automáticos**: el usuario revisa el diff y decide.
- **No Co-Authored-By** en commits: el historial es solo del autor.
- **No cambiar schema de BD** sin proponer migración revisada.
- **No refactorizar masivamente** fuera del scope acordado para cada fase.
- **No tocar** la carpeta `Excel tipo/`.
- Después de cada cambio en `app.py`: validar con `python -c "import app"`.
- Strings de UI siempre en **español**.

## Fase 2 — Refactor a Blueprints (en curso)

El objetivo es descomponer `app.py` en blueprints Flask manteniendo todas las URLs estables. Plan incremental (cada paso es independientemente verificable):

| Orden | Blueprint | Módulo principal | Dependencias |
|---|---|---|---|
| 1 | `models` | Todos los modelos SQLAlchemy | Ninguna |
| 2 | `utils` | normalize_sku, log_audit, Pagination, get_*_operational_stock, background jobs | `models` |
| 3 | `auth` | login, logout, RBAC decorators | `models`, `utils` |
| 4 | `admin` | users, roles, diagnostics | `models`, `utils`, `auth` |
| 5 | `audit` | /audit | `models`, `utils` |
| 6 | `uploads` | /upload, /stock, /stock_cd, /sales_macro_upload | `models`, `utils` |
| 7 | `dashboard` | /dashboard, /dashboard_category | `models`, `utils` |
| 8 | `forecast` | /purchase_forecast_v2, /api/forecast_v2, batch, export | `models`, `utils` |
| 9 | `distribution` | generate_predictions_*, /upload POST, /runs, /run/<id>, review flow | `models`, `utils`, `forecast` |
| 10 | `rebalancing` | /rebalancing, manual transfers | `models`, `utils` |
| 11 | `inventory` | /slow_stock, /store_health, /alerts, /stock_query | `models`, `utils` |
| 12 | `planner` | /planner, FastPlanner Kanban | `models`, `utils`, `distribution` |
| 13 | `wms` | /wms/*, mobile, waves, cycle counts, replenishment, receiving, packing | `models`, `utils`, `planner` |

Estructura de destino:
```
fastdso/
├── __init__.py          # create_app() factory
├── models.py            # todos los modelos SQLAlchemy + db = SQLAlchemy()
├── utils/
│   ├── __init__.py
│   ├── sku.py           # normalize_sku
│   ├── audit.py         # log_audit
│   ├── pagination.py    # Pagination, paginate_list
│   ├── stock.py         # get_*_operational_stock_*
│   └── jobs.py          # background job infrastructure
├── blueprints/
│   ├── auth.py
│   ├── admin.py
│   ├── audit.py
│   ├── uploads.py
│   ├── dashboard.py
│   ├── forecast.py
│   ├── distribution.py  # engine + runs + review flow
│   ├── rebalancing.py
│   ├── inventory.py     # slow_stock + store_health + alerts + stock_query
│   ├── planner.py
│   └── wms/
│       ├── __init__.py
│       ├── core.py      # inventory, moves, waves
│       ├── picking.py   # pick waves, mobile picking
│       ├── operations.py # cycle counts, replenishment, receiving, packing
│       └── mobile.py    # /wms/mobile/* routes
├── ai_providers.py      # sin cambios
└── app.py               # punto de entrada: from fastdso import create_app
```

## Pendientes técnicos conocidos

- `RUN_WORKFLOW_STATUSES`: el status `'completed'` está en minúscula — requiere migración de BD antes de normalizar a `'COMPLETED'`.
- `Store Health` y `generate_predictions` sin caché de resultado — costosos con catálogos grandes.
- Migración SQLite → PostgreSQL prevista para producción (objetivo mediano plazo).
