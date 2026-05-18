# Contexto del proyecto FastDSO

Portal web para administración y operación de retail multi-tienda en Chile.
Incluye WMS, análisis de ventas, distribución, forecast y herramientas operativas.
Objetivo a mediano plazo: venderlo a otras empresas retail.

## Stack
- Flask + SQLAlchemy + Flask-Login
- SQLite (objetivo: migrar a PostgreSQL más adelante)
- Templates Jinja en /templates
- Toda la lógica en app.py (~25.000 líneas, a refactorizar a Blueprints en fase 2)
- Historial de desarrollo: prompts en GPT → cambios en Replit → sync via git

## Estado actual
Fase 1 de hardening de seguridad. Trabajamos en rama hardening/fase-1-seguridad.

## Convenciones
- Strings de UI siempre en español.
- No romper rutas existentes (las URLs deben quedar estables).
- Antes de tocar lógica de negocio (forecast, distribución, WMS), confirmar.
- Después de cada cambio: validar sintaxis con `python -c "import app"`.
- Commits: NUNCA agregar líneas Co-Authored-By. El historial git es solo del autor.

## Cosas que NO hacer sin preguntar
- Borrar usuarios, registros o datos.
- Cambiar schema de la BD sin proponer una migración revisada por mí.
- Tocar lógica de forecast, distribución o WMS sin OK explícito.
- Hacer commits automáticos: yo reviso el diff y decido cuándo commitear.
- Refactorizar archivo o mover funciones masivamente en esta fase (es solo seguridad).

## Cómo trabajar conmigo
- Antes de editar, muéstrame qué líneas y archivos vas a tocar.
- Espera mi OK explícito antes de aplicar cambios grandes.
- Cambios pequeños y aislados (1-2 líneas, fix obvio): aplica directo.
- Si encuentras algo raro fuera del scope actual, anótalo pero no lo arregles.

## Comandos útiles
- Levantar la app: `python app.py`
- Verificar imports: `python -c "import app"`
- Ver diff actual: `git diff`
- Ver estado: `git status`

## Bugs preexistentes pendientes (no relacionados a seguridad)

- compute_slow_stock_analysis (app.py línea 19178): usa la variable `today` sin definirla en el scope de la función. Provoca NameError al submitear el form de /slow_stock. Detectado durante pruebas manuales de Sub-sesión 2C. Fix probable: agregar `today = date.today()` al inicio de la función. Pendiente para sesión de bug fixes.
