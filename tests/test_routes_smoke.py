"""
Smoke tests — detectan BuildError y errores de import en rutas críticas.
No requieren usuario autenticado: las rutas protegidas devuelven redirect a login (302/200).

Ejecutar: python tests/test_routes_smoke.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app


def _run(client, routes):
    passed = failed = 0
    for route, name in routes:
        try:
            resp = client.get(route, follow_redirects=True)
            if resp.status_code in (200, 302):
                print(f"  [PASS] {name} ({route})")
                passed += 1
            else:
                print(f"  [FAIL] {name} ({route}) — HTTP {resp.status_code}")
                failed += 1
        except Exception as exc:
            print(f"  [FAIL] {name} ({route}) — {exc}")
            failed += 1
    return passed, failed


def test_routes():
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False

    with app.test_client() as client:
        total_passed = total_failed = 0

        # ── Auth blueprint ──────────────────────────────────────────────────
        print("\n[auth]")
        p, f = _run(client, [
            ('/login',  'Login page'),
            ('/logout', 'Logout redirect'),
            ('/',       'Home / landing'),
        ])
        total_passed += p; total_failed += f

        # ── Admin blueprint ─────────────────────────────────────────────────
        print("\n[admin]")
        p, f = _run(client, [
            ('/admin/users',       'Admin users'),
            ('/admin/roles',       'Admin roles'),
            ('/admin/diagnostics', 'Admin diagnostics'),
        ])
        total_passed += p; total_failed += f

        # ── Audit blueprint ─────────────────────────────────────────────────
        print("\n[audit]")
        p, f = _run(client, [
            ('/audit', 'Audit log'),
        ])
        total_passed += p; total_failed += f

        # ── Uploads blueprint ───────────────────────────────────────────────
        print("\n[uploads]")
        p, f = _run(client, [
            ('/upload',              'Upload ventas'),
            ('/stock_cd',            'Upload stock CD'),
            ('/sales_macro_upload',  'Upload ventas macro'),
            ('/stock_query',         'Stock query'),
        ])
        total_passed += p; total_failed += f

        # ── Dashboard blueprint ─────────────────────────────────────────────
        print("\n[dashboard]")
        p, f = _run(client, [
            ('/dashboard',                         'Dashboard principal'),
            ('/dashboard_category',                'Dashboard categorías'),
            ('/dashboard_category/no_movement',    'Sin movimiento (sin categoría → redirect)'),
        ])
        total_passed += p; total_failed += f

        # ── Rutas que siguen en app.py ──────────────────────────────────────
        print("\n[app.py routes]")
        p, f = _run(client, [
            ('/store_health',   'Store Health'),
            ('/alerts',         'Alerts'),
            ('/rebalancing',    'Rebalancing'),
            ('/runs',           'Runs Center'),
            ('/runs?open_approval=1&run_id=test-nonexistent', 'Runs con param aprobación'),
        ])
        total_passed += p; total_failed += f

        print(f"\n{'─'*50}")
        print(f"Resultado: {total_passed} pasaron, {total_failed} fallaron")
        return total_failed == 0


if __name__ == '__main__':
    success = test_routes()
    sys.exit(0 if success else 1)
