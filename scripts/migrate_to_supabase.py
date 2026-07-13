"""
Migra datos desde SQLite (app.db) hacia Supabase Postgres.

Reutiliza los modelos de SQLAlchemy definidos en models.py como capa ORM
tanto para leer el origen como para escribir el destino, evitando bugs de
mapeo de tipos manual. Corre una sola vez, localmente, antes de desplegar
la app apuntando a Supabase.

La base de destino debe existir y tener el esquema ya creado (correr la
app una vez contra SQLALCHEMY_DATABASE_URI=<uri de Supabase> hace que
init_database() llame db.create_all() automáticamente al importar app.py).

Uso:
    SOURCE_SQLITE_URI=sqlite:///app.db \\
    TARGET_POSTGRES_URI=postgresql://... \\
    python scripts/migrate_to_supabase.py [--batch-size 5000] [--dry-run]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from sqlalchemy import create_engine, select, func, text  # noqa: E402
from sqlalchemy.exc import OperationalError, DBAPIError  # noqa: E402

import models  # noqa: E402,F401  registra todas las tablas en models.db.metadata

MAX_RETRIES = 5


def get_engines():
    source_uri = os.environ.get('SOURCE_SQLITE_URI', 'sqlite:///app.db')
    target_uri = os.environ.get('TARGET_POSTGRES_URI')
    if not target_uri:
        raise SystemExit('TARGET_POSTGRES_URI es obligatorio (connection string de Supabase).')
    return create_engine(source_uri), create_engine(target_uri)


def migrate(batch_size=5000, dry_run=False):
    source_engine, target_engine = get_engines()
    tables = models.db.metadata.sorted_tables  # orden respetando FKs

    print(f"[MIGRATE] {len(tables)} tablas a evaluar, batch_size={batch_size}, dry_run={dry_run}")

    with source_engine.connect() as src_conn:
        table_counts = {}
        for table in tables:
            table_counts[table.name] = src_conn.execute(
                select(func.count()).select_from(table)
            ).scalar()

    if dry_run:
        for name, count in table_counts.items():
            print(f"  - {name}: {count} filas en origen")
        print("[MIGRATE] dry-run: no se escribió nada.")
        return

    with target_engine.connect() as tgt_conn:
        # init_database() (al importar app.py contra la URI de destino) ya
        # sembró RBAC/admin/baselines en el destino — se limpia todo primero
        # para que la migración sea la fuente de verdad (cutover real, no
        # merge) y el script sea re-ejecutable. TRUNCATE ... CASCADE en vez
        # de DELETE: es atómico e independiente del tamaño de las tablas
        # (un DELETE fila por fila revisa FKs contra tablas de 500k+ filas
        # y puede exceder el statement_timeout del pooler). RESTART IDENTITY
        # de paso deja las secuencias en 1, evitando el reseteo manual.
        print("[MIGRATE] Limpiando tablas de destino (TRUNCATE CASCADE) antes de insertar...")
        table_list = ', '.join(f'"{t.name}"' for t in tables)
        tgt_conn.execute(text(f'TRUNCATE TABLE {table_list} RESTART IDENTITY CASCADE'))
        tgt_conn.commit()

    tgt_conn = target_engine.connect()
    with source_engine.connect() as src_conn:
        for table in tables:
            total_rows = table_counts[table.name]
            if total_rows == 0:
                continue

            print(f"[MIGRATE] {table.name}: migrando {total_rows} filas...")
            pk_cols = list(table.primary_key.columns)
            order_col = pk_cols[0] if pk_cols else list(table.columns)[0]

            offset = 0
            migrated = 0
            while True:
                rows = src_conn.execute(
                    select(table).order_by(order_col).offset(offset).limit(batch_size)
                ).mappings().all()
                if not rows:
                    break
                batch = [dict(r) for r in rows]

                # El pooler puede cerrar la conexión intempestivamente en
                # lotes largos; se reintenta con una conexión nueva.
                for attempt in range(1, MAX_RETRIES + 1):
                    try:
                        tgt_conn.execute(table.insert(), batch)
                        tgt_conn.commit()
                        break
                    except (OperationalError, DBAPIError) as e:
                        try:
                            tgt_conn.close()
                        except Exception:
                            pass
                        if attempt == MAX_RETRIES:
                            raise
                        wait = min(2 ** attempt, 20)
                        print(f"    [WARN] conexión perdida en {table.name} "
                              f"(intento {attempt}/{MAX_RETRIES}), reintentando en {wait}s: {e}")
                        time.sleep(wait)
                        tgt_conn = target_engine.connect()

                migrated += len(rows)
                offset += batch_size
                print(f"    ... {migrated}/{total_rows}")

            # Resetear la secuencia de la PK: los inserts directos no pasan
            # por nextval(), así que el próximo INSERT sin id explícito
            # colisionaría con los ids ya migrados. Los identificadores se
            # citan explícitamente porque algunos nombres de tabla (ej. "user")
            # son palabras reservadas en Postgres.
            if (len(pk_cols) == 1 and pk_cols[0].autoincrement
                    and pk_cols[0].type.python_type in (int,)):
                seq_name = f"{table.name}_{pk_cols[0].name}_seq"
                try:
                    tgt_conn.execute(text(
                        f'SELECT setval(\'"{seq_name}"\', '
                        f'COALESCE((SELECT MAX("{pk_cols[0].name}") FROM "{table.name}"), 1))'
                    ))
                    tgt_conn.commit()
                except Exception as e:
                    tgt_conn.rollback()
                    print(f"    [WARN] no se pudo resetear secuencia {seq_name}: {e}")
    tgt_conn.close()

    print("\n[MIGRATE] Verificación de conteos:")
    mismatches = []
    with source_engine.connect() as src_conn, target_engine.connect() as tgt_conn:
        for table in tables:
            src_count = src_conn.execute(select(func.count()).select_from(table)).scalar()
            tgt_count = tgt_conn.execute(select(func.count()).select_from(table)).scalar()
            status = 'OK' if src_count == tgt_count else 'MISMATCH'
            if status == 'MISMATCH':
                mismatches.append(table.name)
            print(f"  - {table.name}: origen={src_count} destino={tgt_count} [{status}]")

    if mismatches:
        print(f"\n[MIGRATE] ATENCIÓN: {len(mismatches)} tablas con conteos distintos: {mismatches}")
        sys.exit(1)
    print("\n[MIGRATE] Completado sin discrepancias.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=5000)
    parser.add_argument('--dry-run', action='store_true', help='Solo cuenta filas en origen, no escribe nada.')
    args = parser.parse_args()
    migrate(batch_size=args.batch_size, dry_run=args.dry_run)
