"""Terapkan migrations/*.sql yang belum tercatat di tabel schema_migrations.

Pemakaian: python migrations/run.py
Koneksi memakai env DB_HOST/DB_PORT/DB_NAME/DB_USER/DB_PASSWORD (atau .env di root repo).
Error duplikasi (tabel/kolom/index sudah ada) diabaikan agar migration idempoten.
"""
import os
import pathlib
import sys

import pymysql
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = pathlib.Path(__file__).resolve().parent
IGNORED_CODES = {1050, 1060, 1061}  # table exists, duplicate column, duplicate key name


def split_statements(sql: str) -> list:
    stmts, buf, i, n = [], [], 0, len(sql)
    quote = None
    while i < n:
        ch = sql[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and quote in ("'", '"') and i + 1 < n:
                buf.append(sql[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ("'", '"', "`"):
            quote = ch
            buf.append(ch)
        elif sql[i:i + 2] == "--":
            j = sql.find("\n", i)
            if j == -1:
                break
            i = j + 1
            continue
        elif ch == ";":
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(ch)
        i += 1
    s = "".join(buf).strip()
    if s:
        stmts.append(s)
    return stmts


def main() -> None:
    conn = pymysql.connect(
        host=os.getenv("DB_HOST"), port=int(os.getenv("DB_PORT") or 3306),
        user=os.getenv("DB_USER"), password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME"), charset="utf8mb4", autocommit=True,
    )
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            nama VARCHAR(255) NOT NULL PRIMARY KEY,
            applied_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """)
    cur.execute("SELECT nama FROM schema_migrations")
    applied = {r[0] for r in cur.fetchall()}

    files = sorted(BASE_DIR.glob("*.sql"))
    ran = 0
    for f in files:
        if f.name in applied:
            print(f"SKIP    {f.name}")
            continue
        for stmt in split_statements(f.read_text(encoding="utf-8")):
            try:
                cur.execute(stmt)
            except pymysql.err.MySQLError as e:
                if e.args and e.args[0] in IGNORED_CODES:
                    print(f"  IGNORE ({e.args[0]}): {stmt[:60]}...")
                else:
                    print(f"FAIL    {f.name}: {e}")
                    cur.close()
                    conn.close()
                    sys.exit(1)
        cur.execute("INSERT INTO schema_migrations (nama) VALUES (%s)", (f.name,))
        print(f"APPLIED {f.name}")
        ran += 1

    cur.close()
    conn.close()
    print(f"Selesai: {ran} migration baru diterapkan, {len(files)} total.")


if __name__ == "__main__":
    main()
