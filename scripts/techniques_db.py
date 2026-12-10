#!/usr/bin/env python3
"""Markdown-first + SQLite FTS5 optimization track index (inspired by lxe/inference-optimization)."""
import argparse
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TECH_DIR = ROOT / "techniques"
DB_PATH = TECH_DIR / "index.sqlite"

def parse_md(path: Path):
    text = path.read_text(encoding="utf-8")
    meta = {}
    body = text
    if text.startswith("---\n"):
        parts = text.split("\n---\n", 1)
        if len(parts) == 2:
            for line in parts[0].splitlines()[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"').strip("'")
            body = parts[1].strip()
    return {
        "id": meta.get("id", path.stem),
        "name": meta.get("name", path.stem),
        "category": meta.get("category", "general"),
        "verdict": meta.get("verdict", "kept"),
        "waves": meta.get("waves", ""),
        "hardware": meta.get("hardware", "RTX 5070 Ti 16GB (sm_120a) + Core i7-14700F (12T)"),
        "receipts": meta.get("receipts", ""),
        "path": str(path.relative_to(ROOT)),
        "body": body,
    }

def build_db():
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE techniques (
            id TEXT PRIMARY KEY,
            name TEXT,
            category TEXT,
            verdict TEXT,
            waves TEXT,
            hardware TEXT,
            receipts TEXT,
            path TEXT,
            body TEXT
        )
    """)
    conn.execute("""
        CREATE VIRTUAL TABLE techniques_fts USING fts5(
            id, name, category, verdict, waves, hardware, receipts, body,
            content='techniques', content_rowid='rowid'
        )
    """)
    rows = []
    for p in sorted(TECH_DIR.glob("*.md")):
        if p.name.upper() == "README.MD":
            continue
        rows.append(parse_md(p))
    for r in rows:
        conn.execute(
            "INSERT INTO techniques VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (r["id"], r["name"], r["category"], r["verdict"], r["waves"], r["hardware"], r["receipts"], r["path"], r["body"]),
        )
    conn.execute("INSERT INTO techniques_fts(techniques_fts) VALUES('rebuild')")
    conn.commit()
    conn.close()
    print(f"Built {DB_PATH} with {len(rows)} techniques.")

def search_db(query: str, verdict: str = None, category: str = None, limit: int = 10, as_json: bool = False):
    if not DB_PATH.exists():
        build_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    sql = """
        SELECT t.id, t.name, t.category, t.verdict, t.waves, t.receipts, t.path,
               bm25(techniques_fts) AS rank,
               snippet(techniques_fts, 7, '[', ']', '...', 24) AS snippet
        FROM techniques_fts
        JOIN techniques t ON t.rowid = techniques_fts.rowid
        WHERE techniques_fts MATCH ?
    """
    params = [query]
    if verdict:
        sql += " AND t.verdict = ?"
        params.append(verdict)
    if category:
        sql += " AND t.category = ?"
        params.append(category)
    sql += " ORDER BY rank LIMIT ?"
    params.append(limit)
    hits = [dict(r) for r in conn.execute(sql, params).fetchall()]
    conn.close()
    if as_json:
        print(json.dumps({"query": query, "count": len(hits), "items": hits}, indent=2))
    else:
        for h in hits:
            print(f"[{h['verdict'].upper()}] {h['id']} ({h['waves']}) — {h['name']}\n  path: {h['path']} | receipts: {h['receipts']}\n  {h['snippet']}\n")

def stats_db():
    if not DB_PATH.exists():
        build_db()
    conn = sqlite3.connect(DB_PATH)
    tot = conn.execute("SELECT COUNT(*) FROM techniques").fetchone()[0]
    by_v = conn.execute("SELECT verdict, COUNT(*) FROM techniques GROUP BY verdict").fetchall()
    by_c = conn.execute("SELECT category, COUNT(*) FROM techniques GROUP BY category").fetchall()
    conn.close()
    print(json.dumps({"total": tot, "by_verdict": dict(by_v), "by_category": dict(by_c)}, indent=2))

def main():
    ap = argparse.ArgumentParser(description="Searchable Markdown+FTS5 inference optimization track.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("stats")
    sp = sub.add_parser("search")
    sp.add_argument("query")
    sp.add_argument("--verdict", choices=["kept", "rejected", "audited"])
    sp.add_argument("--category")
    sp.add_argument("--limit", type=int, default=10)
    sp.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.cmd == "build":
        build_db()
    elif args.cmd == "stats":
        stats_db()
    elif args.cmd == "search":
        search_db(args.query, args.verdict, args.category, args.limit, args.json)

if __name__ == "__main__":
    main()
