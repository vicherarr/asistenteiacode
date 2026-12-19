#!/usr/bin/env python3
"""
code_intel_mcp.py — Servidor MCP local ligero (stdio JSON-RPC 2.0, 0 MiB VRAM, <30 MiB RAM).

Proporciona "contexto efectivo de 1M+" a Qwen4 en DeepSeek Harness (Android, Game y General)
sin dependencias externas (stdlib Python 3 + sqlite3 FTS5 + ripgrep opcional):
  1. code_repo_map        — Mapa estructural compacto estilo Aider (símbolos y firmas en ~1.5-2K tokens)
  2. code_symbol_lookup   — Definición exacta de clase/función/Composable/señal en ~200 tokens
  3. code_symbol_refs     — Referencias y llamadas en el repositorio (acotadas y limpias)
  4. code_search_fts      — Búsqueda incremental BM25/FTS5 sobre código y docs
  5. project_memory_save  — Memoria episódica persistente por workspace (inmune a compactación/ralph)
  6. project_memory_recall— Recuperación rápida de decisiones, bugs y contratos guardados
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "code-intel-mcp", "version": "1.0.0"}

IGNORE_DIRS = {
    ".git",
    ".gradle",
    ".idea",
    ".kotlin",
    ".godot",
    ".import",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    "target",
    "out",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "state",
    "logs",
}

CODE_EXTS = {
    ".kt",
    ".kts",
    ".java",
    ".xml",
    ".gd",
    ".tscn",
    ".tres",
    ".godot",
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".sh",
    ".bash",
    ".md",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".glsl",
    ".gdshader",
}

MAX_FILE_BYTES = 256 * 1024  # 256 KiB per file cap for fast indexing
MAX_INDEX_FILES = 2500

# Language-aware lightweight symbol extractors (compiled regexes).
RE_KOTLIN = re.compile(
    r"^\s*(?:(?:public|private|internal|protected|open|abstract|sealed|data|enum|inner|inline|suspend|override|tailrec)\s+)*"
    r"(class|interface|object|fun|typealias)\s+(?:<[^>]+>\s+)?([A-Za-z_][A-Za-z0-9_]*)"
)
RE_COMPOSABLE = re.compile(r"^\s*@Composable\b")
RE_JAVA = re.compile(
    r"^\s*(?:(?:public|private|protected|static|final|abstract|sealed)\s+)*"
    r"(class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
RE_GDSCRIPT = re.compile(
    r"^\s*(?:(?:static|@rpc\([^)]*\))\s+)*(class_name|class|func|signal)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
RE_GD_EXPORT = re.compile(r"^\s*@export(?:_[a-z]+)?\s+var\s+([A-Za-z_][A-Za-z0-9_]*)")
RE_PYTHON = re.compile(r"^(\s*)(?:async\s+)?(class|def)\s+([A-Za-z_][A-Za-z0-9_]*)")
RE_JS_TS = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?"
    r"(class|interface|type|function)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
RE_JS_CONST_FN = re.compile(
    r"^\s*(?:export\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)\s*=>"
)
RE_BASH_FN = re.compile(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_-]*)\s*\(\)\s*\{")
RE_MD_HEADING = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
RE_TSCN_NODE = re.compile(r'^\[node\s+name="([^"]+)"(?:\s+type="([^"]+)")?')


def _workspace_root(project_dir: str = "") -> Path:
    if project_dir.strip():
        return Path(project_dir).expanduser().resolve()
    env_ws = os.environ.get("CODE_INTEL_WORKSPACE") or os.environ.get("GAME_PROJECT_ROOT") or ""
    if env_ws:
        return Path(env_ws).expanduser().resolve()
    return Path.cwd().resolve()


def _db_path_for(root: Path) -> Path:
    base = Path(
        os.environ.get(
            "CODE_INTEL_DB_DIR",
            Path.home() / ".local" / "share" / "asistenteiacode" / "code-intel",
        )
    ).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(str(root).encode("utf-8")).hexdigest()[:16]
    return base / f"{digest}.sqlite"


def _open_db(root: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path_for(root)), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS files (
            rel_path TEXT PRIMARY KEY,
            mtime REAL NOT NULL,
            size INTEGER NOT NULL,
            line_count INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS symbols (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT NOT NULL,
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            line INTEGER NOT NULL,
            signature TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
        CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(rel_path);
        CREATE VIRTUAL TABLE IF NOT EXISTS files_fts USING fts5(
            rel_path,
            content,
            tokenize='unicode61 tokenchars _'
        );
        CREATE TABLE IF NOT EXISTS memories (
            key TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            summary TEXT NOT NULL,
            files_json TEXT NOT NULL DEFAULT '[]',
            updated_at REAL NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            key,
            category,
            summary,
            files_text,
            tokenize='unicode61 tokenchars _'
        );
        """
    )
    return conn


def _iter_repo_files(root: Path) -> List[Path]:
    found: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in IGNORE_DIRS and not d.startswith(".dsh-")
        )
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            ext = p.suffix.lower()
            if ext not in CODE_EXTS and fn not in ("Makefile", "Dockerfile", "gradlew"):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size <= 0 or st.st_size > MAX_FILE_BYTES:
                continue
            found.append(p)
            if len(found) >= MAX_INDEX_FILES:
                return found
    return found


def _extract_symbols(rel_path: str, lines: List[str]) -> List[Tuple[str, str, int, str]]:
    ext = Path(rel_path).suffix.lower()
    out: List[Tuple[str, str, int, str]] = []
    pending_composable = False

    for idx, raw in enumerate(lines, 1):
        sig = raw.strip()
        if not sig:
            continue
        if len(sig) > 120:
            sig = sig[:117] + "..."

        if ext in (".kt", ".kts"):
            if RE_COMPOSABLE.match(raw):
                pending_composable = True
                continue
            m = RE_KOTLIN.match(raw)
            if m:
                kind = "@Composable fun" if (pending_composable and m.group(1) == "fun") else m.group(1)
                out.append((m.group(2), kind, idx, sig))
            pending_composable = False
        elif ext == ".java":
            m = RE_JAVA.match(raw)
            if m:
                out.append((m.group(2), m.group(1), idx, sig))
        elif ext == ".gd":
            m = RE_GDSCRIPT.match(raw)
            if m:
                out.append((m.group(2), m.group(1), idx, sig))
            else:
                me = RE_GD_EXPORT.match(raw)
                if me:
                    out.append((me.group(1), "@export var", idx, sig))
        elif ext == ".tscn":
            m = RE_TSCN_NODE.match(raw)
            if m:
                ntype = m.group(2) or "Node"
                out.append((m.group(1), f"node:{ntype}", idx, sig))
        elif ext == ".godot":
            s_raw = raw.strip()
            if s_raw.startswith("["):
                out.append((s_raw.strip("[]"), "section", idx, sig))
            elif '="*res://' in s_raw or '="res://' in s_raw:
                key_name = s_raw.split("=", 1)[0].strip()
                out.append((key_name, "godot_cfg", idx, sig))
            elif s_raw.endswith("={"):
                act_name = s_raw.split("=", 1)[0].strip().strip('"')
                out.append((act_name, "input_action", idx, sig))
        elif ext == ".py":
            m = RE_PYTHON.match(raw)
            if m and len(m.group(1)) <= 4:
                out.append((m.group(3), m.group(2), idx, sig))
        elif ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
            m = RE_JS_TS.match(raw)
            if m:
                out.append((m.group(2), m.group(1), idx, sig))
            else:
                mc = RE_JS_CONST_FN.match(raw)
                if mc:
                    out.append((mc.group(1), "const fn", idx, sig))
        elif ext in (".sh", ".bash"):
            m = RE_BASH_FN.match(raw)
            if m:
                out.append((m.group(1), "fn", idx, sig))
        elif ext == ".md":
            m = RE_MD_HEADING.match(raw)
            if m:
                out.append((m.group(2)[:64], f"h{len(m.group(1))}", idx, sig))

    return out


def _sync_index(conn: sqlite3.Connection, root: Path) -> Dict[str, int]:
    existing = {
        row["rel_path"]: (row["mtime"], row["size"])
        for row in conn.execute("SELECT rel_path, mtime, size FROM files")
    }
    current_paths = set()
    updated = 0
    removed = 0

    for full in _iter_repo_files(root):
        try:
            rel = str(full.relative_to(root))
            st = full.stat()
        except (OSError, ValueError):
            continue
        current_paths.add(rel)
        prev = existing.get(rel)
        if prev and abs(prev[0] - st.st_mtime) < 1e-3 and prev[1] == st.st_size:
            continue

        try:
            text = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "\x00" in text[:4096]:
            continue

        lines = text.splitlines()
        syms = _extract_symbols(rel, lines)
        conn.execute("DELETE FROM symbols WHERE rel_path = ?", (rel,))
        conn.execute("DELETE FROM files_fts WHERE rel_path = ?", (rel,))
        conn.execute(
            "INSERT OR REPLACE INTO files (rel_path, mtime, size, line_count) VALUES (?, ?, ?, ?)",
            (rel, st.st_mtime, st.st_size, len(lines)),
        )
        if syms:
            conn.executemany(
                "INSERT INTO symbols (rel_path, name, kind, line, signature) VALUES (?, ?, ?, ?, ?)",
                [(rel, n, k, ln, sg) for n, k, ln, sg in syms],
            )
        conn.execute(
            "INSERT INTO files_fts (rel_path, content) VALUES (?, ?)",
            (rel, text[:120000]),
        )
        updated += 1

    stale = [p for p in existing if p not in current_paths]
    for rel in stale:
        conn.execute("DELETE FROM files WHERE rel_path = ?", (rel,))
        conn.execute("DELETE FROM symbols WHERE rel_path = ?", (rel,))
        conn.execute("DELETE FROM files_fts WHERE rel_path = ?", (rel,))
        removed += 1

    if updated or removed:
        conn.commit()
    return {"total_files": len(current_paths), "updated": updated, "removed": removed}


def tool_code_repo_map(
    root: Path, focus_path: str = "", max_tokens: int = 2000
) -> str:
    max_tokens = max(400, min(8000, int(max_tokens or 2000)))
    max_chars = max_tokens * 4
    conn = _open_db(root)
    try:
        stats = _sync_index(conn, root)
        rows = list(
            conn.execute(
                """
                SELECT f.rel_path, f.mtime, f.line_count,
                       COUNT(s.id) AS sym_count
                FROM files f
                LEFT JOIN symbols s ON s.rel_path = f.rel_path
                GROUP BY f.rel_path
                """
            )
        )
        focus_norm = (focus_path or "").strip().strip("/")

        def sort_key(r: sqlite3.Row) -> Tuple[int, int, float]:
            rp = r["rel_path"]
            in_focus = 1 if (focus_norm and (rp == focus_norm or rp.startswith(focus_norm + "/") or focus_norm in rp)) else 0
            is_code = 1 if Path(rp).suffix.lower() not in (".md", ".json", ".yml", ".yaml", ".toml") else 0
            return (in_focus, is_code, float(r["mtime"]))

        rows.sort(key=sort_key, reverse=True)

        header = (
            f"# Repo Map: {root.name} ({stats['total_files']} indexed files"
            + (f", focus='{focus_norm}'" if focus_norm else "")
            + f", budget≈{max_tokens} tok)\n"
        )
        out_lines = [header]
        used_chars = len(header)
        included_files = 0

        for r in rows:
            rp = r["rel_path"]
            if focus_norm and focus_norm not in rp and included_files >= 40:
                continue
            syms = list(
                conn.execute(
                    "SELECT name, kind, line FROM symbols WHERE rel_path = ? ORDER BY line LIMIT 18",
                    (rp,),
                )
            )
            if syms:
                sym_str = ", ".join(f"{s['kind']} {s['name']}:{s['line']}" for s in syms)
                line = f"- {rp} ({r['line_count']}L): {sym_str}\n"
            else:
                line = f"- {rp} ({r['line_count']}L)\n"

            if used_chars + len(line) > max_chars:
                rem = len(rows) - included_files
                out_lines.append(
                    f"\n... ({rem} more files omitted to stay within ~{max_tokens} tokens; "
                    f"pass focus_path='<subdir>' or use code_symbol_lookup / code_search_fts)\n"
                )
                break
            out_lines.append(line)
            used_chars += len(line)
            included_files += 1

        return "".join(out_lines)
    finally:
        conn.close()


def _extract_block(full_path: Path, start_line: int, max_lines: int = 42) -> str:
    try:
        lines = full_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return "(unable to read file)"
    idx0 = max(0, start_line - 1)
    end = min(len(lines), idx0 + max_lines)
    # Include 1 line above if it's an annotation/decorator (@Composable, @Override, etc.)
    if idx0 > 0 and lines[idx0 - 1].lstrip().startswith("@"):
        idx0 -= 1
    snippet = []
    for ln in range(idx0, end):
        snippet.append(f"{ln + 1:>5}: {lines[ln]}")
    return "\n".join(snippet)


def tool_code_symbol_lookup(
    root: Path, symbol: str, max_results: int = 6
) -> str:
    sym = (symbol or "").strip()
    if not sym:
        return "Error: 'symbol' is required."
    max_results = max(1, min(15, int(max_results or 6)))
    conn = _open_db(root)
    try:
        _sync_index(conn, root)
        rows = list(
            conn.execute(
                """
                SELECT rel_path, name, kind, line, signature
                FROM symbols
                WHERE name = ? COLLATE NOCASE
                ORDER BY rel_path, line
                LIMIT ?
                """,
                (sym, max_results),
            )
        )
        if not rows:
            rows = list(
                conn.execute(
                    """
                    SELECT rel_path, name, kind, line, signature
                    FROM symbols
                    WHERE name LIKE ? COLLATE NOCASE
                    ORDER BY LENGTH(name), rel_path, line
                    LIMIT ?
                    """,
                    (f"%{sym}%", max_results),
                )
            )
        if not rows:
            return f"No symbol definitions matching '{sym}' found in {root.name}. Try code_search_fts or code_symbol_refs."

        parts = [f"Found {len(rows)} symbol definition(s) for '{sym}':\n"]
        for r in rows:
            full = root / r["rel_path"]
            parts.append(
                f"\n### {r['rel_path']}:{r['line']} ({r['kind']} {r['name']})\n"
                + _extract_block(full, int(r["line"]), max_lines=38)
                + "\n"
            )
        return "".join(parts)
    finally:
        conn.close()


def tool_code_symbol_refs(
    root: Path, symbol: str, max_results: int = 20
) -> str:
    sym = (symbol or "").strip()
    if not sym:
        return "Error: 'symbol' is required."
    max_results = max(1, min(50, int(max_results or 20)))

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [
            rg_bin,
            "-n",
            "--no-heading",
            "--color=never",
            "-F",
            "-w",
            "--max-count",
            "6",
            "--max-filesize",
            "256K",
        ]
        for d in sorted(IGNORE_DIRS):
            cmd.extend(["-g", f"!{d}/**"])
        cmd.extend([sym, str(root)])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            raw_lines = [l for l in proc.stdout.splitlines() if l.strip()]
        except Exception as exc:
            return f"Error running ripgrep: {exc}"
        prefix = str(root) + os.sep
        cleaned = []
        for l in raw_lines[:max_results]:
            if l.startswith(prefix):
                l = l[len(prefix) :]
            if len(l) > 220:
                l = l[:217] + "..."
            cleaned.append(l)
        if not cleaned:
            return f"No references to '{sym}' found in {root.name}."
        extra = f"\n... ({len(raw_lines) - len(cleaned)} more matches truncated)" if len(raw_lines) > len(cleaned) else ""
        return f"References to '{sym}' ({len(cleaned)} shown):\n" + "\n".join(cleaned) + extra

    # Fallback pure Python scan
    pat = re.compile(r"\b" + re.escape(sym) + r"\b")
    matches: List[str] = []
    for full in _iter_repo_files(root):
        try:
            rel = str(full.relative_to(root))
            for idx, line in enumerate(full.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(line):
                    matches.append(f"{rel}:{idx}:{line.strip()[:180]}")
                    if len(matches) >= max_results:
                        return f"References to '{sym}' ({len(matches)} shown):\n" + "\n".join(matches)
        except OSError:
            continue
    return f"No references to '{sym}' found in {root.name}." if not matches else f"References to '{sym}':\n" + "\n".join(matches)


def _fts_query(raw: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+", raw or "")
    if not tokens:
        return ""
    return " AND ".join(f'"{t}"*' for t in tokens[:8])


def tool_code_search_fts(root: Path, query: str, limit: int = 10) -> str:
    q = _fts_query(query)
    if not q:
        return "Error: 'query' must contain at least one alphanumeric term."
    limit = max(1, min(20, int(limit or 10)))
    conn = _open_db(root)
    try:
        _sync_index(conn, root)
        try:
            rows = list(
                conn.execute(
                    """
                    SELECT rel_path,
                           snippet(files_fts, 1, '>>', '<<', ' ... ', 24) AS snip,
                           bm25(files_fts) AS rank
                    FROM files_fts
                    WHERE files_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (q, limit),
                )
            )
        except sqlite3.OperationalError as exc:
            return f"FTS query error: {exc}"
        if not rows:
            return f"No FTS matches for '{query}' in {root.name}."
        lines = [f"Top {len(rows)} FTS5 matches for '{query}':"]
        for r in rows:
            snip = " ".join(str(r["snip"]).split())[:240]
            lines.append(f"- {r['rel_path']}: {snip}")
        return "\n".join(lines)
    finally:
        conn.close()


def tool_project_memory_save(
    root: Path,
    key: str,
    category: str,
    summary: str,
    files: Optional[List[str]] = None,
) -> str:
    k = (key or "").strip()
    cat = (category or "architecture").strip()
    summ = (summary or "").strip()
    if not k or not summ:
        return "Error: 'key' and 'summary' are required."
    files_list = [str(f) for f in (files or []) if str(f).strip()]
    files_json = json.dumps(files_list, ensure_ascii=False)
    files_text = " ".join(files_list)
    now = time.time()

    conn = _open_db(root)
    try:
        conn.execute(
            """
            INSERT OR REPLACE INTO memories (key, category, summary, files_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (k, cat, summ, files_json, now),
        )
        conn.execute("DELETE FROM memories_fts WHERE key = ?", (k,))
        conn.execute(
            "INSERT INTO memories_fts (key, category, summary, files_text) VALUES (?, ?, ?, ?)",
            (k, cat, summ, files_text),
        )
        conn.commit()
        return f"Saved project memory '{k}' (category='{cat}', workspace='{root.name}')."
    finally:
        conn.close()


def tool_project_memory_recall(
    root: Path, query: str = "", category: str = "", limit: int = 10
) -> str:
    limit = max(1, min(25, int(limit or 10)))
    cat = (category or "").strip()
    conn = _open_db(root)
    try:
        q = _fts_query(query)
        if q:
            sql = """
                SELECT m.key, m.category, m.summary, m.files_json, m.updated_at
                FROM memories_fts f
                JOIN memories m ON m.key = f.key
                WHERE memories_fts MATCH ?
            """
            params: List[Any] = [q]
            if cat:
                sql += " AND m.category = ?"
                params.append(cat)
            sql += " ORDER BY bm25(memories_fts) LIMIT ?"
            params.append(limit)
            rows = list(conn.execute(sql, params))
        else:
            if cat:
                rows = list(
                    conn.execute(
                        "SELECT key, category, summary, files_json, updated_at FROM memories WHERE category = ? ORDER BY updated_at DESC LIMIT ?",
                        (cat, limit),
                    )
                )
            else:
                rows = list(
                    conn.execute(
                        "SELECT key, category, summary, files_json, updated_at FROM memories ORDER BY updated_at DESC LIMIT ?",
                        (limit,),
                    )
                )

        if not rows:
            return f"No project memories found for workspace '{root.name}'."
        lines = [f"Project memories for '{root.name}' ({len(rows)}):"]
        for r in rows:
            fls = json.loads(r["files_json"] or "[]")
            f_tag = f" [files: {', '.join(fls[:5])}]" if fls else ""
            lines.append(f"- [{r['category']}] {r['key']}: {r['summary']}{f_tag}")
        return "\n".join(lines)
    finally:
        conn.close()


TOOLS = [
    {
        "name": "code_repo_map",
        "description": (
            "Generate a compact Aider-style architectural map of the workspace (files, line counts, "
            "classes, @Composable functions, ViewModels, Godot nodes/signals, functions) within ~2000 tokens. "
            "Use this FIRST on medium/large repos before reading whole files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "focus_path": {
                    "type": "string",
                    "description": "Optional subdirectory or filename substring to prioritize (e.g. 'app/src/main').",
                    "default": "",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Approximate token budget for the map (400..8000, default 2000).",
                    "default": 2000,
                },
                "project_dir": {
                    "type": "string",
                    "description": "Optional target project directory (defaults to current workspace).",
                    "default": "",
                },
            },
        },
    },
    {
        "name": "code_symbol_lookup",
        "description": (
            "Look up the exact definition snippet (file:line + up to 38 lines) of a class, function, "
            "@Composable, signal, or symbol without reading whole files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Symbol name to find (exact or substring).",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum definitions to return (1..15, default 6).",
                    "default": 6,
                },
                "project_dir": {
                    "type": "string",
                    "description": "Optional target project directory.",
                    "default": "",
                },
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "code_symbol_refs",
        "description": (
            "Find references / call sites of a symbol across the workspace using fast ripgrep word matching."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Exact symbol identifier to search references for.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum reference lines (1..50, default 20).",
                    "default": 20,
                },
                "project_dir": {
                    "type": "string",
                    "description": "Optional target project directory.",
                    "default": "",
                },
            },
            "required": ["symbol"],
        },
    },
    {
        "name": "code_search_fts",
        "description": (
            "Full-text BM25 search (SQLite FTS5) across all workspace code and docs with ranked snippets."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search keywords (e.g. 'Room Dao migration' or 'player jump signal').",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max results (1..20, default 10).",
                    "default": 10,
                },
                "project_dir": {
                    "type": "string",
                    "description": "Optional target project directory.",
                    "default": "",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "project_memory_save",
        "description": (
            "Persist a concise verified architectural decision, bug root cause, or contract in workspace SQLite memory. "
            "Survives context compaction, session restarts, and ralph rounds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "Unique short identifier (e.g. 'room-db-schema', 'player-physics-fix').",
                },
                "category": {
                    "type": "string",
                    "description": "Category: architecture | bugfix | contract | decision | todo.",
                    "default": "architecture",
                },
                "summary": {
                    "type": "string",
                    "description": "Dense, factual summary (1-4 sentences).",
                },
                "files": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of related workspace-relative file paths.",
                },
                "project_dir": {
                    "type": "string",
                    "description": "Optional target project directory.",
                    "default": "",
                },
            },
            "required": ["key", "summary"],
        },
    },
    {
        "name": "project_memory_recall",
        "description": (
            "Recall persistent workspace memories (by FTS query, category, or most recent). "
            "Use after compaction or at the start of a new session/round."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional FTS keywords (leave empty for most recent memories).",
                    "default": "",
                },
                "category": {
                    "type": "string",
                    "description": "Optional category filter.",
                    "default": "",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum memories to return (1..25, default 10).",
                    "default": 10,
                },
                "project_dir": {
                    "type": "string",
                    "description": "Optional target project directory.",
                    "default": "",
                },
            },
        },
    },
]


def _dispatch_tool(name: str, args: Dict[str, Any]) -> Tuple[str, bool]:
    root = _workspace_root(str(args.get("project_dir", "")))
    try:
        if name == "code_repo_map":
            return (
                tool_code_repo_map(
                    root,
                    focus_path=str(args.get("focus_path", "")),
                    max_tokens=int(args.get("max_tokens", 2000)),
                ),
                False,
            )
        if name == "code_symbol_lookup":
            return (
                tool_code_symbol_lookup(
                    root,
                    symbol=str(args.get("symbol", "")),
                    max_results=int(args.get("max_results", 6)),
                ),
                False,
            )
        if name == "code_symbol_refs":
            return (
                tool_code_symbol_refs(
                    root,
                    symbol=str(args.get("symbol", "")),
                    max_results=int(args.get("max_results", 20)),
                ),
                False,
            )
        if name == "code_search_fts":
            return (
                tool_code_search_fts(
                    root,
                    query=str(args.get("query", "")),
                    limit=int(args.get("limit", 10)),
                ),
                False,
            )
        if name == "project_memory_save":
            return (
                tool_project_memory_save(
                    root,
                    key=str(args.get("key", "")),
                    category=str(args.get("category", "architecture")),
                    summary=str(args.get("summary", "")),
                    files=args.get("files"),
                ),
                False,
            )
        if name == "project_memory_recall":
            return (
                tool_project_memory_recall(
                    root,
                    query=str(args.get("query", "")),
                    category=str(args.get("category", "")),
                    limit=int(args.get("limit", 10)),
                ),
                False,
            )
        return f"Unknown tool: {name}", True
    except Exception as exc:
        return f"Tool '{name}' failed: {exc}", True


def _write_msg(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _handle_request(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "notifications/initialized" or method.startswith("notifications/"):
        return None
    if method == "initialize":
        client_ver = params.get("protocolVersion") or PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name", ""))
        targs = params.get("arguments") or {}
        if not isinstance(targs, dict):
            targs = {}
        text, is_err = _dispatch_tool(tname, targs)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": text}],
                "isError": is_err,
            },
        }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(req, dict):
            continue
        resp = _handle_request(req)
        if resp is not None:
            _write_msg(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
