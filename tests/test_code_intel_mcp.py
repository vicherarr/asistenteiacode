"""Tests unitarios e integración stdio JSON-RPC 2.0 para mcp/code_intel_mcp.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MCP_SCRIPT = ROOT / "mcp" / "code_intel_mcp.py"


def _mcp_exchange(workspace: Path, db_dir: Path, requests: list[dict]) -> list[dict]:
    env = os.environ.copy()
    env["CODE_INTEL_WORKSPACE"] = str(workspace)
    env["CODE_INTEL_DB_DIR"] = str(db_dir)
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, str(MCP_SCRIPT)],
        input=stdin_payload,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def test_code_intel_mcp_repo_map_symbols_fts_and_persistent_memory(tmp_path):
    ws = tmp_path / "demo_repo"
    db_dir = tmp_path / "db"
    (ws / "app" / "src" / "main").mkdir(parents=True)
    (ws / "scenes").mkdir(parents=True)

    (ws / "app" / "src" / "main" / "TaskScreen.kt").write_text(
        """package com.example.demo

import androidx.compose.runtime.Composable

data class TaskItem(val id: Long, val title: String)

class TaskViewModel {
    fun toggleTask(id: Long) {
        println("toggling $id")
    }
}

@Composable
fun TaskListScreen(vm: TaskViewModel) {
    vm.toggleTask(1L)
}
""",
        encoding="utf-8",
    )

    (ws / "scenes" / "player.gd").write_text(
        """class_name CryptPlayer
extends CharacterBody3D

signal key_collected(key_name: String)

@export var move_speed: float = 5.5

func collect_golden_key() -> void:
    emit_signal("key_collected", "crypt_key")
""",
        encoding="utf-8",
    )

    (ws / "scenes" / "crypt.tscn").write_text(
        '[gd_scene format=3]\n[node name="CryptRoot" type="Node3D"]\n[node name="GoldenKey" type="MeshInstance3D" parent="."]\n',
        encoding="utf-8",
    )

    # 1. Handshake + tools/list + todas las herramientas principales
    resps = _mcp_exchange(
        ws,
        db_dir,
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "code_repo_map", "arguments": {"max_tokens": 1500}}},
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "code_symbol_lookup", "arguments": {"symbol": "TaskListScreen"}}},
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "code_symbol_refs", "arguments": {"symbol": "toggleTask"}}},
            {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "code_search_fts", "arguments": {"query": "collect_golden_key crypt_key"}}},
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "project_memory_save",
                    "arguments": {
                        "key": "crypt-door-contract",
                        "category": "architecture",
                        "summary": "CryptPlayer emits key_collected signal before door rotates open.",
                        "files": ["scenes/player.gd", "scenes/crypt.tscn"],
                    },
                },
            },
        ],
    )

    by_id = {r["id"]: r for r in resps if "id" in r}
    assert by_id[1]["result"]["serverInfo"]["name"] == "code-intel-mcp"
    tool_names = {t["name"] for t in by_id[2]["result"]["tools"]}
    assert {
        "code_repo_map",
        "code_symbol_lookup",
        "code_symbol_refs",
        "code_search_fts",
        "project_memory_save",
        "project_memory_recall",
    }.issubset(tool_names)

    repo_map = by_id[3]["result"]["content"][0]["text"]
    assert "TaskScreen.kt" in repo_map
    assert "@Composable fun TaskListScreen" in repo_map
    assert "class TaskViewModel" in repo_map
    assert "signal key_collected" in repo_map
    assert "node:MeshInstance3D GoldenKey" in repo_map

    lookup = by_id[4]["result"]["content"][0]["text"]
    assert "TaskScreen.kt" in lookup
    assert "@Composable" in lookup
    assert "fun TaskListScreen" in lookup

    refs = by_id[5]["result"]["content"][0]["text"]
    assert "vm.toggleTask(1L)" in refs

    fts = by_id[6]["result"]["content"][0]["text"]
    assert "scenes/player.gd" in fts

    assert "Saved project memory 'crypt-door-contract'" in by_id[7]["result"]["content"][0]["text"]

    # 2. Nuevo proceso MCP independiente: verifica persistencia real de project_memory_recall en SQLite
    resps2 = _mcp_exchange(
        ws,
        db_dir,
        [
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "project_memory_recall", "arguments": {"query": "key_collected door"}}},
        ],
    )
    recalled = resps2[0]["result"]["content"][0]["text"]
    assert "crypt-door-contract" in recalled
    assert "scenes/player.gd" in recalled
