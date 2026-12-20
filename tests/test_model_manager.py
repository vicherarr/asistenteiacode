"""Pruebas unitarias para lib/model_manager.py y bin/ia-models."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib"))

import model_manager as mm  # noqa: E402


def _make_safetensors(folder: Path, name: str = "model-00001-of-00001.safetensors") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    header = b'{"weight":{"dtype":"I16","shape":[1,1],"data_offsets":[0,2]}}'
    (folder / name).write_bytes(len(header).to_bytes(8, "little") + header + b"\x00\x00")


def _isolated_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_base: str = "") -> mm.ManagerConfig:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    bmoe_data = tmp_path / "bmoe"
    bmoe_models = bmoe_data / "models"
    bmoe_mmproj = bmoe_data / "mmproj"
    llama_models = tmp_path / "llama_models"
    tabby_dir = tmp_path / "tabby"
    litert_models = tmp_path / "litert_models"
    strata_dir = tmp_path / "strata"
    state_dir = tmp_path / "state"
    env_file = tmp_path / ".env"
    extra_cfg = tmp_path / "extra_dirs.json"

    for d in (bmoe_models, bmoe_mmproj, llama_models, tabby_dir / "models", litert_models, strata_dir, state_dir):
        d.mkdir(parents=True, exist_ok=True)
    env_file.write_text("HOST=127.0.0.1\nPORT=5999\nDEFAULT_EFFORT=low\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ASISTENTEIACODE_PROJECT_DIR", str(ROOT))
    monkeypatch.setenv("ASISTENTEIACODE_ENV_FILE", str(env_file))
    monkeypatch.setenv("ASISTENTEIACODE_STATE_DIR", str(state_dir))
    monkeypatch.setenv("ASISTENTEIACODE_BMOE_DATA_DIR", str(bmoe_data))
    monkeypatch.setenv("ASISTENTEIACODE_BMOE_MODELS_DIR", str(bmoe_models))
    monkeypatch.setenv("ASISTENTEIACODE_BMOE_MMPROJ_DIR", str(bmoe_mmproj))
    monkeypatch.setenv("ASISTENTEIACODE_LLAMA_MODELS_DIR", str(llama_models))
    monkeypatch.setenv("ASISTENTEIACODE_TABBY_DIR", str(tabby_dir))
    monkeypatch.setenv("ASISTENTEIACODE_LITERT_MODELS_DIR", str(litert_models))
    monkeypatch.setenv("ASISTENTEIACODE_STRATA_DATA_DIR", str(strata_dir))
    monkeypatch.setenv("ASISTENTEIACODE_EXTRA_GGUF_DIRS", "")
    monkeypatch.setenv("ASISTENTEIACODE_EXTRA_DIRS_FILE", str(extra_cfg))
    if api_base:
        monkeypatch.setenv("ASISTENTEIACODE_HF_API_BASE", f"{api_base}/api")
        monkeypatch.setenv("ASISTENTEIACODE_HF_HUB_BASE", api_base)
        monkeypatch.setenv("ASISTENTEIACODE_BMOE_CATALOG_URL", f"{api_base}/catalog.json")

    return mm.load_config(ROOT)


def test_inventory_groups_shards_companions_and_external_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)

    # 1. Shards GGUF + mmproj + parcial .part
    (cfg.bmoe_models_dir / "Qwen3.8-Flash-Next-Q2_K-00001-of-00002.gguf").write_bytes(b"s1" * 100)
    (cfg.bmoe_models_dir / "Qwen3.8-Flash-Next-Q2_K-00002-of-00002.gguf").write_bytes(b"s2" * 250)
    (cfg.bmoe_models_dir / "pending.gguf.part").write_bytes(b"part123")
    (cfg.bmoe_mmproj_dir / "mmproj-Qwen3.8-f16.gguf").write_bytes(b"vis" * 50)

    # 2. Tabby EXL3
    _make_safetensors(cfg.tabby_models_dir / "Qwen3.5-9B-exl3-3.00bpw")

    # 3. LiteRT + cachés
    (cfg.litert_models_dir / "gemma-4-E4B-it.litertlm").write_bytes(b"litert-main")
    (cfg.litert_models_dir / "gemma-4-E4B-it.litertlm.xnnpack_cache_1").write_bytes(b"cache-a")

    # 4. Strata
    st_fam = cfg.strata_dirs[0] / "Strata-data/models/qwen4-35b-a3b"
    st_fam.mkdir(parents=True, exist_ok=True)
    strata_main = st_fam / "Qwen4-35B-A3B-Compact.strata"
    strata_main.write_bytes(b"\x00" * (2 * 1024 * 1024))
    (st_fam / "Qwen4-35B-A3B-Compact.strata.done").write_text("ok", encoding="utf-8")
    (st_fam / "Qwen4-35B-A3B-PLE-Q4.gguf").write_bytes(b"ple" * 30)

    # 5. Carpeta externa personalizada
    ext_dir = tmp_path / "external_custom"
    ext_dir.mkdir()
    (ext_dir / "CustomCoder-7B-Q4_K_M.gguf").write_bytes(b"ext" * 40)
    mm.add_extra_local_dir(cfg, ext_dir)

    fake_status = {"running": False, "vram_total_mb": 8188, "ram_total_mb": 15816, "active_model": "", "active_backend": ""}
    models, partials = mm.scan_local_models(cfg, include_external=True, presets=[], system_status=fake_status)

    names = {m.name: m for m in models}
    assert "Qwen3.8-Flash-Next-Q2_K-00001-of-00002.gguf" in names
    assert "Qwen3.8-Flash-Next-Q2_K-00002-of-00002.gguf" not in names
    q38 = names["Qwen3.8-Flash-Next-Q2_K-00001-of-00002.gguf"]
    assert q38.shard_count == 2
    assert q38.expected_shards == 2
    assert q38.size_bytes == 700
    assert q38.companion_bytes == 150
    assert q38.has_vision is True

    assert "Qwen3.5-9B-exl3-3.00bpw" in names
    assert names["Qwen3.5-9B-exl3-3.00bpw"].backend == "tabby"

    assert "gemma-4-E4B-it.litertlm" in names
    assert len(names["gemma-4-E4B-it.litertlm"].companion_paths) == 1

    assert "Qwen4-35B-A3B-Compact.strata" in names
    assert names["Qwen4-35B-A3B-Compact.strata"].model_ref == "qwen4-35b-a3b:Compact"

    ext_m = names["CustomCoder-7B-Q4_K_M.gguf"]
    assert ext_m.source == "external"
    assert len(partials) == 1 and partials[0].path.name == "pending.gguf.part"


def test_safe_delete_preserves_shared_companions_and_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)

    mm_shared = cfg.bmoe_mmproj_dir / "mmproj-Qwen4-Shared-f16.gguf"
    mm_shared.write_bytes(b"vision" * 100)
    m_a = cfg.bmoe_models_dir / "Qwen4-A-Q4_K_M.gguf"
    m_a.write_bytes(b"modelA" * 100)

    ext_dir = tmp_path / "ext"
    ext_dir.mkdir()
    m_b = ext_dir / "Qwen4-B-Q4_K_M.gguf"
    m_b.write_bytes(b"modelB" * 100)
    mm.add_extra_local_dir(cfg, ext_dir)

    fake_status = {"running": False, "vram_total_mb": 8188, "ram_total_mb": 15816, "active_model": "", "active_backend": ""}
    models, _ = mm.scan_local_models(cfg, include_external=True, presets=[], system_status=fake_status)
    by_name = {m.name: m for m in models}

    # Borrar Qwen4-A con delete_companions=True NO debe borrar mm_shared porque Qwen4-B también lo usa
    freed, _ = mm.delete_local_model(cfg, by_name["Qwen4-A-Q4_K_M.gguf"], delete_companions=True, all_models=models)
    assert freed == 600
    assert not m_a.exists()
    assert mm_shared.exists()

    # Ahora solo queda Qwen4-B: al borrarlo con delete_companions=True sí libera mm_shared
    models2, _ = mm.scan_local_models(cfg, include_external=True, presets=[], system_status=fake_status)
    by_name2 = {m.name: m for m in models2}
    freed2, _ = mm.delete_local_model(cfg, by_name2["Qwen4-B-Q4_K_M.gguf"], delete_companions=True, all_models=models2)
    assert freed2 == 600 + 600
    assert not m_b.exists()
    assert not mm_shared.exists()

    # Verificar que eliminar un symlink no borra el archivo original
    orig = ext_dir / "RealExt.gguf"
    orig.write_bytes(b"keep-me" * 20)
    ext_model = mm.LocalModel(
        uid="bmoe:orig",
        name=orig.name,
        backend="bmoe",
        model_ref=orig.name,
        primary_path=orig,
        all_paths=[orig],
        companion_paths=[],
        size_bytes=orig.stat().st_size,
        companion_bytes=0,
        source="external",
        source_label="Externo",
        preset_keys=[],
    )
    linked = mm.link_external_model_to_project(cfg, ext_model, "bmoe")
    assert linked.is_symlink()
    link_model = mm.LocalModel(
        uid=f"bmoe:{linked}",
        name=linked.name,
        backend="bmoe",
        model_ref=linked.name,
        primary_path=linked,
        all_paths=[linked],
        companion_paths=[],
        size_bytes=0,
        companion_bytes=0,
        source="project",
        source_label="Proyecto",
        preset_keys=[],
        is_symlink=True,
    )
    mm.delete_local_model(cfg, link_model, delete_companions=True, all_models=[link_model])
    assert not linked.exists()
    assert orig.exists()


def test_active_model_delete_blocked_unless_stop_requested(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    m_path = cfg.bmoe_models_dir / "ActiveModel.gguf"
    m_path.write_bytes(b"active" * 50)
    active_m = mm.LocalModel(
        uid=f"bmoe:{m_path}",
        name=m_path.name,
        backend="bmoe",
        model_ref=m_path.name,
        primary_path=m_path,
        all_paths=[m_path],
        companion_paths=[],
        size_bytes=m_path.stat().st_size,
        companion_bytes=0,
        source="project",
        source_label="Proyecto",
        preset_keys=[],
        is_active=True,
    )
    monkeypatch.setattr(mm, "get_system_status", lambda _cfg: {"running": True})
    with pytest.raises(RuntimeError, match="cargado actualmente"):
        mm.delete_local_model(cfg, active_m, stop_if_active=False, all_models=[active_m])
    assert m_path.exists()


def test_delete_local_model_prunes_dsh_and_opencode_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    m_path = cfg.bmoe_models_dir / "Qwen4-A-Q4_K_M.gguf"
    m_path.write_bytes(b"modelA" * 100)
    model = mm.LocalModel(
        uid=f"bmoe:{m_path}",
        name=m_path.name,
        backend="bmoe",
        model_ref=m_path.name,
        primary_path=m_path,
        all_paths=[m_path],
        companion_paths=[],
        size_bytes=m_path.stat().st_size,
        companion_bytes=0,
        source="project",
        source_label="Proyecto",
        preset_keys=[],
    )

    dsh_path = cfg.dsh_settings_file
    assert dsh_path is not None
    dsh_path.parent.mkdir(parents=True, exist_ok=True)
    dsh_path.write_text(
        "agent-default-model:\n"
        "  provider: asistenteiacode\n"
        "  model: Qwen4-A-Q4_K_M.gguf\n"
        "  reasoningEffort: high\n"
        "llm-pi-ai:\n"
        "  providers:\n"
        "    asistenteiacode:\n"
        "      displayName: AsistenteIA Code (local)\n"
        "      baseURL: http://127.0.0.1:5050/v1\n"
        "      models:\n"
        "        - id: Qwen4-A-Q4_K_M.gguf\n"
        "          name: Deleted model\n"
        "          input:\n"
        "            - text\n"
        "          reasoningEfforts:\n"
        '            "off": "off"\n'
        "        - id: KeepModel.gguf\n"
        "          name: Keep model\n"
        "          input:\n"
        "            - text\n"
        "    otro:\n"
        "      models:\n"
        "        - id: KeepOther.gguf\n",
        encoding="utf-8",
    )

    oc_path = cfg.opencode_config_file
    assert oc_path is not None
    oc_path.parent.mkdir(parents=True, exist_ok=True)
    oc_path.write_text(
        json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "providers": {
                    "asistenteiacode": {
                        "models": {
                            "Qwen4-A-Q4_K_M.gguf": {"name": "Deleted model"},
                            "KeepModel.gguf": {"name": "Keep model"},
                        }
                    },
                    "otro": {"models": {"KeepOther.gguf": {"name": "Keep other"}}},
                },
                "model": "asistenteiacode/Qwen4-A-Q4_K_M.gguf",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    freed, deleted = mm.delete_local_model(cfg, model, all_models=[model])
    assert freed == 600
    assert deleted == [m_path]
    assert not m_path.exists()

    oc_after = json.loads(oc_path.read_text(encoding="utf-8"))
    oc_models = oc_after["providers"]["asistenteiacode"]["models"]
    assert "Qwen4-A-Q4_K_M.gguf" not in oc_models
    assert "KeepModel.gguf" in oc_models
    assert oc_after["model"] == "asistenteiacode/KeepModel.gguf"
    assert "KeepOther.gguf" in oc_after["providers"]["otro"]["models"]
    assert (oc_path.parent / (oc_path.name + ".bak-asistenteiacode")).exists()

    parse = subprocess.run(
        [
            "/usr/bin/python3",
            "-c",
            "import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))))",
            str(dsh_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert parse.returncode == 0, parse.stderr
    dsh_after = json.loads(parse.stdout)
    dsh_models = dsh_after["llm-pi-ai"]["providers"]["asistenteiacode"]["models"]
    assert [m["id"] for m in dsh_models] == ["KeepModel.gguf"]
    assert [m["id"] for m in dsh_after["llm-pi-ai"]["providers"]["otro"]["models"]] == ["KeepOther.gguf"]
    assert dsh_after["agent-default-model"]["model"] == "KeepModel.gguf"
    assert (dsh_path.parent / (dsh_path.name + ".bak-asistenteiacode")).exists()


def test_prune_model_from_clients_maps_strata_served_id(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    strata_path = cfg.strata_dirs[0] / "Strata-data/models/qwen4-35b-a3b/Qwen4-35B-A3B-Compact.strata"
    strata_model = mm.LocalModel(
        uid=f"strata:{strata_path}",
        name=strata_path.name,
        backend="strata",
        model_ref="qwen4-35b-a3b:Compact",
        primary_path=strata_path,
        all_paths=[strata_path],
        companion_paths=[],
        size_bytes=0,
        companion_bytes=0,
        source="project",
        source_label="Proyecto · Strata",
        preset_keys=["strata-qwen4"],
        strata_family="qwen4-35b-a3b",
    )

    dsh_path = cfg.dsh_settings_file
    assert dsh_path is not None
    dsh_path.parent.mkdir(parents=True, exist_ok=True)
    dsh_path.write_text(
        "llm-pi-ai:\n"
        "  providers:\n"
        "    asistenteiacode:\n"
        "      models:\n"
        "        - id: qwen4-35b-a3b-compact\n"
        "          name: Compact\n"
        "        - id: KeepModel.gguf\n",
        encoding="utf-8",
    )
    oc_path = cfg.opencode_config_file
    assert oc_path is not None
    oc_path.parent.mkdir(parents=True, exist_ok=True)
    oc_path.write_text(
        json.dumps(
            {
                "providers": {
                    "asistenteiacode": {
                        "models": {
                            "qwen4-35b-a3b-compact": {"name": "Compact"},
                            "KeepModel.gguf": {"name": "Keep"},
                        }
                    }
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    result = mm.prune_model_from_clients(cfg, strata_model)
    assert result["dsh"] == ["qwen4-35b-a3b-compact"]
    assert result["opencode"] == ["qwen4-35b-a3b-compact"]
    assert "qwen4-35b-a3b-compact" not in oc_path.read_text(encoding="utf-8")
    assert "KeepModel.gguf" in oc_path.read_text(encoding="utf-8")
    assert "id: qwen4-35b-a3b-compact" not in dsh_path.read_text(encoding="utf-8")
    assert "id: KeepModel.gguf" in dsh_path.read_text(encoding="utf-8")


def test_catalog_selection_persists_and_deleted_model_is_remembered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    assert cfg.catalog_selection_file is not None
    assert mm.load_catalog_selection(cfg) == []

    key = "project:bmoe:Qwen4-35B-A3B-Q4_K_M.gguf"
    keys = mm.set_catalog_entry_selected(cfg, key, True)
    assert keys == [key]
    assert mm.load_catalog_selection(cfg) == [key]
    assert cfg.catalog_selection_file.is_file()

    entries = mm.build_project_catalog(cfg, include_bmoe_remote=False, local_models=[])
    entry = next(e for e in entries if mm.catalog_entry_key(e) == key)
    assert entry.selected is True
    assert all(not e.selected for e in entries if e is not entry)

    # Al borrar un modelo se marca automáticamente en la selección para poder re-descargarlo después.
    m_path = cfg.bmoe_models_dir / "Qwen4-35B-A3B-Q4_K_M.gguf"
    m_path.write_bytes(b"model" * 50)
    model = mm.LocalModel(
        uid=f"bmoe:{m_path}",
        name=m_path.name,
        backend="bmoe",
        model_ref=m_path.name,
        primary_path=m_path,
        all_paths=[m_path],
        companion_paths=[],
        size_bytes=m_path.stat().st_size,
        companion_bytes=0,
        source="project",
        source_label="Proyecto",
        preset_keys=["bmoe-qwen4-64k"],
    )
    mm.delete_local_model(cfg, model, all_models=[model])
    after = mm.load_catalog_selection(cfg)
    assert key in after
    assert "remote:bmoe:Qwen4-35B-A3B-Q4_K_M.gguf" in after

    mm.set_catalog_entry_selected(cfg, key, False)
    assert key not in mm.load_catalog_selection(cfg)


def test_common_sh_resolves_extra_litert_dirs(tmp_path: Path) -> None:
    ext_dir = tmp_path / "ext_litert"
    ext_dir.mkdir(parents=True, exist_ok=True)
    lit = ext_dir / "external-demo.litertlm"
    lit.write_bytes(b"litert")
    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{ROOT}/lib/common.sh"; EXTRA_LITERT_DIRS="{ext_dir}" resolve_model_spec "external-demo.litertlm" litert',
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("litert|external-demo.litertlm|")


def test_hf_search_inspect_catalog_and_resumable_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload_bytes = b"GGUF-DEMO-MODEL-DATA" * 128
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    mm_bytes = b"GGUF-MMPROJ-DATA" * 64

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send_json(self, obj: object) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_HEAD(self) -> None:
            if self.path.endswith("Demo-Q4_K_M.gguf"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
            elif self.path.endswith("mmproj-Demo-f16.gguf"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(mm_bytes)))
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

        def do_GET(self) -> None:
            if self.path.startswith("/api/models?"):
                self._send_json(
                    [
                        {
                            "id": "org/DemoCoder-GGUF",
                            "downloads": 42000,
                            "likes": 310,
                            "lastModified": "2026-12-01T10:00:00Z",
                            "tags": ["gguf", "text-generation"],
                            "pipeline_tag": "text-generation",
                        }
                    ]
                )
            elif self.path == "/api/models/org/DemoCoder-GGUF?blobs=true":
                self._send_json(
                    {
                        "id": "org/DemoCoder-GGUF",
                        "siblings": [
                            {"rfilename": "Demo-Q4_K_M.gguf", "size": len(payload_bytes)},
                            {"rfilename": "mmproj-Demo-f16.gguf", "size": len(mm_bytes)},
                        ],
                    }
                )
            elif self.path == "/api/models/org/DemoEXL3?blobs=true":
                self._send_json({"id": "org/DemoEXL3", "siblings": []})
            elif self.path == "/api/models/org/DemoEXL3/refs":
                self._send_json({"branches": [{"name": "4.0bpw"}]})
            elif self.path == "/api/models/org/DemoEXL3/revision/4.0bpw?blobs=true":
                self._send_json({"siblings": [{"rfilename": "model.safetensors", "size": 2048}]})
            elif self.path == "/catalog.json":
                self._send_json(
                    [
                        {
                            "id": "demo-remote-q4",
                            "title": "DemoRemote",
                            "quant": "Q4_K_M",
                            "blurb": "Modelo catálogo remoto",
                            "files": [
                                {
                                    "name": "Demo-Q4_K_M.gguf",
                                    "bytes": len(payload_bytes),
                                    "sha256": payload_sha,
                                    "url": f"http://127.0.0.1:{server.server_port}/org/DemoCoder-GGUF/resolve/main/Demo-Q4_K_M.gguf",
                                }
                            ],
                        }
                    ]
                )
            elif self.path.endswith("Demo-Q4_K_M.gguf"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
            elif self.path.endswith("mmproj-Demo-f16.gguf"):
                self.send_response(200)
                self.send_header("Content-Length", str(len(mm_bytes)))
                self.end_headers()
                self.wfile.write(mm_bytes)
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), MockHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        api_base = f"http://127.0.0.1:{server.server_port}"
        cfg = _isolated_cfg(tmp_path, monkeypatch, api_base=api_base)

        repos = mm.search_hf_models(cfg, "DemoCoder", format_filter="gguf")
        assert len(repos) == 1
        assert repos[0].repo_id == "org/DemoCoder-GGUF"

        variants = mm.inspect_hf_repo(cfg, "org/DemoCoder-GGUF")
        assert len(variants) == 1
        assert variants[0].label == "Demo-Q4_K_M.gguf"
        assert len(variants[0].mmproj_files) == 1

        exl_variants = mm.inspect_hf_repo(cfg, "org/DemoEXL3")
        assert len(exl_variants) == 1
        assert exl_variants[0].backend_hint == "tabby"
        assert exl_variants[0].branch == "4.0bpw"

        cat = mm.build_project_catalog(cfg, include_bmoe_remote=True, local_models=[])
        remote_entry = next(e for e in cat if e.id == "demo-remote-q4")
        assert remote_entry.source_kind == "bmoe_remote"

        specs = mm.build_hf_download_specs(cfg, "org/DemoCoder-GGUF", variants[0], target_backend="bmoe", include_mmproj=True)
        # Añadir SHA esperado al spec principal para probar verificación SHA-256
        specs[0].expected_sha256 = payload_sha

        dm = mm.DownloadManager()
        job = dm.start_download("Demo Download", "bmoe", specs)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            cur = dm.list_jobs()[0]
            if cur.status in ("done", "error", "cancelled"):
                break
            time.sleep(0.05)

        final_job = dm.list_jobs()[0]
        assert final_job.status == "done", final_job.error
        assert (cfg.bmoe_models_dir / "Demo-Q4_K_M.gguf").read_bytes() == payload_bytes
        assert (cfg.bmoe_mmproj_dir / "mmproj-Demo-f16.gguf").read_bytes() == mm_bytes
        assert not (cfg.bmoe_models_dir / "Demo-Q4_K_M.gguf.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_hf_search_enriches_size_fit_and_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gib = 1024**3
    import struct

    def gguf_header(arch: str = "qwen3") -> bytes:
        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
        key = b"general.architecture"
        blob += struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
        val = arch.encode("utf-8")
        blob += struct.pack("<Q", len(val)) + val
        return blob

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def _send_json(self, obj: object) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.startswith("/api/models?"):
                self._send_json(
                    [
                        {
                            "id": "org/DemoFit-GGUF",
                            "downloads": 100,
                            "likes": 5,
                            "lastModified": "2026-12-01T10:00:00Z",
                            "tags": ["gguf", "license:apache-2.0"],
                            "pipeline_tag": "text-generation",
                            "gated": True,
                        }
                    ]
                )
            elif self.path == "/api/models/org/DemoFit-GGUF?blobs=true":
                self._send_json(
                    {
                        "id": "org/DemoFit-GGUF",
                        "siblings": [
                            {"rfilename": "Demo-Q4_K_M.gguf", "size": 8 * gib},
                            {"rfilename": "Demo-Q2_K.gguf", "size": 2 * gib},
                            {"rfilename": "mmproj-Demo-f16.gguf", "size": 512 * 1024**2},
                        ],
                    }
                )
            elif self.path.endswith("Demo-Q2_K.gguf"):
                raw = gguf_header("qwen3")
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), MockHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        api_base = f"http://127.0.0.1:{server.server_port}"
        cfg = _isolated_cfg(tmp_path, monkeypatch, api_base=api_base)
        results = mm.search_hf_models(
            cfg,
            "DemoFit",
            format_filter="gguf",
            system_status={
                "vram_total_mb": 8188,
                "ram_total_mb": 15816,
                "disk_free_bytes": 100 * gib,
            },
        )
        assert len(results) == 1
        r = results[0]
        assert r.size_bytes == 2 * gib
        assert r.variant_count == 2
        assert r.best_variant_label == "Demo-Q2_K.gguf"
        assert r.recommended_variant_label == "Demo-Q4_K_M.gguf"
        assert r.recommended_variant_bytes == 8 * gib
        assert r.fit_level == "gpu"
        assert r.fit_label == "100% GPU ⚡"
        assert r.gated is True
        assert r.license == "apache-2.0"
        assert r.engines == ["bmoe", "llama"]
        assert r.format_verified is True
        assert r.architecture == "qwen3"
        assert r.quantization == "Q2_K"
        assert r.runnable is True
    finally:
        server.shutdown()
        server.server_close()


def test_hf_variant_engine_choices_and_hardware_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    gib = 1024**3
    gguf_variant = mm.HFDownloadVariant(
        label="Demo-Q4_K_M.gguf",
        backend_hint="bmoe",
        total_bytes=4 * gib,
        files=[{"rfilename": "Demo-Q4_K_M.gguf", "size": 4 * gib}],
        branch="main",
        fit_level="gpu",
        fit_label="100% GPU ⚡",
        fit_hint="Cabe en VRAM",
        engines=["bmoe", "llama"],
    )
    specs_bmoe = mm.build_hf_download_specs(cfg, "org/Demo", gguf_variant, target_backend="bmoe", include_mmproj=False)
    specs_llama = mm.build_hf_download_specs(cfg, "org/Demo", gguf_variant, target_backend="llama", include_mmproj=False)
    assert specs_bmoe[0].dest_path == cfg.bmoe_models_dir / "Demo-Q4_K_M.gguf"
    assert specs_llama[0].dest_path == cfg.llama_models_dir / "Demo-Q4_K_M.gguf"
    with pytest.raises(ValueError, match="no puede ejecutar"):
        mm.build_hf_download_specs(cfg, "org/Demo", gguf_variant, target_backend="tabby", include_mmproj=False)

    tabby_variant = mm.HFDownloadVariant(
        label="Rama @4.0bpw",
        backend_hint="tabby",
        total_bytes=8 * gib,
        files=[{"rfilename": "model.safetensors", "size": 8 * gib}],
        branch="4.0bpw",
        fit_level="hybrid",
        fit_label="GPU + RAM",
        fit_hint="Híbrido",
        engines=["tabby"],
    )
    with pytest.raises(ValueError, match="no puede ejecutar"):
        mm.build_hf_download_specs(cfg, "org/DemoEXL", tabby_variant, target_backend="bmoe", include_mmproj=False)
    specs_tabby = mm.build_hf_download_specs(cfg, "org/DemoEXL", tabby_variant, target_backend="tabby", include_mmproj=False)
    assert specs_tabby[0].dest_path == cfg.tabby_models_dir / "DemoEXL-4.0bpw" / "model.safetensors"

    status = {"vram_total_mb": 8188, "ram_total_mb": 15816, "disk_free_bytes": 100 * gib}
    d_gpu = mm.recommended_runtime_defaults(status, backend="bmoe", model_bytes=4 * gib, engines=["bmoe", "llama"])
    assert d_gpu["engine"] == "llama"
    assert d_gpu["ctx"] == 65536
    assert d_gpu["cache"] == "q8_0"
    assert d_gpu["fit_level"] == "gpu"

    d_big = mm.recommended_runtime_defaults(status, backend="bmoe", model_bytes=20 * gib, engines=["bmoe", "llama"])
    assert d_big["engine"] == "bmoe"
    assert d_big["ctx"] == 131072
    assert d_big["fit_level"] == "nvme"

    preset = {"key": "bmoe-qwen4-64k", "backend": "bmoe", "ctx": 65536, "cache": "k8v4"}
    d_preset = mm.recommended_runtime_defaults(
        status, backend="bmoe", model_bytes=20 * gib, engines=["bmoe", "llama"], preset=preset
    )
    assert d_preset["engine"] == "bmoe"
    assert d_preset["ctx"] == 65536
    assert d_preset["cache"] == "k8v4"

    d_forced = mm.recommended_runtime_defaults(
        status, backend="llama", model_bytes=20 * gib, engines=["bmoe", "llama"], force_engine=True
    )
    assert d_forced["engine"] == "llama"
    assert d_forced["ctx"] == 32768


def test_get_system_status_uses_live_served_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class ModelsHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "live-served-model"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), ModelsHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        cfg = _isolated_cfg(tmp_path, monkeypatch)
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        (cfg.state_dir / "active.env").write_text(
            f"ACTIVE_BACKEND=bmoe\n"
            f"ACTIVE_MODEL=stale.gguf\n"
            f"ACTIVE_SERVED_MODEL=qwen4-35b-a3b-compact\n"
            f"ACTIVE_HOST=127.0.0.1\n"
            f"ACTIVE_PORT={server.server_port}\n"
            f"ACTIVE_CTX=65536\n",
            encoding="utf-8",
        )
        st = mm.get_system_status(cfg)
        assert st["running"] is True
        assert st["running_model"] == "live-served-model"
        assert st["served_model"] == "live-served-model"
        assert st["active_served_model"] == "live-served-model"
        assert mm._active_served_id_for_clients(cfg) == "live-served-model"
    finally:
        server.shutdown()
        server.server_close()


def test_launch_opencode_terminal_mini_uses_standalone_and_survives_sync_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    (cfg.state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=bmoe\n"
        "ACTIVE_MODEL=Demo.gguf\n"
        "ACTIVE_SERVED_MODEL=Demo.gguf\n"
        "ACTIVE_HOST=127.0.0.1\n"
        "ACTIVE_PORT=5998\n",
        encoding="utf-8",
    )

    def fake_run(cmd, *args, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1))

    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, cmd, *args, **kwargs):
            captured["cmd"] = list(cmd)
            captured["kwargs"] = kwargs

        def poll(self):
            return None

    monkeypatch.setattr(mm, "_client_env", lambda: {"PATH": "/usr/bin:/bin"})
    monkeypatch.setattr(mm.subprocess, "run", fake_run)
    monkeypatch.setattr(mm.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        mm.shutil,
        "which",
        lambda name, path=None: {
            "opencode": "/usr/bin/opencode",
            "alacritty": "/usr/bin/alacritty",
        }.get(name),
    )

    ok, msg = mm.launch_opencode_client(cfg, mode="mini")
    assert ok, msg
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert cmd[:2] == ["/usr/bin/alacritty", "-e"]
    assert "--standalone" in cmd
    assert "mini" in cmd
    assert "-m" in cmd and "asistenteiacode/Demo.gguf" in cmd
    assert "Abriendo OpenCode (mini)" in msg


def test_download_cancel_removes_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"x" * (512 * 1024)

    class SlowHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                for off in range(0, len(payload), 16384):
                    self.wfile.write(payload[off : off + 16384])
                    self.wfile.flush()
                    time.sleep(0.03)
            except Exception:
                pass

    server = HTTPServer(("127.0.0.1", 0), SlowHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "slow.bin"
        spec = mm.DownloadFileSpec(
            name="slow.bin",
            url=f"http://127.0.0.1:{server.server_port}/slow.bin",
            dest_path=dest,
            expected_bytes=len(payload),
        )
        dm = mm.DownloadManager()
        job = dm.start_download("Slow download", "bmoe", [spec])
        part = Path(f"{dest}.part")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if part.is_file() and part.stat().st_size > 0:
                break
            time.sleep(0.05)
        assert part.is_file()

        dm.cancel_job(job.job_id)
        deadline = time.monotonic() + 5
        final_status = ""
        while time.monotonic() < deadline:
            cur = dm.list_jobs()[0]
            final_status = cur.status
            if cur.status in ("cancelled", "error", "done"):
                break
            time.sleep(0.05)
        assert final_status == "cancelled"
        assert not part.exists()
        assert not dest.exists()
    finally:
        server.shutdown()
        server.server_close()


def test_cleanup_partial_downloads_removes_orphans_and_empty_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    p1 = cfg.bmoe_models_dir / "a.gguf.part"
    p1.write_bytes(b"x" * 100)
    p2 = cfg.bmoe_mmproj_dir / "mmproj-x.gguf.part"
    p2.write_bytes(b"y" * 50)
    tabby_incomplete = cfg.tabby_models_dir / "incomplete-exl3"
    tabby_incomplete.mkdir()
    p3 = tabby_incomplete / "model.safetensors.part"
    p3.write_bytes(b"z" * 30)
    p4 = cfg.litert_models_dir / "foo.litertlm.part"
    p4.write_bytes(b"w" * 20)

    ext = tmp_path / "ext_downloads"
    ext.mkdir()
    p_ext = ext / "user.gguf.part"
    p_ext.write_bytes(b"e" * 10)
    mm.add_extra_local_dir(cfg, ext)

    freed, removed = mm.cleanup_partial_downloads(cfg)
    assert freed == 200
    assert set(removed) == {p1, p2, p3, p4}
    assert not p1.exists() and not p2.exists() and not p3.exists() and not p4.exists()
    assert not tabby_incomplete.exists()
    assert p_ext.exists()

    p_keep = cfg.bmoe_models_dir / "active.gguf.part"
    p_keep.write_bytes(b"k" * 7)
    freed_keep, removed_keep = mm.cleanup_partial_downloads(cfg, exclude_paths={p_keep})
    assert freed_keep == 0 and removed_keep == []
    assert p_keep.exists()

    freed2, removed2 = mm.cleanup_partial_downloads(cfg, include_external=True)
    assert freed2 == 10 + 7
    assert p_ext in removed2 and p_keep in removed2
    assert not p_ext.exists() and not p_keep.exists()


def test_download_history_persists_interrupted_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    hist = tmp_path / "download_history.json"
    dest = cfg.bmoe_models_dir / "ready.gguf"
    dest.write_bytes(b"abc123")
    spec = mm.DownloadFileSpec(
        name="ready.gguf",
        url="http://example.invalid/ready.gguf",
        dest_path=dest,
        expected_bytes=6,
    )
    dm = mm.DownloadManager(history_file=hist)
    dm.start_download("Ready", "bmoe", [spec])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if dm.list_jobs()[0].status == "done":
            break
        time.sleep(0.05)
    assert dm.list_jobs()[0].status == "done"
    assert hist.is_file()

    dm2 = mm.DownloadManager(history_file=hist)
    jobs2 = dm2.list_jobs()
    assert len(jobs2) == 1
    assert jobs2[0].status == "done"
    assert jobs2[0].result_path == str(dest)

    retried = dm2.retry_job(jobs2[0].job_id)
    assert retried is not None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        cur = dm2.list_jobs()[0]
        if cur.status in ("done", "error", "cancelled"):
            break
        time.sleep(0.05)
    assert dm2.list_jobs()[0].status == "done"
    assert dm2.clear_finished() == 1
    assert dm2.list_jobs() == []

    hist2 = tmp_path / "history_interrupted.json"
    hist2.write_text(
        json.dumps(
            {
                "version": 1,
                "jobs": [
                    {
                        "job_id": "old-1",
                        "title": "Interrupted",
                        "target_backend": "bmoe",
                        "status": "downloading",
                        "downloaded_bytes": 5,
                        "total_bytes": 6,
                        "files": [
                            {
                                "name": "ready.gguf",
                                "url": "http://example.invalid/ready.gguf",
                                "dest_path": str(dest),
                                "expected_bytes": 6,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    dm3 = mm.DownloadManager(history_file=hist2)
    jobs3 = dm3.list_jobs()
    assert len(jobs3) == 1
    assert jobs3[0].job_id == "old-1"
    assert jobs3[0].status == "interrupted"
    retried3 = dm3.retry_job("old-1")
    assert retried3 is not None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if dm3.list_jobs()[0].status == "done":
            break
        time.sleep(0.05)
    assert dm3.list_jobs()[0].status == "done"


def test_fit_classification_and_start_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    assert mm.classify_fit(4 * mm.GIB)[0] == "gpu"
    assert mm.classify_fit(10 * mm.GIB)[0] == "hybrid"
    assert mm.classify_fit(42 * mm.GIB)[0] == "nvme"
    assert mm.classify_fit(100 * mm.GIB)[0] == "heavy"

    cmd = mm.build_start_command(
        cfg,
        model_target="/tmp/custom.gguf",
        backend="bmoe",
        ctx=131072,
        cache="k8v4",
        effort="low",
        vision=False,
        sync_dsh=True,
        sync_opencode=True,
    )
    assert cmd == [
        str(cfg.cli_bin),
        "start",
        "/tmp/custom.gguf",
        "--engine",
        "bmoe",
        "--ctx",
        "131072",
        "--cache",
        "k8v4",
        "--effort",
        "low",
        "--no-vision",
        "--dsh",
        "--opencode",
    ]


def test_ia_models_cli_check_passes() -> None:
    proc = subprocess.run(
        [str(ROOT / "bin/ia-models"), "--check"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "gtk=4." in proc.stdout
    assert "adw=1." in proc.stdout


def _shell_env_for(cfg: mm.ManagerConfig, tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["HOME"] = str(tmp_path / "home")
    Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
    env["ASISTENTEIACODE_PROJECT_DIR"] = str(ROOT)
    env["ASISTENTEIACODE_STATE_DIR"] = str(cfg.state_dir)
    env["ASISTENTEIACODE_ENV_FILE"] = str(cfg.env_file)
    env["ASISTENTEIACODE_PID_FILE"] = str(tmp_path / "asistenteiacode.pid")
    env["ASISTENTEIACODE_LOG_FILE"] = str(tmp_path / "asistenteiacode.log")
    env["ASISTENTEIACODE_OPENCODE_CONFIG"] = str(tmp_path / "oc" / "opencode.json")
    env["ASISTENTEIACODE_SKIP_GLOBAL_ENGINE_CLEANUP"] = "1"
    env["ASISTENTEIACODE_ASISTENTEIA_DIR"] = str(tmp_path / "asistenteia")
    env["ASISTENTEIACODE_TABBY_DIR"] = str(cfg.tabby_dir)
    env["ASISTENTEIACODE_LLAMA_MODELS_DIR"] = str(cfg.llama_models_dir)
    env["ASISTENTEIACODE_BMOE_DATA_DIR"] = str(cfg.bmoe_data_dir)
    env["ASISTENTEIACODE_BMOE_MODELS_DIR"] = str(cfg.bmoe_models_dir)
    env["ASISTENTEIACODE_BMOE_MMPROJ_DIR"] = str(cfg.bmoe_mmproj_dir)
    env["ASISTENTEIACODE_STRATA_DATA_DIR"] = str(cfg.strata_dirs[0])
    env["ASISTENTEIACODE_LITERT_MODELS_DIR"] = str(cfg.litert_models_dir)
    env["ASISTENTEIACODE_EXTRA_GGUF_DIRS"] = ""
    env.pop("ASISTENTEIACODE_AUTO_STOP_ASISTENTE", None)
    return env


def test_classify_fluency_thresholds() -> None:
    lbl_gpu, lvl_gpu = mm.classify_fluency(45.0)
    lbl_hybrid, lvl_hybrid = mm.classify_fluency(20.0)
    lbl_slow, lvl_slow = mm.classify_fluency(5.0)
    assert "Muy fluido" in lbl_gpu and lvl_gpu == "gpu"
    assert "Fluido" in lbl_hybrid and lvl_hybrid == "hybrid"
    assert "lento" in lbl_slow.lower() and lvl_slow == "nvme"


def test_stream_chat_completion_sse_reasoning_think_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    seen_requests: list[dict[str, object]] = []

    class SSEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                seen_requests.append(json.loads(raw.decode("utf-8")))
            except Exception:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"reasoning_content": "Pensando "}}]},
                {"choices": [{"delta": {"content": "<think>oculto</think>Hola"}}]},
                {"choices": [{"delta": {"content": " mundo"}}]},
                {"choices": [], "usage": {"completion_tokens": 7}},
            ]
            for evt in events:
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.01)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), SSEHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        chunks: list[tuple[str, str, dict[str, object]]] = []
        stats = mm.stream_chat_completion(
            cfg,
            prompt="hola",
            system_prompt="Eres útil",
            temperature=0.4,
            max_tokens=128,
            host="127.0.0.1",
            port=server.server_port,
            on_chunk=lambda c, r, s: chunks.append((c, r, s)),
        )
    finally:
        server.shutdown()
        server.server_close()

    assert stats["content"] == "Hola mundo"
    assert stats["reasoning"] == "Pensando oculto"
    assert stats["tokens"] == 7
    assert stats["cancelled"] is False
    assert stats["ttft_s"] is not None and stats["ttft_s"] >= 0
    assert stats["total_s"] > 0
    assert stats["decode_tps"] > 0
    assert stats["fluency_level"] in ("gpu", "hybrid", "nvme")
    assert stats["fluency_label"]
    assert any(c for c, _r, _s in chunks), "Debe emitir fragmentos de contenido"
    assert any(r for _c, r, _s in chunks), "Debe emitir fragmentos de razonamiento"
    assert seen_requests, "El mock debe recibir la petición"
    body = seen_requests[0]
    assert body.get("stream") is True
    msgs = body.get("messages")
    assert isinstance(msgs, list) and msgs[0]["role"] == "system" and msgs[-1]["content"] == "hola"
    assert body.get("temperature") == 0.4
    assert body.get("max_tokens") == 128


def test_stream_chat_completion_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    cancel_event = threading.Event()

    class SlowSSEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                for i in range(200):
                    evt = {"choices": [{"delta": {"content": f" tok{i}"}}]}
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.02)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

    server = HTTPServer(("127.0.0.1", 0), SlowSSEHandler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    result: dict[str, object] = {}

    def on_chunk(c_delta: str, _r_delta: str, _stats: dict[str, object]) -> None:
        if c_delta:
            cancel_event.set()

    def worker() -> None:
        try:
            result.update(
                mm.stream_chat_completion(
                    cfg,
                    prompt="cuenta hasta el infinito",
                    host="127.0.0.1",
                    port=server.server_port,
                    on_chunk=on_chunk,
                    cancel_event=cancel_event,
                )
            )
        except Exception as exc:  # pragma: no cover - diagnóstico
            result["error"] = str(exc)

    try:
        th = threading.Thread(target=worker, daemon=True)
        th.start()
        th.join(timeout=10)
        assert not th.is_alive(), "La cancelación debe finalizar el stream"
    finally:
        server.shutdown()
        server.server_close()

    assert "error" not in result, result.get("error")
    assert result.get("cancelled") is True
    assert int(result.get("tokens") or 0) >= 1
    assert str(result.get("content") or "").strip() != ""


def test_ensure_single_local_model_slot_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    env = _shell_env_for(cfg, tmp_path)

    dummy = subprocess.Popen(["sleep", "30"])
    decoy = subprocess.Popen(["bash", "-c", 'exec -a "bmoe-server --port 5996" sleep 30'])
    try:
        pid_file = Path(env["ASISTENTEIACODE_PID_FILE"])
        pid_file.write_text(f"{dummy.pid}\n", encoding="utf-8")
        time.sleep(0.2)

        proc = subprocess.run(
            [
                "bash",
                "-c",
                f'source "{ROOT}/lib/common.sh"; ensure_single_local_model_slot 127.0.0.1 5997 0; echo "slot_ok"',
            ],
            capture_output=True,
            text=True,
            timeout=25,
            cwd=ROOT,
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert "slot_ok" in proc.stdout

        deadline = time.monotonic() + 5
        while dummy.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert dummy.poll() is not None, "Debe detenerse el proceso previo del PID_FILE"
        assert not pid_file.exists(), "Debe limpiarse el PID_FILE tras detener el servidor previo"
        assert decoy.poll() is None, "Con SKIP_GLOBAL_ENGINE_CLEANUP=1 no debe matar motores de otros puertos"
    finally:
        for p in (dummy, decoy):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()


def test_start_lock_serializes_and_recovers_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    env = _shell_env_for(cfg, tmp_path)
    fake_model = cfg.llama_models_dir / "FakeModel-Q4_K_M.gguf"
    fake_model.write_bytes(b"GGUF" * 16)
    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    lock_dir = state_dir / "start.lock.d"

    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 5998))
    sock.listen(1)
    start_cmd = [
        str(ROOT / "bin/asistenteiacode"),
        "start",
        str(fake_model),
        "--engine",
        "llama",
        "--port",
        "5998",
        "--no-vision",
    ]
    try:
        # 1. Lock obsoleto (PID muerto) debe recuperarse de inmediato y liberarse al fallar el puerto ocupado.
        lock_dir.mkdir(parents=True, exist_ok=True)
        (lock_dir / "pid").write_text("999999\n", encoding="utf-8")
        proc = subprocess.run(start_cmd, capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
        out = proc.stdout + proc.stderr
        assert proc.returncode != 0
        assert "ya está en uso" in out, out
        assert not lock_dir.exists(), "El lock obsoleto debe eliminarse al terminar"

        # 2. Lock vivo: otro proceso lo mantiene 1s y start debe esperar antes de continuar.
        holder_script = (
            "import os, pathlib, shutil, sys, time\n"
            "lock = pathlib.Path(sys.argv[1])\n"
            "lock.mkdir(parents=True, exist_ok=True)\n"
            "(lock / 'pid').write_text(str(os.getpid()), encoding='utf-8')\n"
            "time.sleep(1.0)\n"
            "shutil.rmtree(lock, ignore_errors=True)\n"
        )
        holder = subprocess.Popen([sys.executable, "-c", holder_script, str(lock_dir)])
        try:
            deadline = time.monotonic() + 5
            while not (lock_dir / "pid").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert (lock_dir / "pid").exists(), "El holder debe crear el lock"
            t0 = time.monotonic()
            proc2 = subprocess.run(start_cmd, capture_output=True, text=True, timeout=45, cwd=ROOT, env=env)
            elapsed = time.monotonic() - t0
            out2 = proc2.stdout + proc2.stderr
            assert proc2.returncode != 0
            assert "ya está en uso" in out2, out2
            assert elapsed >= 0.8, f"Debió esperar el lock vivo (elapsed={elapsed:.2f}s)"
            assert not lock_dir.exists(), "El lock debe quedar liberado al finalizar"
        finally:
            if holder.poll() is None:
                holder.terminate()
                try:
                    holder.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    holder.kill()
    finally:
        sock.close()


def test_opencode_sync_all_set_default_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    env = _shell_env_for(cfg, tmp_path)

    (cfg.llama_models_dir / "ExtraLlama-Q4_K_M.gguf").write_bytes(b"x" * 64)
    (cfg.state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=bmoe\n"
        "ACTIVE_MODEL=Qwen4-35B-A3B-Q4_K_M.gguf\n"
        "ACTIVE_PRESET=bmoe-qwen4\n"
        "ACTIVE_HOST=127.0.0.1\n"
        "ACTIVE_PORT=5050\n"
        "ACTIVE_CTX=131072\n"
        "ACTIVE_EFFORT=low\n"
        "ACTIVE_TOOLS=true\n"
        "ACTIVE_CACHE=k8v4\n"
        "ACTIVE_CPU_MOE_SPLIT=0\n"
        "ACTIVE_LITERT_BACKEND=gpu\n"
        "ACTIVE_SERVED_MODEL=Qwen4-35B-A3B-Q4_K_M.gguf\n"
        "ACTIVE_MTP=off\n"
        "ACTIVE_VISION=no\n",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            "bash",
            "-c",
            f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/opencode.sh"; '
            "opencode_sync --all --set-default --dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    provider = data["providers"]["asistenteiacode"]
    models = provider["models"]
    assert data["model"] == "asistenteiacode/Qwen4-35B-A3B-Q4_K_M.gguf"
    assert "Qwen4-35B-A3B-Q4_K_M.gguf" in models
    assert "[bmoe]" in models["Qwen4-35B-A3B-Q4_K_M.gguf"]["name"]
    assert "ExtraLlama-Q4_K_M.gguf" in models
    assert provider["settings"]["baseURL"] == "http://127.0.0.1:5050/v1"
    assert not Path(env["ASISTENTEIACODE_OPENCODE_CONFIG"]).exists(), "--dry-run no debe escribir el config"


def test_dsh_android_no_llm_webapp_dry_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _isolated_cfg(tmp_path, monkeypatch)
    env = _shell_env_for(cfg, tmp_path)
    proc = subprocess.run(
        [str(ROOT / "bin/dsh-android"), "--no-llm", "--webapp", "--dry-run"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=ROOT,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "skip_llm=1" in proc.stdout, proc.stdout
    assert "needs_start=0" in proc.stdout, proc.stdout
    assert "webapp=1" in proc.stdout, proc.stdout
    assert "profile=android-studio" in proc.stdout, proc.stdout
