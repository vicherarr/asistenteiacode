"""Tests unitarios para asistenteiacode (CLI, TabbyAPI, llama.cpp, Strata, OpenCode V2, bench y LiteRT)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

import litert_openai_server as los  # noqa: E402


def _make_fake_tabby_model(tabby_dir: Path, name: str, with_ngram: bool = False) -> None:
    mdir = tabby_dir / "models" / name
    mdir.mkdir(parents=True, exist_ok=True)
    header = b'{"weight":{"dtype":"I16","shape":[1,1],"data_offsets":[0,2]}}'
    (mdir / "model-00001-of-00001.safetensors").write_bytes(
        len(header).to_bytes(8, "little") + header + b"\x00\x00"
    )
    if with_ngram:
        (mdir / "ngram_embedding.safetensors").write_bytes(b"stub")


def _write_fake_gguf(path: Path, arch: str, blocks: int = 0, experts: int = 0, tensor_names: list[str] | None = None) -> None:
    """Escribe un archivo GGUF v3 mínimo con metadatos de arquitectura y nombres de tensores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_names = tensor_names or []

    def p_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs: list[tuple[str, int, bytes]] = [("general.architecture", 8, p_str(arch))]
    if blocks > 0:
        kvs.append((f"{arch}.block_count", 4, struct.pack("<I", blocks)))
    if experts > 0:
        kvs.append((f"{arch}.expert_count", 4, struct.pack("<I", experts)))

    chunks = [struct.pack("<4sIQQ", b"GGUF", 3, len(tensor_names), len(kvs))]
    for k, vt, raw in kvs:
        chunks.append(p_str(k) + struct.pack("<I", vt) + raw)
    for tname in tensor_names:
        chunks.append(p_str(tname) + struct.pack("<IQIIQ", 1, 1, 0, 0, 0)[0:4] + struct.pack("<Q", 1) + struct.pack("<IQ", 0, 0))
    path.write_bytes(b"".join(chunks))


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    tabby_dir = tmp_path / "tabbyAPI"
    (tabby_dir / "venv" / "bin").mkdir(parents=True, exist_ok=True)
    (tabby_dir / "venv" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(tabby_dir / "venv" / "bin" / "python", 0o755)
    (tabby_dir / "main.py").write_text("# stub\n", encoding="utf-8")

    _make_fake_tabby_model(tabby_dir, "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8", with_ngram=True)
    _make_fake_tabby_model(tabby_dir, "Qwen3.5-9B-exl3-3.00bpw", with_ngram=False)

    litert_dir = tmp_path / "litert_models"
    litert_dir.mkdir(parents=True, exist_ok=True)
    (litert_dir / "gemma-4-E4B-it.litertlm").write_bytes(b"stub-litert")

    llama_models = tmp_path / "gguf_models"
    extra_gguf = tmp_path / "extra_gguf"
    _write_fake_gguf(
        extra_gguf / "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf",
        arch="qwen35moe",
        blocks=40,
        experts=256,
        tensor_names=["blk.0.ffn_gate_exps.weight"],
    )
    _write_fake_gguf(
        llama_models / "Qwen3.5-9B-UD-Q4_K_XL.gguf",
        arch="qwen35",
        blocks=32,
        experts=0,
        tensor_names=["blk.0.attn_q.weight"],
    )
    _write_fake_gguf(
        llama_models / "Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        arch="qwen4_moe",
        blocks=40,
        experts=256,
        tensor_names=["per_layer_token_embd.weight", "blk.40.nextn.hc_head_down.weight"],
    )
    (llama_models / "Qwen4-35B-A3B-UD-IQ2_XS-00002-of-00002.gguf").write_bytes(b"GGUF-shard2")

    fake_bin = tmp_path / "fake_engines"
    fake_bin.mkdir(parents=True, exist_ok=True)
    fake_llama = fake_bin / "llama-server"
    fake_llama.write_text("#!/bin/sh\necho 'version: b13043'\n", encoding="utf-8")
    os.chmod(fake_llama, 0o755)

    strata_marker = tmp_path / "strata_calls.log"
    fake_strata = fake_bin / "strata"
    fake_strata.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{strata_marker}'\necho 'strata 0.2.28'\n",
        encoding="utf-8",
    )
    os.chmod(fake_strata, 0o755)

    strata_data = tmp_path / "strata_data"
    (strata_data / "models").mkdir(parents=True, exist_ok=True)

    env_file = tmp_path / ".env"
    env_file.write_text(
        f"HOST=127.0.0.1\nPORT=5050\nDEFAULT_MODEL=qwen4\nDEFAULT_EFFORT=low\n"
        f"ASISTENTEIA_DIR={tmp_path / 'asist'}\n"
        f"TABBY_DIR={tabby_dir}\n"
        f"LITERT_PYTHON={sys.executable}\n"
        f"LITERT_MODELS_DIR={litert_dir}\n"
        f"LLAMA_SERVER_BIN={fake_llama}\n"
        f"LLAMA_MODELS_DIR={llama_models}\n"
        f"EXTRA_GGUF_DIRS={extra_gguf}\n"
        f"STRATA_BIN={fake_strata}\n"
        f"STRATA_DATA_DIR={strata_data}\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env.update({
        "ASISTENTEIACODE_ENV_FILE": str(env_file),
        "ASISTENTEIACODE_STATE_DIR": str(tmp_path / "state"),
        "ASISTENTEIACODE_PID_FILE": str(tmp_path / "asistenteiacode.pid"),
        "ASISTENTEIACODE_LOG_FILE": str(tmp_path / "asistenteiacode.log"),
        "ASISTENTEIACODE_OPENCODE_CONFIG": str(tmp_path / "opencode.json"),
        "ASISTENTEIACODE_ASISTENTEIA_DIR": str(tmp_path / "asist"),
        "ASISTENTEIACODE_TABBY_DIR": str(tabby_dir),
        "ASISTENTEIACODE_LITERT_PYTHON": sys.executable,
        "ASISTENTEIACODE_LITERT_MODELS_DIR": str(litert_dir),
        "ASISTENTEIACODE_LLAMA_DIR": str(tmp_path / "llama_dir"),
        "ASISTENTEIACODE_LLAMA_SERVER_BIN": str(fake_llama),
        "ASISTENTEIACODE_LLAMA_MODELS_DIR": str(llama_models),
        "ASISTENTEIACODE_EXTRA_GGUF_DIRS": str(extra_gguf),
        "ASISTENTEIACODE_STRATA_BIN": str(fake_strata),
        "ASISTENTEIACODE_STRATA_DATA_DIR": str(strata_data),
        "STRATA_CALLS_LOG": str(strata_marker),
    })
    return env


def test_write_tabby_config_qwen4_hybrid_and_efforts(tmp_path):
    env = _isolated_env(tmp_path)
    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    disk_dir = tmp_path / "kv_disk"
    env["ASISTENTEIACODE_TABBY_DISK_CACHE_DIR"] = str(disk_dir)
    script = f"""
    source "{ROOT}/lib/common.sh"
    source "{ROOT}/lib/tabby.sh"
    write_tabby_config "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" "127.0.0.1" "5050" "65536" "6,4" "yes" "qwen3_coder" "low" "196" "8" "1" "768"
    """
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    yml = (state_dir / "tabby-coding.yml").read_text(encoding="utf-8")
    assert "port: 5050" in yml
    assert "model_name: Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in yml
    assert 'cache_mode: "6,4"' in yml
    assert "chunk_size: 1024" in yml
    assert "ngram_ram: false" in yml
    assert "embed_stream_from_disk: true" in yml
    assert "vision: true" in yml
    assert "vision_offload: true" in yml
    assert "max_batch_size: 1" in yml
    assert "autosplit_reserve: [768]" in yml
    assert "cpu_moe_split_experts: 196" in yml
    assert "cpu_moe_threads: 8" in yml
    assert "cpu_moe_pinned_arena: false" in yml
    assert "tool_format: qwen3_coder" in yml
    assert "reasoning_effort: low" in yml
    assert "reasoning_budget_tokens: 1024" in yml
    assert "recurrent_checkpoint_interval_pp: 8192" in yml
    assert "sysmem_recurrent_cache: 256" in yml
    assert "sysmem_kv_cache: 256" in yml
    assert f"disk_cache_dir: {disk_dir}" in yml
    assert "disk_cache_size: 20480" in yml
    assert "disk_cache_flush_on_idle: true" in yml
    assert "sysmem_multimodal_cache: 64" in yml
    assert "enable_thinking" not in yml

    # Verificar preset extremo 256K: chunk_size=512, ckpt_pp=32768, vision=false.
    script_256 = f"""
    source "{ROOT}/lib/common.sh"
    source "{ROOT}/lib/tabby.sh"
    write_tabby_config "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" "127.0.0.1" "5050" "262144" "4,2" "no" "qwen3_coder" "low" "226" "8" "1" "768"
    """
    subprocess.run(["bash", "-c", script_256], env=env, capture_output=True, text=True, check=True)
    yml_256 = (state_dir / "tabby-coding.yml").read_text(encoding="utf-8")
    assert 'cache_mode: "4,2"' in yml_256
    assert "chunk_size: 512" in yml_256
    assert "recurrent_checkpoint_interval_pp: 32768" in yml_256
    assert "vision: false" in yml_256
    assert "cpu_moe_split_experts: 226" in yml_256
    assert "sysmem_recurrent_cache: 512" in yml_256
    assert "sysmem_kv_cache: 512" in yml_256
    assert "sysmem_multimodal_cache" not in yml_256

    # Verificar modo sin visión optimizado en 64K/128K: chunk_size=2048, sysmem=512/512, sin multimodal cache.
    script_novis = f"""
    source "{ROOT}/lib/common.sh"
    source "{ROOT}/lib/tabby.sh"
    write_tabby_config "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" "127.0.0.1" "5050" "131072" "6,4" "no" "qwen3_coder" "low" "202" "8" "1" "512"
    """
    subprocess.run(["bash", "-c", script_novis], env=env, capture_output=True, text=True, check=True)
    yml_nv = (state_dir / "tabby-coding.yml").read_text(encoding="utf-8")
    assert 'cache_mode: "6,4"' in yml_nv
    assert "chunk_size: 2048" in yml_nv
    assert "autosplit_reserve: [512]" in yml_nv
    assert "cpu_moe_split_experts: 202" in yml_nv
    assert "sysmem_recurrent_cache: 512" in yml_nv
    assert "sysmem_kv_cache: 512" in yml_nv
    assert "vision: false" in yml_nv
    assert "sysmem_multimodal_cache" not in yml_nv


def test_write_tabby_config_qwen35_effort_off(tmp_path):
    env = _isolated_env(tmp_path)
    env["ASISTENTEIACODE_TABBY_DISK_CACHE_DIR"] = ""
    env["ASISTENTEIACODE_TABBY_SYSMEM_KV_MB"] = "0"
    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    script = f"""
    source "{ROOT}/lib/common.sh"
    source "{ROOT}/lib/tabby.sh"
    write_tabby_config "Qwen3.5-9B-exl3-3.00bpw" "127.0.0.1" "5050" "32768" "Q8" "no" "qwen3_5" "off" "0" "0" "0" "96"
    """
    subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    yml = (state_dir / "tabby-coding.yml").read_text(encoding="utf-8")
    assert "enable_thinking: false" in yml
    assert "tool_format: qwen3_5" in yml
    assert "reasoning_budget_tokens" not in yml
    assert "sysmem_kv_cache: 0" in yml
    assert "disk_cache_dir" not in yml
    assert "embed_stream_from_disk" not in yml
    assert "cpu_moe_split_experts" not in yml


def test_llama_build_args_and_gguf_discovery(tmp_path):
    env = _isolated_env(tmp_path)
    llama_models = env["ASISTENTEIACODE_LLAMA_MODELS_DIR"]
    extra_gguf = env["ASISTENTEIACODE_EXTRA_GGUF_DIRS"]

    # 1) Descubrimiento excluye shards secundarios (-00002-of-00002.gguf).
    list_res = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; list_llama_models'],
        env=env, capture_output=True, text=True, check=True,
    )
    discovered = list_res.stdout.splitlines()
    assert any("Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf" in p for p in discovered)
    assert any("Qwen3.5-9B-UD-Q4_K_XL.gguf" in p for p in discovered)
    assert any("Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf" in p for p in discovered)
    assert not any("00002-of-00002" in p for p in discovered)

    # 2) Qwen3.6 MoE híbrido a 32K q8_0 con --n-cpu-moe 24 y threads=8/16.
    q36_path = f"{extra_gguf}/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"
    res_q36 = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/llama.sh"; llama_build_args "{q36_path}" "Qwen3.6" "127.0.0.1" "5050" "32768" "q8_0" "low" "24" "8" "2048" "auto"'],
        env=env, capture_output=True, text=True, check=True,
    )
    args_q36 = res_q36.stdout.splitlines()
    assert "--n-cpu-moe" in args_q36 and args_q36[args_q36.index("--n-cpu-moe") + 1] == "24"
    assert "-c" in args_q36 and args_q36[args_q36.index("-c") + 1] == "32768"
    assert "-ctk" in args_q36 and args_q36[args_q36.index("-ctk") + 1] == "q8_0"
    assert "--threads" in args_q36 and args_q36[args_q36.index("--threads") + 1] == "8"
    assert "--threads-batch" in args_q36 and args_q36[args_q36.index("--threads-batch") + 1] == "16"
    assert "--jinja" in args_q36
    assert "--reasoning-effort" in args_q36 and args_q36[args_q36.index("--reasoning-effort") + 1] == "low"
    assert "per_layer_token_embd=CPU" not in args_q36

    # 3) Qwen4 GGUF activa mmap + lazy-mode + PLE offload + MTP draft cuando está presente.
    q4_path = f"{llama_models}/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf"
    res_q4 = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/llama.sh"; llama_build_args "{q4_path}" "Qwen4" "127.0.0.1" "5050" "32768" "q8_0" "off" "24" "8" "2048" "auto"'],
        env=env, capture_output=True, text=True, check=True,
    )
    args_q4 = res_q4.stdout.splitlines()
    assert "--lazy-mode" in args_q4 and args_q4[args_q4.index("--lazy-mode") + 1] == "on"
    assert "-ot" in args_q4 and args_q4[args_q4.index("-ot") + 1] == "per_layer_token_embd=CPU"
    assert "--spec-type" in args_q4 and args_q4[args_q4.index("--spec-type") + 1] == "draft-mtp"
    assert "--reasoning" in args_q4 and args_q4[args_q4.index("--reasoning") + 1] == "off"

    # 4) Modelo denso 100% GPU (64K q8_0) nunca añade --n-cpu-moe.
    q35_path = f"{llama_models}/Qwen3.5-9B-UD-Q4_K_XL.gguf"
    res_q35 = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/llama.sh"; llama_build_args "{q35_path}" "Qwen3.5" "127.0.0.1" "5050" "65536" "q8_0" "high" "24" "8" "2048" "auto"'],
        env=env, capture_output=True, text=True, check=True,
    )
    args_q35 = res_q35.stdout.splitlines()
    assert "--n-cpu-moe" not in args_q35
    assert args_q35[args_q35.index("-c") + 1] == "65536"


def test_strata_build_launch_args_and_stop(tmp_path):
    env = _isolated_env(tmp_path)
    res_q4 = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/strata.sh"; strata_build_launch_args "qwen4-35b-a3b:Compact" "127.0.0.1" "5050" "65536" "int8" "low"'],
        env=env, capture_output=True, text=True, check=True,
    )
    args_q4 = res_q4.stdout.splitlines()
    assert args_q4[0] == "launch"
    assert "--family" in args_q4 and args_q4[args_q4.index("--family") + 1] == "qwen4-35b-a3b"
    assert "--model" in args_q4 and args_q4[args_q4.index("--model") + 1] == "Compact"
    assert "--context" in args_q4 and args_q4[args_q4.index("--context") + 1] == "65536"
    assert "--kv" in args_q4 and args_q4[args_q4.index("--kv") + 1] == "int8"
    assert "--ple" in args_q4 and args_q4[args_q4.index("--ple") + 1] == "q4"
    assert "--mtp" in args_q4 and args_q4[args_q4.index("--mtp") + 1] == "off"
    assert "--effort" in args_q4 and args_q4[args_q4.index("--effort") + 1] == "low"
    assert "--port" in args_q4 and args_q4[args_q4.index("--port") + 1] == "5050"
    assert "STRATA_RAM_KEEP_GIB=5.0" in args_q4
    assert "STRATA_PIN_BY_NEED=1" in args_q4
    assert "vram-reserve=1024" in args_q4
    assert "chunk=512" in args_q4
    assert "--no-tui" in args_q4 and "--yes" in args_q4 and "--restart" in args_q4

    res_ovr = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/strata.sh"; strata_build_launch_args "qwen4-35b-a3b:Compact" "127.0.0.1" "5050" "65536" "int8" "low" "on" "3.5" "256" "512"'],
        env=env, capture_output=True, text=True, check=True,
    )
    args_ovr = res_ovr.stdout.splitlines()
    assert args_ovr[args_ovr.index("--mtp") + 1] == "on"
    assert "STRATA_RAM_KEEP_GIB=3.5" in args_ovr
    assert "vram-reserve=256" in args_ovr
    assert "chunk=512" in args_ovr

    # Parada de servidor cuando el backend activo es Strata invoca `strata launch --stop`.
    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "active.env").write_text("ACTIVE_BACKEND=strata\nACTIVE_PORT=5050\n", encoding="utf-8")
    subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/strata.sh"; stop_server'],
        env=env, capture_output=True, text=True, check=True,
    )
    calls = Path(env["STRATA_CALLS_LOG"]).read_text(encoding="utf-8")
    assert "launch --stop" in calls


def test_strata_serve_profile_and_live_effort(tmp_path):
    env = _isolated_env(tmp_path)
    strata_data = Path(env["ASISTENTEIACODE_STRATA_DATA_DIR"])
    model_dir = strata_data / "models" / "qwen4-35b-a3b"
    model_dir.mkdir(parents=True, exist_ok=True)
    fake_model = model_dir / "Qwen4-35B-A3B-Compact.strata"
    fake_model.write_bytes(b"STRATA")

    launch_dir = tmp_path / "strata_launch"
    launch_dir.mkdir(parents=True, exist_ok=True)
    (launch_dir / "compact-64k.json").write_text(json.dumps({
        "exe": "component:strata-q4-lite/strata-q4-lite",
        "args": ["--model", str(fake_model), "--max-ctx", "65536", "--kv", "int8", "--vram-reserve", "128", "--chunk", "256"],
        "user_args": ["--vram-reserve", "128", "--chunk", "256"],
        "cwd": str(tmp_path),
        "model_name": "qwen4-35b-a3b-compact",
        "drafting": "off",
        "effort": "low",
        "thinking": "on",
    }), encoding="utf-8")

    env_p = dict(env)
    env_p["ASISTENTEIACODE_STRATA_LAUNCH_DIR"] = str(launch_dir)
    out_prof = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/strata.sh"; _strata_prepare_serve_profile "qwen4-35b-a3b:Compact" "127.0.0.1" "5050" "65536" "int8" "low" "off" "4.0" "512" "512"'],
        env=env_p, capture_output=True, text=True, check=True,
    ).stdout.strip()
    prof = json.loads(Path(out_prof).read_text(encoding="utf-8"))
    assert prof["reasoning_loop_recovery"] == "recover"
    assert prof["effort_position"] == "end"
    assert prof["reasoning_budget_tokens"] == 1024
    assert prof["args"][prof["args"].index("--chunk") + 1] == "512"
    assert prof["args"][prof["args"].index("--vram-reserve") + 1] == "512"
    assert prof["user_args"][prof["user_args"].index("--vram-reserve") + 1] == "512"
    assert prof["user_args"][prof["user_args"].index("--chunk") + 1] == "512"
    assert prof["open_browser"] is False

    # En effort=off no debe inyectar reasoning_budget_tokens=0 (que en Strata es ilimitado).
    subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; source "{ROOT}/lib/strata.sh"; _strata_prepare_serve_profile "qwen4-35b-a3b:Compact" "127.0.0.1" "5050" "65536" "int8" "off" "off" "4.0" "128" "512"'],
        env=env_p, capture_output=True, text=True, check=True,
    )
    prof_off = json.loads(Path(out_prof).read_text(encoding="utf-8"))
    assert prof_off["effort"] == "off"
    assert prof_off["thinking"] == "off"
    assert "reasoning_budget_tokens" not in prof_off

    # `asistenteiacode effort high` sobre Strata activo aplica POST /settings en vivo sin reiniciar.
    posted = []

    class _MockSettingsHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b-compact"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()
        def do_POST(self):
            if self.path == "/settings":
                ln = int(self.headers.get("Content-Length", "0"))
                posted.append(json.loads(self.rfile.read(ln).decode("utf-8")))
                body = json.dumps({"shared": True, "defaults": posted[-1].get("defaults", {})}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _MockSettingsHandler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        state_dir = Path(env_p["ASISTENTEIACODE_STATE_DIR"])
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "active.env").write_text(
            "ACTIVE_BACKEND=strata\nACTIVE_MODEL=qwen4-35b-a3b:Compact\nACTIVE_PRESET=strata-qwen4\n"
            f"ACTIVE_HOST=127.0.0.1\nACTIVE_PORT={port}\nACTIVE_CTX=131072\nACTIVE_EFFORT=low\n"
            "ACTIVE_TOOLS=true\nACTIVE_CACHE=int8\nACTIVE_CPU_MOE_SPLIT=0\nACTIVE_LITERT_BACKEND=gpu\n"
            "ACTIVE_SERVED_MODEL=qwen4-35b-a3b-compact\nACTIVE_MTP=off\n",
            encoding="utf-8",
        )
        r_eff = subprocess.run([str(ROOT / "bin" / "asistenteiacode"), "effort", "high"], env=env_p, capture_output=True, text=True, check=True)
        assert "en vivo en Strata" in r_eff.stdout
    finally:
        srv.shutdown()
        srv.server_close()

    assert posted == [{"defaults": {"reasoning_effort": "high", "reasoning_budget_tokens": 2048}}]
    assert not Path(env_p["STRATA_CALLS_LOG"]).exists()


def test_cli_models_effort_and_ide(tmp_path):
    env = _isolated_env(tmp_path)
    cli = str(ROOT / "bin" / "asistenteiacode")

    r_models = subprocess.run([cli, "models"], env=env, capture_output=True, text=True, check=True)
    assert "qwen4" in r_models.stdout
    assert "strata-qwen4" in r_models.stdout
    assert "llama-qwen3.6" in r_models.stdout
    assert "[listo]" in r_models.stdout

    r_eff = subprocess.run([cli, "effort", "high"], env=env, capture_output=True, text=True, check=True)
    assert "high" in r_eff.stdout
    assert "DEFAULT_EFFORT=high" in Path(env["ASISTENTEIACODE_ENV_FILE"]).read_text(encoding="utf-8")

    r_bad = subprocess.run([cli, "effort", "medium"], env=env, capture_output=True, text=True)
    assert r_bad.returncode != 0

    r_ide = subprocess.run([cli, "ide", "opencode"], env=env, capture_output=True, text=True, check=True)
    assert "asistenteiacode opencode sync" in r_ide.stdout


def test_opencode_sync_preserves_existing_providers_and_removes_cleanly(tmp_path):
    env = _isolated_env(tmp_path)
    oc_path = Path(env["ASISTENTEIACODE_OPENCODE_CONFIG"])
    oc_path.write_text(
        json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "autoupdate": False,
            "providers": {
                "tabbyapi": {
                    "name": "TabbyAPI (local · GPU)",
                    "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": "http://127.0.0.1:5000/v1", "apiKey": "keep"},
                    "models": {"Qwen3.5-9B-exl3-3.00bpw": {"name": "keep"}},
                }
            },
        }),
        encoding="utf-8",
    )

    cli = str(ROOT / "bin" / "asistenteiacode")
    subprocess.run([cli, "opencode", "sync", "--all"], env=env, capture_output=True, text=True, check=True)

    assert (tmp_path / "opencode.json.bak-asistenteiacode").exists()
    data = json.loads(oc_path.read_text(encoding="utf-8"))
    assert "tabbyapi" in data["providers"]
    assert data["providers"]["tabbyapi"]["settings"]["baseURL"] == "http://127.0.0.1:5000/v1"
    ac = data["providers"]["asistenteiacode"]
    assert ac["settings"]["baseURL"] == "http://127.0.0.1:5050/v1"
    assert ac["settings"]["timeout"] == 600000
    assert ac["package"] == "@opencode/ai/providers/openai-compatible"
    assert data["agent"]["title"] == {"disable": True}
    assert data["agent"]["summary"] == {"disable": True}
    assert data["compaction"] == {"auto": True, "background": False}
    assert "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in ac["models"]
    assert "Qwen3.5-9B-exl3-3.00bpw" in ac["models"]
    assert "gemma-4-E4B-it.litertlm" in ac["models"]
    assert "Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf" in ac["models"]

    q36 = ac["models"]["Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf"]
    assert q36["limit"] == {"context": 32768, "input": 28672, "output": 4096}
    assert q36["capabilities"]["reasoning"]["supported"] is True
    assert q36["compatibility"]["reasoningField"] == "reasoning_content"
    assert [v["id"] for v in q36["variants"]] == ["off", "low", "high", "xhigh"]
    q36_v = {v["id"]: v for v in q36["variants"]}
    assert q36_v["off"]["body"] == {"reasoning_effort": "none"}
    assert "reasoning_budget_tokens" not in q36_v["off"]["body"]
    assert q36_v["low"]["body"] == {"reasoning_effort": "low", "reasoning_budget_tokens": 1024}
    assert q36_v["high"]["body"] == {"reasoning_effort": "high", "reasoning_budget_tokens": 2048}
    # Con output=4096 se reserva >=1024 tokens para la respuesta final (xhigh capped a 3072).
    assert q36_v["xhigh"]["body"] == {"reasoning_effort": "xhigh", "reasoning_budget_tokens": 3072}

    q4 = ac["models"]["Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8"]
    q4_v = {v["id"]: v for v in q4["variants"]}
    assert q4_v["off"]["body"] == {"reasoning_effort": "off"}
    assert "reasoning_budget_tokens" not in q4_v["off"]["body"]

    q35 = ac["models"]["Qwen3.5-9B-exl3-3.00bpw"]
    q35_v = {v["id"]: v for v in q35["variants"]}
    assert q35_v["off"]["body"] == {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
    assert q35_v["xhigh"]["body"]["reasoning_budget_tokens"] == 3072

    r_st = subprocess.run([cli, "opencode", "status"], env=env, capture_output=True, text=True, check=True)
    assert "CONFIGURADO" in r_st.stdout

    subprocess.run([cli, "opencode", "remove"], env=env, capture_output=True, text=True, check=True)
    after = json.loads(oc_path.read_text(encoding="utf-8"))
    assert "asistenteiacode" not in after["providers"]
    assert "tabbyapi" in after["providers"]


def test_stop_and_stop_all_cleanup_isolated(tmp_path):
    env = _isolated_env(tmp_path)
    env["ASISTENTEIACODE_SKIP_SYSTEMD"] = "1"

    # Simula un proceso servidor con grupo propio (setsid) y un hijo vivo.
    proc = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"],
        start_new_session=True,
    )
    Path(env["ASISTENTEIACODE_PID_FILE"]).write_text(f"{proc.pid}\n{proc.pid}\n", encoding="utf-8")

    # Simula stop-assistant.sh y un binario ollama falso en PATH.
    asist_scripts = Path(env["ASISTENTEIACODE_ASISTENTEIA_DIR"]) / "scripts"
    asist_scripts.mkdir(parents=True, exist_ok=True)
    marker_asist = tmp_path / "asist_stopped"
    stop_sh = asist_scripts / "stop-assistant.sh"
    stop_sh.write_text(f"#!/bin/sh\ntouch '{marker_asist}'\n", encoding="utf-8")
    os.chmod(stop_sh, 0o755)

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    marker_ollama = tmp_path / "ollama_stopped"
    fake_ollama = fake_bin / "ollama"
    fake_ollama.write_text(
        f"#!/bin/sh\n"
        f"if [ \"$1\" = ps ]; then printf 'NAME ID\\nqwen36:latest abc\\n'; fi\n"
        f"if [ \"$1\" = stop ]; then printf '%s\\n' \"$2\" >> '{marker_ollama}'; fi\n",
        encoding="utf-8",
    )
    os.chmod(fake_ollama, 0o755)
    env["PATH"] = f"{fake_bin}:{env['PATH']}"

    cli = str(ROOT / "bin" / "asistenteiacode")
    res = subprocess.run([cli, "stop-all"], env=env, capture_output=True, text=True, check=True)
    assert "Todo detenido" in res.stdout
    proc.wait(timeout=5)
    assert not Path(env["ASISTENTEIACODE_PID_FILE"]).exists()
    assert marker_asist.exists()
    assert marker_ollama.read_text(encoding="utf-8").strip() == "qwen36:latest"


def test_bench_coding_against_mock_openai_server():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/v1/model":
                body = json.dumps({"id": "mock-qwen4"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/v1/models":
                # /v1/models lista varios modelos (como TabbyAPI); /v1/model debe tener prioridad.
                body = json.dumps({"object": "list", "data": [{"id": "Alpha-unrelated"}, {"id": "mock-qwen4"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            msgs = req.get("messages", [])
            if req.get("tools"):
                has_tool_result = any(m.get("role") == "tool" for m in msgs)
                if has_tool_result:
                    chunks = [
                        {"choices": [{"index": 0, "delta": {"reasoning_content": "verificado K9X4-STRATA-LLAMA-731"}, "finish_reason": None}]},
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_2", "type": "function", "function": {"name": "edit_file", "arguments": "{\"path\":\"src/auth_patch.py\",\"token\":\"K9X4-STRATA-LLAMA-731\"}"}}]}, "finish_reason": None}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "timings": {"prompt_n": 18, "prompt_per_second": 1500.0, "predicted_n": 24, "predicted_per_second": 64.0}, "usage": {"prompt_tokens": 1200, "completion_tokens": 24, "prompt_tokens_details": {"cached_tokens": 1152}, "completion_tokens_details": {"reasoning_tokens": 8}}},
                    ]
                else:
                    tpath = "src/auth.py" if any("auth.py" in str(m.get("content", "")) for m in msgs) else "src/auth_patch.py"
                    chunks = [
                        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": tpath})}}]}, "finish_reason": None}]},
                        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "timings": {"prompt_n": 1180, "prompt_per_second": 950.0, "predicted_n": 12, "predicted_per_second": 62.0}, "usage": {"prompt_tokens": 1180, "completion_tokens": 12}},
                    ]
            else:
                text = "K9X4-STRATA-LLAMA-731" if any("TOKEN_VERIFICACION" in str(m.get("content", "")) for m in msgs) else "def quicksort(arr): return arr"
                chunks = [
                    {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "timings": {"prompt_n": 1200, "prompt_per_second": 950.0, "predicted_n": 32, "predicted_per_second": 74.5}},
                ]

            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        res = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "bench_coding.py"), "--base-url", f"http://127.0.0.1:{port}/v1", "--recall-tokens", "1000", "--json"],
            capture_output=True, text=True, check=True,
        )
        out = json.loads(res.stdout)
        assert out["model"] == "mock-qwen4"
        assert out["decode_tps"] == 74.5
        assert out["prefill_tps"] == 950.0
        assert out["recall_ok"] is True
        assert out["tool_ok"] is True

        res_ag = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "bench_coding.py"), "--base-url", f"http://127.0.0.1:{port}/v1", "--agentic", "--recall-tokens", "1000", "--effort", "low", "--reasoning-budget", "1024", "--json"],
            capture_output=True, text=True, check=True,
        )
        ag = json.loads(res_ag.stdout)
        assert ag["mode"] == "agentic"
        assert ag["model"] == "mock-qwen4"
        assert ag["kv_hit_pct"] == 96.0
        assert ag["recall_ok"] is True
        assert ag["tool_ok"] is True
        assert ag["truncated"] is False
    finally:
        srv.shutdown()
        srv.server_close()


class _FakeConversation:
    def __init__(self, messages, tools, response, chunks):
        self.messages = messages
        self.tools = tools
        self._response = response
        self._chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def send_message(self, msg):
        return self._response

    def send_message_async(self, msg):
        for c in self._chunks:
            yield c


class _FakeEngine:
    def __init__(self, response=None, chunks=None):
        self.calls = []
        self._response = response or {"content": [{"type": "text", "text": "def ok(): return 1"}]}
        self._chunks = chunks or [
            {"content": [{"type": "text", "text": "def\u2581ok(): "}]},
            {"content": [{"type": "text", "text": "return 1"}]},
        ]

    def create_conversation(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeConversation(
            kwargs.get("messages"),
            kwargs.get("tools"),
            self._response,
            self._chunks,
        )

    def close(self):
        pass


def test_litert_openai_server_endpoints_and_tools():
    fake_engine = _FakeEngine(
        response={
            "content": [],
            "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}],
        }
    )
    app = los.create_app(
        model_path="/tmp/fake.litertlm",
        model_id="gemma-4-E4B-it.litertlm",
        backend="gpu",
        max_num_tokens=8192,
        engine_factory=lambda *a: fake_engine,
    )
    with TestClient(app) as client:
        assert client.get("/health").json()["model"] == "gemma-4-E4B-it.litertlm"
        models = client.get("/v1/models").json()
        assert models["data"][0]["id"] == "gemma-4-E4B-it.litertlm"

        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-E4B-it.litertlm",
                "messages": [
                    {"role": "system", "content": "Solo código."},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "lee a.py"},
                ],
                "tools": [{
                    "type": "function",
                    "function": {"name": "read_file", "parameters": {"type": "object"}},
                }],
                "stream": False,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["choices"][0]["finish_reason"] == "tool_calls"
        tc = body["choices"][0]["message"]["tool_calls"][0]
        assert tc["function"]["name"] == "read_file"
        assert json.loads(tc["function"]["arguments"]) == {"path": "a.py"}
        assert fake_engine.calls[0]["messages"][1]["role"] == "model"
        assert fake_engine.calls[0]["automatic_tool_calling"] is False

        r_stream = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemma-4-E4B-it.litertlm",
                "messages": [{"role": "user", "content": "hola"}],
                "stream": True,
            },
        )
        assert r_stream.status_code == 200
        assert "def ok(): " in r_stream.text
        assert "data: [DONE]" in r_stream.text


def test_opencode_strata_shortcut_and_wrapper(tmp_path):
    env = _isolated_env(tmp_path)
    cli = str(ROOT / "bin" / "asistenteiacode")
    wrapper = str(ROOT / "bin" / "opencode-strata")

    r_dry = subprocess.run([cli, "strata", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    out = r_dry.stdout.strip()
    assert "preset=strata-qwen4" in out
    assert "ctx=131072" in out
    assert "cache=int8" in out
    assert "mtp=off" in out
    assert "ram_keep=5.0" in out
    assert "vram_reserve=1024" in out
    assert "chunk=512" in out
    assert "mode=mini" in out
    assert "model=asistenteiacode/qwen4-35b-a3b-compact" in out

    # Aunque .env tenga valores antiguos, opencode-strata fuerza los óptimos.
    env_stale = dict(env)
    Path(env_stale["ASISTENTEIACODE_ENV_FILE"]).write_text(
        "HOST=127.0.0.1\nPORT=5050\nDEFAULT_MODEL=qwen4\nDEFAULT_EFFORT=low\n"
        "STRATA_MTP_MODE=on\nSTRATA_RAM_KEEP_GIB=4.5\n",
        encoding="utf-8",
    )
    r_wrap = subprocess.run(
        [wrapper, "--dry-run", "--tui", "--effort", "high", "-c"],
        env=env_stale, capture_output=True, text=True, check=True,
    )
    out_w = r_wrap.stdout.strip()
    assert "mtp=off" in out_w
    assert "ram_keep=5.0" in out_w
    assert "vram_reserve=1024" in out_w
    assert "chunk=512" in out_w
    assert "budget=2048" in out_w
    assert "effort=high" in out_w
    assert "mode=tui" in out_w

    # Con servidor Strata ya activo con la config ganadora, lanza opencode sin reiniciar y respeta flags `-c`.
    oc_bin_dir = tmp_path / "oc_bin"
    oc_bin_dir.mkdir(parents=True, exist_ok=True)
    oc_log = tmp_path / "oc_calls.log"
    fake_oc = oc_bin_dir / "opencode"
    fake_oc.write_text(
        f'#!/usr/bin/env bash\necho "$*" >> "{oc_log}"\n',
        encoding="utf-8",
    )
    fake_oc.chmod(0o755)

    class _MockStrataHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return
        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b-compact"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _MockStrataHandler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        env_live = dict(env)
        env_live["PATH"] = f"{oc_bin_dir}:{env_live['PATH']}"
        Path(env_live["ASISTENTEIACODE_ENV_FILE"]).write_text(
            f"HOST=127.0.0.1\nPORT={port}\nDEFAULT_MODEL=qwen4\nDEFAULT_EFFORT=low\n"
            + "\n".join(line for line in Path(env["ASISTENTEIACODE_ENV_FILE"]).read_text(encoding="utf-8").splitlines() if not line.startswith(("HOST=", "PORT=")))
            + "\n",
            encoding="utf-8",
        )
        state_dir = Path(env_live["ASISTENTEIACODE_STATE_DIR"])
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "active.env").write_text(
            "ACTIVE_BACKEND=strata\nACTIVE_MODEL=qwen4-35b-a3b:Compact\nACTIVE_PRESET=strata-qwen4\n"
            f"ACTIVE_HOST=127.0.0.1\nACTIVE_PORT={port}\nACTIVE_CTX=131072\nACTIVE_EFFORT=low\n"
            "ACTIVE_TOOLS=true\nACTIVE_CACHE=int8\nACTIVE_CPU_MOE_SPLIT=0\nACTIVE_LITERT_BACKEND=gpu\n"
            "ACTIVE_SERVED_MODEL=qwen4-35b-a3b-compact\nACTIVE_MTP=off\n",
            encoding="utf-8",
        )
        subprocess.run([wrapper, "-c"], env=env_live, capture_output=True, text=True, check=True)
        subprocess.run([cli, "opencode", "-c"], env=env_live, capture_output=True, text=True, check=True)
    finally:
        srv.shutdown()
        srv.server_close()

    oc_calls = [c for c in oc_log.read_text(encoding="utf-8").splitlines() if c != "reload"]
    assert len(oc_calls) == 2
    assert "mini -m asistenteiacode/qwen4-35b-a3b-compact -c" in oc_calls[0]
    assert "mini -m asistenteiacode/qwen4-35b-a3b-compact -c" in oc_calls[1]
    assert not Path(env["STRATA_CALLS_LOG"]).exists()


def test_opencode_strata_desktop_wrapper(tmp_path):
    env = _isolated_env(tmp_path)
    cli = str(ROOT / "bin" / "asistenteiacode")
    wrapper = str(ROOT / "bin" / "opencode-strata-desktop")

    # Sin opencode-desktop instalado devuelve error útil con el paquete CachyOS.
    env_missing = dict(env)
    env_missing["ASISTENTEIACODE_OPENCODE_DESKTOP_BIN"] = "none"
    r_miss = subprocess.run([wrapper], env=env_missing, capture_output=True, text=True)
    assert r_miss.returncode != 0
    assert "sudo pacman -S cachyos-extra-v4/opencode-desktop" in r_miss.stderr

    r_dry = subprocess.run([wrapper, "--dry-run"], env=env_missing, capture_output=True, text=True, check=True)
    out = r_dry.stdout.strip()
    assert "preset=strata-qwen4" in out
    assert "mode=desktop" in out
    assert "desktop_bin=no-instalado" in out
    assert "mtp=off" in out
    assert "vram_reserve=1024" in out
    assert "chunk=512" in out

    # Con opencode-desktop presente y servidor Strata ya activo, sincroniza y lo lanza con hint Wayland.
    desk_log = tmp_path / "desk_calls.log"
    fake_desk = tmp_path / "opencode-desktop"
    fake_desk.write_text(
        f'#!/usr/bin/env bash\necho "HINT=${{ELECTRON_OZONE_PLATFORM_HINT:-}} ARGS=$*" >> "{desk_log}"\n',
        encoding="utf-8",
    )
    fake_desk.chmod(0o755)

    class _MockStrataHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return
        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b-compact"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), _MockStrataHandler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        env_live = dict(env)
        env_live["ASISTENTEIACODE_OPENCODE_DESKTOP_BIN"] = str(fake_desk)
        env_live["WAYLAND_DISPLAY"] = "wayland-1"
        env_live.pop("ELECTRON_OZONE_PLATFORM_HINT", None)
        Path(env_live["ASISTENTEIACODE_ENV_FILE"]).write_text(
            f"HOST=127.0.0.1\nPORT={port}\nDEFAULT_MODEL=qwen4\nDEFAULT_EFFORT=low\n"
            + "\n".join(line for line in Path(env["ASISTENTEIACODE_ENV_FILE"]).read_text(encoding="utf-8").splitlines() if not line.startswith(("HOST=", "PORT=")))
            + "\n",
            encoding="utf-8",
        )
        state_dir = Path(env_live["ASISTENTEIACODE_STATE_DIR"])
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "active.env").write_text(
            "ACTIVE_BACKEND=strata\nACTIVE_MODEL=qwen4-35b-a3b:Compact\nACTIVE_PRESET=strata-qwen4\n"
            f"ACTIVE_HOST=127.0.0.1\nACTIVE_PORT={port}\nACTIVE_CTX=131072\nACTIVE_EFFORT=low\n"
            "ACTIVE_TOOLS=true\nACTIVE_CACHE=int8\nACTIVE_CPU_MOE_SPLIT=0\nACTIVE_LITERT_BACKEND=gpu\n"
            "ACTIVE_SERVED_MODEL=qwen4-35b-a3b-compact\nACTIVE_MTP=off\n",
            encoding="utf-8",
        )
        subprocess.run([wrapper, "--fg", "/tmp/mi-proyecto"], env=env_live, capture_output=True, text=True, check=True)
        env_fg = dict(env_live)
        env_fg["ASISTENTEIACODE_OPENCODE_FG"] = "1"
        subprocess.run([cli, "opencode", "desktop", "strata-qwen4"], env=env_fg, capture_output=True, text=True, check=True)
    finally:
        srv.shutdown()
        srv.server_close()

    calls = desk_log.read_text(encoding="utf-8").splitlines()
    assert calls[0] == "HINT=auto ARGS=--disable-gpu /tmp/mi-proyecto"
    assert calls[1] == "HINT=auto ARGS=--disable-gpu"
    assert not Path(env["STRATA_CALLS_LOG"]).exists()


def test_opencode_tabby_shortcut_and_desktop_wrappers(tmp_path):
    env = _isolated_env(tmp_path)
    tabby_wrap = str(ROOT / "bin" / "opencode-tabby")
    tabby_desk_wrap = str(ROOT / "bin" / "opencode-tabby-desktop")

    r_dry = subprocess.run([tabby_wrap, "--dry-run"], env=env, capture_output=True, text=True, check=True)
    out = r_dry.stdout.strip()
    assert "preset=qwen4 backend=tabby ctx=65536 cache=6,4 effort=low budget=1024" in out
    assert "mode=mini" in out
    assert "model=asistenteiacode/Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in out

    r_64 = subprocess.run([tabby_desk_wrap, "--dry-run", "--ctx", "65536", "--cache", "Q6", "--effort", "high"], env=env, capture_output=True, text=True, check=True)
    out64 = r_64.stdout.strip()
    assert "preset=qwen4 backend=tabby ctx=65536 cache=Q6 effort=high budget=2048" in out64
    assert "mode=desktop" in out64

    spec_128 = subprocess.run(
        ["bash", "-c", f'source "{ROOT}/lib/common.sh"; resolve_model_spec "qwen3.5-128k"'],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert spec_128.startswith("tabby|Qwen3.5-9B-exl3-3.00bpw|131072|Q4|")

    oc_bin_dir = tmp_path / "oc_bin"
    oc_bin_dir.mkdir(parents=True, exist_ok=True)
    oc_log = tmp_path / "oc_tabby.log"
    fake_oc = oc_bin_dir / "opencode"
    fake_oc.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{oc_log}"\n', encoding="utf-8")
    fake_oc.chmod(0o755)

    desk_log = tmp_path / "tabby_desk.log"
    fake_desk = tmp_path / "opencode-desktop"
    fake_desk.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{desk_log}"\n', encoding="utf-8")
    fake_desk.chmod(0o755)

    class _MockTabbyHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return
        def do_GET(self):
            if self.path == "/v1/model":
                body = json.dumps({"id": "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8"}).encode("utf-8")
            elif self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "DeepSeek-R1-Distill-Qwen-7B-4.0bpw"}, {"id": "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8"}]}).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _MockTabbyHandler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        env_live = dict(env)
        env_live["PATH"] = f"{oc_bin_dir}:{env_live['PATH']}"
        env_live["ASISTENTEIACODE_OPENCODE_DESKTOP_BIN"] = str(fake_desk)
        Path(env_live["ASISTENTEIACODE_ENV_FILE"]).write_text(
            f"HOST=127.0.0.1\nPORT={port}\nDEFAULT_MODEL=qwen4\nDEFAULT_EFFORT=low\n"
            + "\n".join(line for line in Path(env["ASISTENTEIACODE_ENV_FILE"]).read_text(encoding="utf-8").splitlines() if not line.startswith(("HOST=", "PORT=")))
            + "\n",
            encoding="utf-8",
        )
        state_dir = Path(env_live["ASISTENTEIACODE_STATE_DIR"])
        state_dir.mkdir(parents=True, exist_ok=True)
        (state_dir / "active.env").write_text(
            "ACTIVE_BACKEND=tabby\nACTIVE_MODEL=Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8\nACTIVE_PRESET=qwen4\n"
            f"ACTIVE_HOST=127.0.0.1\nACTIVE_PORT={port}\nACTIVE_CTX=65536\nACTIVE_EFFORT=low\n"
            "ACTIVE_TOOLS=true\nACTIVE_CACHE=6,4\nACTIVE_CPU_MOE_SPLIT=196\nACTIVE_LITERT_BACKEND=gpu\n"
            "ACTIVE_SERVED_MODEL=Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8\nACTIVE_MTP=off\n",
            encoding="utf-8",
        )
        subprocess.run([tabby_wrap, "-c"], env=env_live, capture_output=True, text=True, check=True)
        env_fg = dict(env_live)
        env_fg["ASISTENTEIACODE_OPENCODE_FG"] = "1"
        subprocess.run([tabby_desk_wrap, "/tmp/proj"], env=env_fg, capture_output=True, text=True, check=True)
    finally:
        srv.shutdown()
        srv.server_close()

    oc_calls = [c for c in oc_log.read_text(encoding="utf-8").splitlines() if c != "reload"]
    assert oc_calls == ["mini -m asistenteiacode/Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8 -c"]
    assert desk_log.read_text(encoding="utf-8").splitlines() == ["--disable-gpu /tmp/proj"]


def test_dsh_sync_and_dsh_android_launcher(tmp_path):
    env = _isolated_env(tmp_path)
    dsh_cfg = tmp_path / "dsh_settings.yaml"
    dsh_cfg.write_text(
        "agent-default-model:\n"
        "  provider: asistenteiacode\n"
        "  model: old-model\n"
        "llm-pi-ai:\n"
        "  providers:\n"
        "    asistenteiacode:\n"
        "      baseURL: http://127.0.0.1:5050/v1\n"
        "      models:\n"
        "        - id: qwen4-35b-a3b-compact\n"
        "          contextWindow: 65536\n"
        "          maxTokens: 8192\n"
        "          reasoningEfforts:\n"
        "            off: off\n"
        "            low: low\n",
        encoding="utf-8",
    )
    env["ASISTENTEIACODE_DSH_SETTINGS"] = str(dsh_cfg)

    cli = str(ROOT / "bin" / "asistenteiacode")
    launcher = str(ROOT / "bin" / "dsh-android")

    r_dry = subprocess.run([launcher, "--dry-run"], env=env, capture_output=True, text=True, check=True)
    out = r_dry.stdout.strip()
    assert "preset=qwen4" in out
    assert "backend=tabby" in out
    assert "ctx=65536" in out
    assert "cache=6,4" in out
    assert "dsh_model=Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in out
    assert "vision=no" in out
    assert "emu_mode=none" in out
    assert "profile=android-studio" in out

    r_vis = subprocess.run([launcher, "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "vision=yes" in r_vis.stdout

    r_256_vis = subprocess.run([launcher, "--256k", "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "vision=no" in r_256_vis.stdout

    r_emu = subprocess.run([launcher, "--emu", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "emu_mode=gui" in r_emu.stdout

    r_128 = subprocess.run([launcher, "--128k", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=qwen4-128k" in r_128.stdout
    assert "ctx=131072" in r_128.stdout
    assert "cache=6,4" in r_128.stdout

    r_128_vis = subprocess.run([launcher, "--128k", "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "cache=Q4" in r_128_vis.stdout
    assert "vision=yes" in r_128_vis.stdout

    r_256 = subprocess.run([launcher, "--256k", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=qwen4-256k" in r_256.stdout
    assert "ctx=262144" in r_256.stdout
    assert "cache=4,2" in r_256.stdout

    r_str = subprocess.run([launcher, "--strata", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    out_s = r_str.stdout.strip()
    assert "preset=strata-qwen4" in out_s
    assert "ctx=131072" in out_s
    assert "ram_keep=3.5" in out_s
    assert "vram_reserve=512" in out_s
    assert "dsh_model=qwen4-35b-a3b-compact" in out_s

    r_str_vis = subprocess.run([launcher, "--strata", "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "ram_keep=5.0" in r_str_vis.stdout
    assert "vram_reserve=1024" in r_str_vis.stdout

    r_tab = subprocess.run([launcher, "--tabby", "--headless", "--webapp", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    out_t = r_tab.stdout.strip()
    assert "preset=qwen3.5-128k" in out_t
    assert "dsh_model=Qwen3.5-9B-exl3-3.00bpw" in out_t
    assert "emu_mode=headless" in out_t
    assert "webapp=1" in out_t

    r_tab_q4 = subprocess.run([launcher, "--tabby-qwen4", "--webapp", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=qwen4" in r_tab_q4.stdout
    assert "dsh_model=Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in r_tab_q4.stdout

    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=strata\nACTIVE_MODEL=qwen4-35b-a3b:Compact\nACTIVE_PRESET=strata-qwen4\n"
        "ACTIVE_HOST=127.0.0.1\nACTIVE_PORT=5050\nACTIVE_CTX=131072\nACTIVE_EFFORT=low\n"
        "ACTIVE_SERVED_MODEL=qwen4-35b-a3b-compact\n",
        encoding="utf-8",
    )
    subprocess.run([cli, "dsh", "sync"], env=env, capture_output=True, text=True, check=True)
    assert (tmp_path / "dsh_settings.yaml.bak-asistenteiacode").exists()

    import yaml
    synced = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    assert synced["agent-default-model"]["model"] == "qwen4-35b-a3b-compact"
    all_models = synced["llm-pi-ai"]["providers"]["asistenteiacode"]["models"]
    assert all(m["input"] == ["text"] for m in all_models)
    m_entry = next(m for m in all_models if m["id"] == "qwen4-35b-a3b-compact")
    assert m_entry["contextWindow"] == 131072
    assert m_entry["maxTokens"] == 16384
    assert m_entry["input"] == ["text"]
    assert m_entry["reasoningEfforts"]["off"] == "off"

    # Opt-in explícito con --vision vuelve a habilitar entrada de imagen para presets con visión.
    subprocess.run([cli, "dsh", "sync", "--vision"], env=env, capture_output=True, text=True, check=True)
    synced_vis = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    m_entry_vis = next(m for m in synced_vis["llm-pi-ai"]["providers"]["asistenteiacode"]["models"] if m["id"] == "qwen4-35b-a3b-compact")
    assert m_entry_vis["input"] == ["text", "image"]


def test_bmoe_presets_and_dsh_launchers(tmp_path):
    env = _isolated_env(tmp_path)
    dsh_cfg = tmp_path / "dsh_settings.yaml"
    env["ASISTENTEIACODE_DSH_SETTINGS"] = str(dsh_cfg)
    bmoe_models = tmp_path / "bmoe_models"
    bmoe_models.mkdir(parents=True, exist_ok=True)
    env["ASISTENTEIACODE_BMOE_MODELS_DIR"] = str(bmoe_models)

    cli = str(ROOT / "bin" / "asistenteiacode")
    dsh_bmoe = str(ROOT / "bin" / "dsh-bmoe")
    dsh_android = str(ROOT / "bin" / "dsh-android")

    # 1. Presets bmoe listados en models.
    r_models = subprocess.run([cli, "models"], env=env, capture_output=True, text=True, check=True)
    assert "bmoe-minicpm5" in r_models.stdout
    assert "bmoe-qwen3.6" in r_models.stdout
    assert "bmoe-qwen4" in r_models.stdout
    assert "bmoe-qwen3.8" in r_models.stdout
    assert "bmoe-gemma4" in r_models.stdout

    # 2. dsh-bmoe android (desktop y web) y game (desktop y web).
    r_and_desk = subprocess.run([dsh_bmoe, "android", "--desktop", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    out = r_and_desk.stdout.strip()
    assert "target=android" in out
    assert "profile=android-studio" in out
    assert "ui_mode=desktop" in out
    assert "engine=bmoe" in out
    assert "preset=bmoe-qwen4" in out
    assert "ctx=131072" in out
    assert "cache=k8v4" in out
    assert "ram_floor_mb=5120" in out
    assert "ram_ceil_mb=6656" in out
    assert "vram_headroom_mb=640" in out
    assert "vision=no" in out
    assert "emu_mode=none" in out

    r_and_vis = subprocess.run([dsh_bmoe, "android", "--desktop", "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "vision=yes" in r_and_vis.stdout
    assert "ram_floor_mb=4608" in r_and_vis.stdout
    assert "ram_ceil_mb=4608" in r_and_vis.stdout
    assert "vram_headroom_mb=1280" in r_and_vis.stdout

    r_and_emu = subprocess.run([dsh_bmoe, "android", "--desktop", "--emu", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "emu_mode=gui" in r_and_emu.stdout
    assert "ram_ceil_mb=4608" in r_and_emu.stdout
    assert "vram_headroom_mb=1280" in r_and_emu.stdout

    r_and_web = subprocess.run([dsh_bmoe, "android", "--web", "--qwen3.6", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "ui_mode=web" in r_and_web.stdout
    assert "preset=bmoe-qwen3.6" in r_and_web.stdout

    r_game_desk = subprocess.run([dsh_bmoe, "game", "--desktop", "--qwen3.8", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    g_out = r_game_desk.stdout.strip()
    assert "target=game" in g_out
    assert "profile=game-studio" in g_out
    assert "ui_mode=desktop" in g_out
    assert "preset=bmoe-qwen3.8" in g_out
    assert "ram_floor_mb=6144" in g_out
    assert "ram_ceil_mb=7680" in g_out
    assert "vram_headroom_mb=640" in g_out
    assert "emu_mode=none" in g_out

    r_mc_and = subprocess.run([dsh_bmoe, "android", "--desktop", "--minicpm5", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-minicpm5" in r_mc_and.stdout
    assert "model=MiniCPM5-15B-A2.5B-Q4_K_M.gguf" in r_mc_and.stdout

    r_and_flag = subprocess.run([dsh_android, "--bmoe", "--web", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4" in r_and_flag.stdout
    assert "backend=bmoe" in r_and_flag.stdout
    assert "web=1" in r_and_flag.stdout

    r_and_b64 = subprocess.run([dsh_android, "--bmoe-qwen4-64k", "--webapp", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4-64k" in r_and_b64.stdout and "ctx=65536" in r_and_b64.stdout and "cache=k8v4" in r_and_b64.stdout and "emu_mode=none" in r_and_b64.stdout

    r_and_b128 = subprocess.run([dsh_android, "--bmoe-qwen4-128k", "--webapp", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4-128k" in r_and_b128.stdout and "ctx=131072" in r_and_b128.stdout and "cache=k8v4" in r_and_b128.stdout

    r_and_b256 = subprocess.run([dsh_android, "--bmoe-qwen4-256k", "--webapp", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4-256k" in r_and_b256.stdout and "ctx=262144" in r_and_b256.stdout and "cache=q4_0" in r_and_b256.stdout

    r_bmoe_64 = subprocess.run([dsh_bmoe, "game", "--qwen4-64k", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "ctx=65536" in r_bmoe_64.stdout and "cache=k8v4" in r_bmoe_64.stdout and "vision=no" in r_bmoe_64.stdout
    r_bmoe_256 = subprocess.run([dsh_bmoe, "game", "--qwen4-256k", "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "ctx=262144" in r_bmoe_256.stdout and "cache=q4_0" in r_bmoe_256.stdout and "vision=no" in r_bmoe_256.stdout

    # 3. dsh sync mantiene todos los modelos locales solo texto por defecto incluso si existe mmproj;
    #    --vision reactiva la entrada de imagen para presets con soporte de visión.
    (bmoe_models / "Qwen3.6-35B-A3B-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (bmoe_models / "mmproj-Qwen3.6-35B-A3B-BF16.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=bmoe\nACTIVE_MODEL=Qwen3.6-35B-A3B-Q4_K_M.gguf\nACTIVE_PRESET=bmoe-qwen3.6\n"
        "ACTIVE_HOST=127.0.0.1\nACTIVE_PORT=5050\nACTIVE_CTX=131072\nACTIVE_EFFORT=low\n"
        "ACTIVE_SERVED_MODEL=Qwen3.6-35B-A3B-Q4_K_M.gguf\n",
        encoding="utf-8",
    )
    subprocess.run([cli, "dsh", "sync"], env=env, capture_output=True, text=True, check=True)
    import yaml
    synced = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    assert synced["agent-default-model"]["model"] == "Qwen3.6-35B-A3B-Q4_K_M.gguf"
    all_bmoe_models = synced["llm-pi-ai"]["providers"]["asistenteiacode"]["models"]
    model_ids = [m["id"] for m in all_bmoe_models]
    assert model_ids == [
        "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8",
        "Qwen4-35B-A3B-Q4_K_M.gguf",
        "Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        "Qwen4-35B-A3B-Uncensored-HauhauCS-Balanced-Q4_K_P.gguf",
        "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
        "Qwen3.6-35B-A3B-Q4_K_M.gguf",
    ]
    assert all(m["input"] == ["text"] for m in all_bmoe_models)
    m_entry = next(m for m in all_bmoe_models if m["id"] == "Qwen3.6-35B-A3B-Q4_K_M.gguf")
    assert m_entry["input"] == ["text"]
    assert m_entry["contextWindow"] == 131072
    assert m_entry["maxTokens"] == 16384

    subprocess.run([cli, "dsh", "sync", "--vision"], env=env, capture_output=True, text=True, check=True)
    synced_v = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    m_entry_v = next(m for m in synced_v["llm-pi-ai"]["providers"]["asistenteiacode"]["models"] if m["id"] == "Qwen3.6-35B-A3B-Q4_K_M.gguf")
    assert m_entry_v["input"] == ["text", "image"]

    # 3b. bmoe-qwen4-256k mantiene solo texto incluso si se pasa --vision.
    (bmoe_models / "Qwen4-35B-A3B-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (bmoe_models / "mmproj-Qwen4-35B-A3B-BF16.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=bmoe\nACTIVE_MODEL=Qwen4-35B-A3B-Q4_K_M.gguf\nACTIVE_PRESET=bmoe-qwen4-256k\n"
        "ACTIVE_HOST=127.0.0.1\nACTIVE_PORT=5050\nACTIVE_CTX=262144\nACTIVE_EFFORT=low\n"
        "ACTIVE_SERVED_MODEL=Qwen4-35B-A3B-Q4_K_M.gguf\n",
        encoding="utf-8",
    )
    subprocess.run([cli, "dsh", "sync", "--vision"], env=env, capture_output=True, text=True, check=True)
    synced_256 = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    q4_256_entry = next(m for m in synced_256["llm-pi-ai"]["providers"]["asistenteiacode"]["models"] if m["id"] == "Qwen4-35B-A3B-Q4_K_M.gguf")
    assert q4_256_entry["input"] == ["text"]
    assert q4_256_entry["contextWindow"] == 262144

    # 4. MiniCPM5 acota maxTokens a 6144 para evitar sobrepensamiento infinito en dsh.
    (bmoe_models / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=bmoe\nACTIVE_MODEL=MiniCPM5-15B-A2.5B-Q4_K_M.gguf\nACTIVE_PRESET=bmoe-minicpm5\n"
        "ACTIVE_HOST=127.0.0.1\nACTIVE_PORT=5050\nACTIVE_CTX=131072\nACTIVE_EFFORT=low\n"
        "ACTIVE_SERVED_MODEL=MiniCPM5-15B-A2.5B-Q4_K_M.gguf\n",
        encoding="utf-8",
    )
    subprocess.run([cli, "dsh", "sync"], env=env, capture_output=True, text=True, check=True)
    synced2 = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    mc_entry = next(m for m in synced2["llm-pi-ai"]["providers"]["asistenteiacode"]["models"] if m["id"] == "MiniCPM5-15B-A2.5B-Q4_K_M.gguf")
    assert mc_entry["maxTokens"] == 6144

    # 5. Lanzador dedicado dsh-uncensored (64K/128K/256K, Qwen3.5 9B rápido y perfiles web/game/cad/android).
    dsh_unc = str(ROOT / "bin" / "dsh-uncensored")
    r_u = subprocess.run([dsh_unc, "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "profile=web" in r_u.stdout and "preset=bmoe-qwen4-uncensored-128k" in r_u.stdout and "vision=no" in r_u.stdout
    assert "ram_floor_mb=6144" in r_u.stdout and "ram_ceil_mb=7680" in r_u.stdout and "vram_headroom_mb=640" in r_u.stdout
    r_u64 = subprocess.run([dsh_unc, "--64k", "--game", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "profile=game-studio" in r_u64.stdout and "ctx=65536" in r_u64.stdout
    r_u256 = subprocess.run([dsh_unc, "--256k", "--vision", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "ctx=262144" in r_u256.stdout and "vision=no" in r_u256.stdout
    r_ufast = subprocess.run([dsh_unc, "--fast", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen3.5-uncensored-64k" in r_ufast.stdout and "ctx=65536" in r_ufast.stdout and "vision=no" in r_ufast.stdout
    r_u9b128 = subprocess.run([dsh_unc, "--qwen3.5", "--128k", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen3.5-uncensored-128k" in r_u9b128.stdout and "ctx=131072" in r_u9b128.stdout
    r_bmoe_u9 = subprocess.run([dsh_bmoe, "android", "--qwen3.5-uncensored", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen3.5-uncensored" in r_bmoe_u9.stdout
    r_ubal = subprocess.run([dsh_unc, "--balanced", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4-balanced-128k" in r_ubal.stdout and "ctx=131072" in r_ubal.stdout and "vision=no" in r_ubal.stdout
    r_ubal64 = subprocess.run([dsh_unc, "--qwen4-balanced", "--64k", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4-balanced-64k" in r_ubal64.stdout and "ctx=65536" in r_ubal64.stdout
    r_bmoe_bal = subprocess.run([dsh_bmoe, "android", "--qwen4-balanced", "--dry-run"], env=env, capture_output=True, text=True, check=True)
    assert "preset=bmoe-qwen4-balanced" in r_bmoe_bal.stdout

    # 6. Sincronización dsh para Qwen3.5-9B Uncensored Aggressive (curado 100% VRAM) y Qwen4 Balanced Q4_K_P.
    (bmoe_models / "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (bmoe_models / "mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf").write_bytes(b"GGUF" + b"\x00" * 64)
    (state_dir / "active.env").write_text(
        "ACTIVE_BACKEND=bmoe\nACTIVE_MODEL=Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf\nACTIVE_PRESET=bmoe-qwen3.5-uncensored-64k\n"
        "ACTIVE_HOST=127.0.0.1\nACTIVE_PORT=5050\nACTIVE_CTX=65536\nACTIVE_EFFORT=low\n"
        "ACTIVE_SERVED_MODEL=Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf\n",
        encoding="utf-8",
    )
    subprocess.run([cli, "dsh", "sync"], env=env, capture_output=True, text=True, check=True)
    synced3 = yaml.safe_load(dsh_cfg.read_text(encoding="utf-8"))
    q35u_entry = next(m for m in synced3["llm-pi-ai"]["providers"]["asistenteiacode"]["models"] if m["id"] == "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")
    assert q35u_entry["contextWindow"] == 65536
    assert q35u_entry["input"] == ["text"]
    assert "100% VRAM" in q35u_entry["name"]

    # 7. Comando resumen ia-help (todas las secciones y filtro por sección).
    ia_help = str(ROOT / "bin" / "ia-help")
    r_help = subprocess.run([ia_help], env=env, capture_output=True, text=True, check=True)
    for expected in ("dsh-uncensored --balanced", "dsh-uncensored --fast", "dsh-bmoe", "asistenteiacode status", "opencode-strata"):
        assert expected in r_help.stdout
    r_help_sec = subprocess.run([ia_help, "uncensored"], env=env, capture_output=True, text=True, check=True)
    assert "dsh-uncensored --balanced" in r_help_sec.stdout
    assert "opencode-strata" not in r_help_sec.stdout
