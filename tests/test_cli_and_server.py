"""Tests unitarios para asistenteiacode (CLI, YAML de TabbyAPI, OpenCode V2 y servidor LiteRT)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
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

    env_file = tmp_path / ".env"
    env_file.write_text(
        f"HOST=127.0.0.1\nPORT=5050\nDEFAULT_MODEL=qwen4\nDEFAULT_EFFORT=low\n"
        f"ASISTENTEIA_DIR={tmp_path / 'asist'}\n"
        f"TABBY_DIR={tabby_dir}\n"
        f"LITERT_PYTHON={sys.executable}\n"
        f"LITERT_MODELS_DIR={litert_dir}\n",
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
    })
    return env


def test_write_tabby_config_qwen4_hybrid_and_efforts(tmp_path):
    env = _isolated_env(tmp_path)
    state_dir = Path(env["ASISTENTEIACODE_STATE_DIR"])
    script = f"""
    source "{ROOT}/lib/common.sh"
    source "{ROOT}/lib/tabby.sh"
    write_tabby_config "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" "127.0.0.1" "5050" "8192" "Q4" "no" "qwen3_coder" "low" "176" "8" "1" "384"
    """
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True)
    assert res.returncode == 0
    yml = (state_dir / "tabby-coding.yml").read_text(encoding="utf-8")
    assert "port: 5050" in yml
    assert "model_name: Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in yml
    assert "cache_mode: Q4" in yml
    assert "ngram_ram: false" in yml
    assert "max_batch_size: 1" in yml
    assert "autosplit_reserve: [384]" in yml
    assert "cpu_moe_split_experts: 176" in yml
    assert "cpu_moe_threads: 8" in yml
    assert "cpu_moe_pinned_arena: false" in yml
    assert "tool_format: qwen3_coder" in yml
    assert "reasoning_effort: low" in yml
    assert "enable_thinking" not in yml


def test_write_tabby_config_qwen35_effort_off(tmp_path):
    env = _isolated_env(tmp_path)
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
    assert "cpu_moe_split_experts" not in yml


def test_cli_models_effort_and_ide(tmp_path):
    env = _isolated_env(tmp_path)
    cli = str(ROOT / "bin" / "asistenteiacode")

    r_models = subprocess.run([cli, "models"], env=env, capture_output=True, text=True, check=True)
    assert "qwen4" in r_models.stdout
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
    assert ac["package"] == "@opencode/ai/providers/openai-compatible"
    assert "Qwen4-35B-A3B-exl3-2.17bpw_h3_ng8" in ac["models"]
    assert "Qwen3.5-9B-exl3-3.00bpw" in ac["models"]
    assert "gemma-4-E4B-it.litertlm" in ac["models"]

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
