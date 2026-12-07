#!/usr/bin/env python3
"""Benchmark comparativo de programación para servidores OpenAI-compatibles locales.

Mide velocidad de lectura de contexto (prefill tok/s), TTFT, generación (decode tok/s),
recuperación exacta en contexto largo (~8K tokens por defecto) y compatibilidad real de
tool-calling estilo OpenCode, además del uso de VRAM y RAM.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


RECALL_NEEDLE = "K9X4-STRATA-LLAMA-731"


def read_hw_memory() -> Dict[str, Any]:
    """Lee memoria usada/total de GPU (nvidia-smi) y RAM del sistema (/proc/meminfo)."""
    info: Dict[str, Any] = {"vram_used_mib": None, "vram_total_mib": None, "ram_used_gib": None, "ram_total_gib": None}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if out:
            used_s, total_s = [x.strip() for x in out.splitlines()[0].split(",")[:2]]
            info["vram_used_mib"] = int(float(used_s))
            info["vram_total_mib"] = int(float(total_s))
    except Exception:
        pass

    try:
        mem: Dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.strip().split()[0])
        tot_kb = mem.get("MemTotal", 0)
        avail_kb = mem.get("MemAvailable", 0)
        if tot_kb > 0:
            info["ram_total_gib"] = round(tot_kb / (1024 * 1024), 2)
            info["ram_used_gib"] = round((tot_kb - avail_kb) / (1024 * 1024), 2)
    except Exception:
        pass
    return info


def detect_served_model(base_url: str, api_key: str) -> str:
    """Obtiene el ID del modelo cargado (TabbyAPI /v1/model primero, fallback /v1/models)."""
    base = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        req_active = urllib.request.Request(f"{base}/model", headers=headers)
        with urllib.request.urlopen(req_active, timeout=5) as r:
            active = json.load(r)
        if isinstance(active, dict) and active.get("id"):
            return str(active["id"])
    except Exception:
        pass
    req = urllib.request.Request(f"{base}/models", headers=headers)
    with urllib.request.urlopen(req, timeout=10) as r:
        data = json.load(r)
    items = data.get("data") or []
    if items and isinstance(items[0], dict) and items[0].get("id"):
        return str(items[0]["id"])
    raise RuntimeError("El endpoint /v1/models no devolvió ningún modelo.")


def build_long_code_prompt(approx_tokens: int, for_agentic: bool = False) -> str:
    """Genera un contexto sintético realista de código Python con una clave oculta en medio."""
    if for_agentic:
        header = "Contexto del repositorio (`src/worker_pipeline.py`):\n\n"
    else:
        header = (
            "Analiza el siguiente fragmento de repositorio Python y responde ÚNICAMENTE con el valor literal "
            "de `TOKEN_VERIFICACION_AGENTE` que aparece en el módulo `worker_pipeline`.\n\n"
        )
    filler_block = (
        "def process_chunk_{idx}(items: list[dict], limit: int = 128) -> dict:\n"
        "    \"\"\"Procesa un lote de eventos de telemetría local y valida cabeceras.\"\"\"\n"
        "    total = 0\n"
        "    accepted = []\n"
        "    for entry in items[:limit]:\n"
        "        score = int(entry.get('weight', 1)) * 2\n"
        "        if score > 0 and entry.get('active', True):\n"
        "            total += score\n"
        "            accepted.append(entry.get('id', 'anon'))\n"
        "    return {{'total': total, 'count': len(accepted), 'items': accepted}}\n\n"
    )
    needle_block = (
        "# módulo: worker_pipeline.py\n"
        f'TOKEN_VERIFICACION_AGENTE = "{RECALL_NEEDLE}"\n'
        "MAX_EXPERT_CACHE_BYTES = 4096 * 1024 * 1024\n\n"
    )

    # Aproximación conservadora (~4 chars/token) para no depender de tokenizadores externos.
    target_chars = max(800, int(approx_tokens * 3.6))
    block_len = len(filler_block.format(idx=100))
    n_blocks = max(2, target_chars // max(1, block_len))
    mid = n_blocks // 2
    parts = [header, "```python\n"]
    for i in range(n_blocks):
        if i == mid:
            parts.append(needle_block)
        parts.append(filler_block.format(idx=i))
    if for_agentic:
        parts.append("```\n")
    else:
        parts.append("```\n\nDevuelve solo el valor exacto de `TOKEN_VERIFICACION_AGENTE`.")
    return "".join(parts)


def stream_chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 160,
    tools: Optional[List[Dict[str, Any]]] = None,
    timeout_s: int = 180,
    effort: Optional[str] = None,
    reasoning_budget: Optional[int] = None,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Ejecuta /v1/chat/completions en streaming SSE y recopila tiempos, caché KV, reasoning y tool_calls."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
    if effort:
        low_m = model.lower()
        if effort == "off":
            if "qwen4" in low_m:
                payload["reasoning_effort"] = "off"
            elif "qwen3" in low_m:
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                payload["reasoning_effort"] = "none"
        else:
            payload["reasoning_effort"] = effort
            if reasoning_budget is not None and reasoning_budget > 0:
                payload["reasoning_budget_tokens"] = int(reasoning_budget)
    elif reasoning_budget is not None and reasoning_budget > 0:
        payload["reasoning_budget_tokens"] = int(reasoning_budget)

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    t0 = time.perf_counter()
    ttft: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    tool_calls_map: Dict[int, Dict[str, Any]] = {}
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    chunk_events = 0

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                pkt = json.loads(body)
            except json.JSONDecodeError:
                continue

            if isinstance(pkt.get("usage"), dict):
                usage = pkt["usage"]
            if isinstance(pkt.get("timings"), dict):
                timings = pkt["timings"]

            choices = pkt.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason"):
                finish_reason = str(choices[0]["finish_reason"])
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or ""
            rtxt = delta.get("reasoning_content") or ""
            tcs = delta.get("tool_calls") or []

            if txt or rtxt or tcs:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                chunk_events += 1

            if txt:
                content_parts.append(txt)
            if rtxt:
                reasoning_parts.append(rtxt)
            for idx_pos, tc in enumerate(tcs):
                tc_idx = int(tc.get("index", idx_pos))
                slot = tool_calls_map.setdefault(
                    tc_idx,
                    {"id": tc.get("id", ""), "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    slot["function"]["arguments"] += (
                        fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                    )

    total_s = time.perf_counter() - t0
    if ttft is None:
        ttft = total_s

    prompt_details = usage.get("prompt_tokens_details") or {}
    comp_details = usage.get("completion_tokens_details") or {}
    cached_tokens = int(
        prompt_details.get("cached_tokens")
        or timings.get("cache_n")
        or 0
    )
    reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)

    return {
        "ttft_s": ttft,
        "total_s": total_s,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls_map[k] for k in sorted(tool_calls_map)],
        "usage": usage,
        "timings": timings,
        "finish_reason": finish_reason or "stop",
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "chunk_events": chunk_events,
    }


def _compute_rates(res: Dict[str, Any], fallback_prompt_chars: int) -> Tuple[float, float, int, int]:
    timings = res.get("timings") or {}
    usage = res.get("usage") or {}
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or max(1, fallback_prompt_chars // 4))
    pred_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or max(1, res.get("chunk_events", 1)))

    if timings.get("prompt_per_second"):
        prompt_tps = float(timings["prompt_per_second"])
    elif usage.get("prompt_tokens_per_sec") not in (None, ""):
        try:
            prompt_tps = float(usage["prompt_tokens_per_sec"])
        except (TypeError, ValueError):
            prompt_tps = prompt_n / max(0.01, float(res["ttft_s"]))
    else:
        prompt_tps = prompt_n / max(0.01, float(res["ttft_s"]))

    if timings.get("predicted_per_second"):
        decode_tps = float(timings["predicted_per_second"])
    elif usage.get("completion_tokens_per_sec") not in (None, ""):
        try:
            decode_tps = float(usage["completion_tokens_per_sec"])
        except (TypeError, ValueError):
            gen_time = max(0.01, float(res["total_s"]) - float(res["ttft_s"]))
            decode_tps = max(1, pred_n - 1) / gen_time if pred_n > 1 else pred_n / max(0.01, float(res["total_s"]))
    else:
        gen_time = max(0.01, float(res["total_s"]) - float(res["ttft_s"]))
        decode_tps = max(1, pred_n - 1) / gen_time if pred_n > 1 else pred_n / max(0.01, float(res["total_s"]))

    return round(prompt_tps, 1), round(decode_tps, 1), prompt_n, pred_n


def _agentic_tools_spec() -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Lee un archivo o rango de líneas del repositorio.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "description": "Reemplaza un fragmento exacto en un archivo existente.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Escribe contenido nuevo en una ruta de archivo.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Ejecuta un comando de prueba o diagnóstico en el workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]


def run_agentic_benchmark(
    base_url: str,
    api_key: str,
    model: Optional[str],
    recall_tokens: int,
    max_tokens: int,
    timeout_s: int,
    effort: Optional[str] = "low",
    reasoning_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Simula 2 turnos agénticos estilo OpenCode (prefill frío + continuación con caché KV caliente)."""
    target_model = model or detect_served_model(base_url, api_key)
    tools = _agentic_tools_spec()
    sys_msg = {
        "role": "system",
        "content": (
            "Eres un agente de programación local preciso. Usa herramientas cuando el usuario te lo pida "
            "y responde de forma concisa sin rodeos innecesarios."
        ),
    }

    # Turno 0: warm-up mínimo (no rompe el prefijo del turno 1 porque es otro prompt corto inicial).
    stream_chat_completion(
        base_url,
        api_key,
        target_model,
        [{"role": "user", "content": "Responde solo: OK"}],
        max_tokens=16,
        timeout_s=timeout_s,
        effort="off",
    )

    code_ctx = build_long_code_prompt(recall_tokens, for_agentic=True)
    turn1_prompt = (
        f"{code_ctx}\n"
        "Tarea de agente (Paso 1): revisa `src/auth_patch.py` llamando ahora a la herramienta `read_file` "
        "(path=\"src/auth_patch.py\", start_line=1, end_line=40). No respondas aún sin leer el archivo."
    )
    msgs_t1: List[Dict[str, Any]] = [sys_msg, {"role": "user", "content": turn1_prompt}]
    turn_cap = max(8192, max_tokens) if max_tokens != 160 else 8192

    t1 = stream_chat_completion(
        base_url,
        api_key,
        target_model,
        msgs_t1,
        max_tokens=turn_cap,
        tools=tools,
        timeout_s=timeout_s,
        effort=effort,
        reasoning_budget=reasoning_budget,
        temperature=0.0,
    )
    t1_prefill_tps, t1_decode_tps, t1_prompt_n, t1_pred_n = _compute_rates(t1, len(turn1_prompt))

    t1_tool_ok = False
    t1_calls = t1.get("tool_calls") or []
    call_id = "call_read_1"
    call_name = "read_file"
    call_args = '{"path": "src/auth_patch.py", "start_line": 1, "end_line": 40}'
    for tc in t1_calls:
        fn = tc.get("function") or {}
        if fn.get("name") == "read_file" and "auth_patch.py" in str(fn.get("arguments") or ""):
            t1_tool_ok = True
            call_id = tc.get("id") or call_id
            call_args = fn.get("arguments") or call_args
            break

    # Turno 2: continuación exacta sobre el prefijo del Turno 1 (preservando reasoning_content) para medir caché KV.
    msgs_t2 = list(msgs_t1)
    if t1_calls:
        asst_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": t1.get("content") or None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": call_name, "arguments": call_args},
            }],
        }
        if t1.get("reasoning"):
            asst_msg["reasoning_content"] = t1["reasoning"]
        msgs_t2.append(asst_msg)
        msgs_t2.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": call_name,
            "content": (
                "def verify_token(token: str) -> bool:\n"
                "    # BUG: acepta cadenas vacías\n"
                "    return isinstance(token, str)\n"
            ),
        })
        msgs_t2.append({
            "role": "user",
            "content": (
                "Paso 2: llama a `edit_file` sobre `src/auth_patch.py` para exigir `len(token.strip()) > 0` "
                "(con old_text y new_text), y en `new_text` o en tu respuesta incluye también el valor literal "
                "de `TOKEN_VERIFICACION_AGENTE` que estaba en `worker_pipeline.py`."
            ),
        })
    else:
        asst_msg = {"role": "assistant", "content": t1.get("content") or "Entendido."}
        if t1.get("reasoning"):
            asst_msg["reasoning_content"] = t1["reasoning"]
        msgs_t2.append(asst_msg)
        msgs_t2.append({
            "role": "user",
            "content": (
                "Archivo `src/auth_patch.py`: `def verify_token(token: str) -> bool: return isinstance(token, str)`. "
                "Llama a `edit_file` sobre `src/auth_patch.py` para exigir `len(token.strip()) > 0` "
                "y confirma el valor exacto de `TOKEN_VERIFICACION_AGENTE`."
            ),
        })

    t2 = stream_chat_completion(
        base_url,
        api_key,
        target_model,
        msgs_t2,
        max_tokens=turn_cap,
        tools=tools,
        timeout_s=timeout_s,
        effort=effort,
        reasoning_budget=reasoning_budget,
        temperature=0.0,
    )
    t2_prefill_tps, t2_decode_tps, t2_prompt_n, t2_pred_n = _compute_rates(t2, len(turn1_prompt) + 600)

    t2_total_prompt = int((t2.get("usage") or {}).get("prompt_tokens") or t2_prompt_n or 1)
    t2_cached = int(t2.get("cached_tokens") or 0)
    kv_hit_pct = round(min(100.0, 100.0 * t2_cached / max(1, t2_total_prompt)), 1)

    t2_tool_ok = any(
        (tc.get("function") or {}).get("name") == "edit_file"
        and "auth_patch.py" in str((tc.get("function") or {}).get("arguments") or "")
        for tc in (t2.get("tool_calls") or [])
    )
    recall_ok = RECALL_NEEDLE in f"{t1['content']}\n{t1['reasoning']}\n{t2['content']}\n{t2['reasoning']}"
    truncated = (t1["finish_reason"] == "length") or (t2["finish_reason"] == "length")

    hw = read_hw_memory()
    return {
        "mode": "agentic",
        "model": target_model,
        "effort": effort or "default",
        "reasoning_budget": reasoning_budget,
        "turn1_s": round(float(t1["total_s"]), 2),
        "turn1_ttft_s": round(float(t1["ttft_s"]), 2),
        "turn1_prompt_tokens": int((t1.get("usage") or {}).get("prompt_tokens") or t1_prompt_n),
        "turn1_completion_tokens": int((t1.get("usage") or {}).get("completion_tokens") or t1_pred_n),
        "turn1_reasoning_tokens": int(t1.get("reasoning_tokens") or 0),
        "turn1_finish": t1["finish_reason"],
        "turn2_s": round(float(t2["total_s"]), 2),
        "turn2_ttft_s": round(float(t2["ttft_s"]), 2),
        "turn2_prompt_tokens": t2_total_prompt,
        "turn2_cached_tokens": t2_cached,
        "kv_hit_pct": kv_hit_pct,
        "turn2_completion_tokens": int((t2.get("usage") or {}).get("completion_tokens") or t2_pred_n),
        "turn2_reasoning_tokens": int(t2.get("reasoning_tokens") or 0),
        "turn2_finish": t2["finish_reason"],
        "agentic_total_s": round(float(t1["total_s"]) + float(t2["total_s"]), 2),
        "prefill_tps": t1_prefill_tps,
        "decode_tps": t2_decode_tps if t2_decode_tps > 0 else t1_decode_tps,
        "ttft_s": round(float(t1["ttft_s"]), 2),
        "prompt_tokens": int((t1.get("usage") or {}).get("prompt_tokens") or t1_prompt_n),
        "decode_tokens": int((t2.get("usage") or {}).get("completion_tokens") or t2_pred_n),
        "recall_ok": recall_ok,
        "tool_ok": bool(t1_tool_ok and t2_tool_ok),
        "truncated": truncated,
        **hw,
    }


def run_benchmark(
    base_url: str,
    api_key: str,
    model: Optional[str],
    recall_tokens: int,
    max_tokens: int,
    timeout_s: int,
) -> Dict[str, Any]:
    """Ejecuta warm-up, prueba de velocidad + recall y prueba de tool-calling OpenCode."""
    target_model = model or detect_served_model(base_url, api_key)

    # 1. Warm-up corto para inicializar caches/kernels.
    stream_chat_completion(
        base_url,
        api_key,
        target_model,
        [{"role": "user", "content": "Responde solo: OK"}],
        max_tokens=16,
        timeout_s=timeout_s,
    )

    # 2. Generación directa (decode limpio sin prompt gigante).
    decode_res = stream_chat_completion(
        base_url,
        api_key,
        target_model,
        [{"role": "user", "content": "Escribe una función Python `quicksort(arr)` limpia, tipada y con docstring breve."}],
        max_tokens=max(256, max_tokens),
        timeout_s=timeout_s,
    )
    _, decode_tps, _, decode_n = _compute_rates(decode_res, 80)

    # 3. Contexto largo (~recall_tokens) midiendo prefill + recall exacto.
    long_prompt = build_long_code_prompt(recall_tokens)
    recall_res = stream_chat_completion(
        base_url,
        api_key,
        target_model,
        [{"role": "user", "content": long_prompt}],
        max_tokens=512,
        timeout_s=timeout_s,
    )
    prefill_tps, _, prompt_n, _ = _compute_rates(recall_res, len(long_prompt))
    recall_text = f"{recall_res['content']}\n{recall_res['reasoning']}"
    recall_ok = RECALL_NEEDLE in recall_text

    # 4. Prueba de tool-calling estilo OpenCode.
    tools_spec = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Lee un rango de líneas de un archivo fuente del repositorio.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        }
    ]
    tool_res = stream_chat_completion(
        base_url,
        api_key,
        target_model,
        [
            {"role": "system", "content": "Eres un agente de programación. Usa siempre herramientas cuando se solicite leer archivos."},
            {"role": "user", "content": "Usa read_file para leer src/auth.py entre las líneas 10 y 50."},
        ],
        max_tokens=512,
        tools=tools_spec,
        timeout_s=timeout_s,
    )
    tool_ok = False
    for tc in tool_res.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name") == "read_file":
            try:
                parsed = json.loads(fn.get("arguments") or "{}")
                if "auth.py" in str(parsed.get("path", "")):
                    tool_ok = True
                    break
            except json.JSONDecodeError:
                pass

    hw = read_hw_memory()
    return {
        "model": target_model,
        "ttft_s": round(float(decode_res["ttft_s"]), 2),
        "decode_tps": decode_tps,
        "decode_tokens": decode_n,
        "prefill_tps": prefill_tps,
        "prompt_tokens": prompt_n,
        "recall_ok": recall_ok,
        "tool_ok": tool_ok,
        **hw,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark local de programación para OpenCode.")
    ap.add_argument("--base-url", default="http://127.0.0.1:5050/v1")
    ap.add_argument("--api-key", default="asistenteiacode-local")
    ap.add_argument("--model", default="")
    ap.add_argument("--recall-tokens", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--agentic", action="store_true")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--reasoning-budget", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    try:
        if args.agentic:
            report = run_agentic_benchmark(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model or None,
                recall_tokens=args.recall_tokens,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout,
                effort=args.effort,
                reasoning_budget=args.reasoning_budget,
            )
        else:
            report = run_benchmark(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model or None,
                recall_tokens=args.recall_tokens,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout,
            )
    except (urllib.error.URLError, RuntimeError, TimeoutError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        else:
            print(f"[x] Error en benchmark: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False))
        return 0

    vram = (
        f"{report['vram_used_mib']}/{report['vram_total_mib']} MiB"
        if report["vram_used_mib"] is not None
        else "n/d"
    )
    ram = (
        f"{report['ram_used_gib']}/{report['ram_total_gib']} GiB"
        if report["ram_used_gib"] is not None
        else "n/d"
    )
    print(f"Modelo:       {report['model']}")
    if report.get("mode") == "agentic":
        bud = report["reasoning_budget"] if report["reasoning_budget"] is not None else "auto"
        print(f"Modo:         agéntico 2-turnos (effort={report['effort']}, budget={bud})")
        print(f"Turno 1:      {report['turn1_s']} s (TTFT {report['turn1_ttft_s']} s, in={report['turn1_prompt_tokens']}, out={report['turn1_completion_tokens']}, think={report['turn1_reasoning_tokens']}, finish={report['turn1_finish']})")
        print(f"Turno 2 (KV): {report['turn2_s']} s (TTFT {report['turn2_ttft_s']} s, cached={report['turn2_cached_tokens']}/{report['turn2_prompt_tokens']} [{report['kv_hit_pct']}%], out={report['turn2_completion_tokens']}, think={report['turn2_reasoning_tokens']}, finish={report['turn2_finish']})")
        print(f"Total 2T:     {report['agentic_total_s']} s | Prefill: {report['prefill_tps']} tok/s | Decode: {report['decode_tps']} tok/s")
        print(f"Recall/Tools: {'OK' if report['recall_ok'] else 'FALLO'} / {'OK' if report['tool_ok'] else 'FALLO'} (truncado={'sí' if report['truncated'] else 'no'})")
    else:
        print(f"TTFT:         {report['ttft_s']} s")
        print(f"Prefill:      {report['prefill_tps']} tok/s ({report['prompt_tokens']} tokens)")
        print(f"Decode:       {report['decode_tps']} tok/s ({report['decode_tokens']} tokens)")
        print(f"Recall ~{args.recall_tokens}: {'OK' if report['recall_ok'] else 'FALLO'}")
        print(f"Tool-calling: {'OK' if report['tool_ok'] else 'FALLO'}")
    print(f"Memoria:      VRAM {vram} | RAM {ram}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
