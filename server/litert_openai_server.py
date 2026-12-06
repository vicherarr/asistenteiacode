#!/usr/bin/env python3
"""Servidor HTTP OpenAI-compatible puro para modelos LiteRT-LM (.litertlm).

Pensado exclusivamente para programación e IDEs (opencode, Continue, Cline, aider):
no carga system prompts de asistente de voz, ni STT/TTS, ni herramientas locales.
Expone /health, /v1/models y /v1/chat/completions (con streaming SSE y tool_calls).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import inspect
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import litert_lm
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger("asistenteiacode.litert")


class _ProxyTool(litert_lm.interfaces.Tool):
    """Expone definiciones OpenAI al motor sin ejecutar nada localmente."""

    def __init__(self, definition: Dict[str, Any]):
        self._definition = definition

    def get_tool_description(self) -> Dict[str, Any]:
        return self._definition

    def execute(self, param: Any) -> Any:
        raise RuntimeError("Las herramientas proxy las ejecuta el cliente IDE.")


def _extract_text_and_parts(content: Any) -> tuple[str, List[Dict[str, Any]]]:
    """Convierte el campo content de OpenAI en texto plano y partes LiteRT."""
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, ([{"type": "text", "text": content}] if content else [])
    if not isinstance(content, list):
        txt = str(content)
        return txt, ([{"type": "text", "text": txt}] if txt else [])

    texts: List[str] = []
    parts: List[Dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            texts.append(item)
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        ptype = item.get("type")
        if ptype == "text":
            txt = item.get("text", "")
            texts.append(txt)
            parts.append({"type": "text", "text": txt})
        elif ptype == "image_url":
            url = (item.get("image_url") or {}).get("url", "")
            if url.startswith("data:") and ";base64," in url:
                b64 = url.split(";base64,", 1)[1]
                parts.append({"type": "image", "blob": b64})
            elif url.startswith("file://"):
                parts.append({"type": "image", "path": url[7:]})
            elif url and os.path.isfile(url):
                with open(url, "rb") as f:
                    parts.append({"type": "image", "blob": base64.b64encode(f.read()).decode("utf-8")})
    return "".join(texts), parts


def convert_openai_messages(messages: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Transforma mensajes OpenAI a (context_messages, last_message) para LiteRT-LM."""
    if not messages:
        raise ValueError("La lista 'messages' no puede estar vacía.")

    call_names: Dict[str, str] = {}
    converted: List[Dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "user")
        if role == "developer":
            role = "system"

        if role == "assistant":
            litert_msg: Dict[str, Any] = {"role": "model"}
            _, parts = _extract_text_and_parts(msg.get("content"))
            if parts:
                litert_msg["content"] = parts
            raw_calls = msg.get("tool_calls") or []
            if raw_calls:
                tcs = []
                for tc in raw_calls:
                    fn = tc.get("function") or {}
                    name = fn.get("name", "")
                    cid = tc.get("id")
                    if cid and name:
                        call_names[str(cid)] = name
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = raw_args
                    else:
                        args = {}
                    tcs.append({"type": "function", "function": {"name": name, "arguments": args}})
                litert_msg["tool_calls"] = tcs
            converted.append(litert_msg)
        elif role == "tool":
            cid = str(msg.get("tool_call_id") or "")
            name = msg.get("name") or call_names.get(cid) or "tool"
            txt, _ = _extract_text_and_parts(msg.get("content"))
            try:
                resp_val: Any = json.loads(txt) if txt.strip().startswith(("{", "[")) else txt
            except json.JSONDecodeError:
                resp_val = txt
            converted.append({
                "role": "tool",
                "content": [{"type": "tool_response", "name": name, "response": resp_val}],
            })
        else:
            _, parts = _extract_text_and_parts(msg.get("content"))
            converted.append({
                "role": role,
                "content": parts or [{"type": "text", "text": ""}],
            })

    return converted[:-1], converted[-1]


def build_proxy_tools(tools: Optional[List[Dict[str, Any]]]) -> List[litert_lm.interfaces.Tool]:
    """Envuelve specs OpenAI de herramientas como ProxyTool para LiteRT-LM."""
    if not tools:
        return []
    out: List[litert_lm.interfaces.Tool] = []
    for entry in tools:
        if not isinstance(entry, dict):
            continue
        if "function" in entry:
            out.append(_ProxyTool({"type": "function", "function": entry["function"]}))
        elif "name" in entry:
            out.append(_ProxyTool({"type": "function", "function": entry}))
    return out


def format_tool_calls_openai(raw_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convierte tool_calls devueltas por LiteRT-LM al formato OpenAI."""
    formatted = []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        args = fn.get("arguments", {})
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        formatted.append({
            "index": idx,
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": fn.get("name", ""),
                "arguments": args_str,
            },
        })
    return formatted


def _filter_supported_kwargs(callable_obj: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filtra kwargs no soportados salvo si la firma acepta **kwargs."""
    try:
        params = inspect.signature(callable_obj).parameters
    except (ValueError, TypeError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _load_litert_engine(model_path: str, backend: str, max_num_tokens: Optional[int]) -> litert_lm.Engine:
    """Inicializa litert_lm.Engine con backend GPU o CPU."""
    cache_dir = Path.home() / ".cache" / "asistenteiacode" / "litert"
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_kwargs: Dict[str, Any] = {
        "cache_dir": str(cache_dir),
        "enable_speculative_decoding": True,
    }
    if max_num_tokens and max_num_tokens > 0:
        raw_kwargs["max_num_tokens"] = max_num_tokens
    kwargs = _filter_supported_kwargs(litert_lm.Engine, raw_kwargs)

    be_lower = backend.lower()
    if be_lower == "gpu":
        try:
            # vision_backend=CPU evita fallos de compilación de shaders en NVIDIA.
            return litert_lm.Engine(
                model_path,
                backend=litert_lm.Backend.GPU(),
                vision_backend=litert_lm.Backend.CPU(),
                audio_backend=litert_lm.Backend.CPU(),
                **kwargs,
            )
        except Exception as exc:
            logger.warning("Fallo carga LiteRT en GPU (%s); probando fallback CPU...", exc)

    return litert_lm.Engine(
        model_path,
        backend=litert_lm.Backend.CPU(),
        vision_backend=litert_lm.Backend.CPU(),
        audio_backend=litert_lm.Backend.CPU(),
        **kwargs,
    )


def _make_sampler(body: Dict[str, Any]):
    """Construye SamplerConfig opcional cuando el cliente envía temperatura/top_p."""
    SamplerConfig = getattr(litert_lm, "SamplerConfig", None)
    if SamplerConfig is None:
        return None
    temp = body.get("temperature")
    top_p = body.get("top_p")
    top_k = body.get("top_k")
    seed = body.get("seed")
    if temp is None and top_p is None and top_k is None and seed is None:
        return None
    try:
        return SamplerConfig(
            temperature=float(temp) if temp is not None else 0.6,
            top_p=float(top_p) if top_p is not None else 0.95,
            top_k=int(top_k) if top_k is not None else 40,
            seed=int(seed) if seed is not None else None,
        )
    except Exception:
        return None


def _create_conv(engine: Any, context_messages: List[Dict[str, Any]], tools: list, sampler: Any):
    kwargs: Dict[str, Any] = {
        "messages": context_messages,
        "tools": tools or None,
        "automatic_tool_calling": False,
    }
    if sampler is not None:
        kwargs["sampler_config"] = sampler
    return engine.create_conversation(**_filter_supported_kwargs(engine.create_conversation, kwargs))


def create_app(
    model_path: str,
    model_id: str,
    backend: str = "gpu",
    max_num_tokens: Optional[int] = None,
    engine_factory=None,
) -> FastAPI:
    """Construye la app FastAPI OpenAI-compatible para el modelo LiteRT indicado."""
    state: Dict[str, Any] = {"engine": None, "lock": asyncio.Lock()}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        factory = engine_factory or _load_litert_engine
        state["engine"] = factory(model_path, backend, max_num_tokens)
        logger.info("LiteRT listo: %s (backend=%s, ctx=%s)", model_id, backend, max_num_tokens)
        try:
            yield
        finally:
            eng = state.get("engine")
            if eng is not None and hasattr(eng, "close"):
                eng.close()
            state["engine"] = None

    app = FastAPI(title="AsistenteIACode LiteRT Server", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "backend": f"litert-{backend}", "model": model_id}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local-litert",
            }],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        engine = state.get("engine")
        if engine is None:
            raise HTTPException(status_code=503, detail="Motor LiteRT no inicializado.")

        body = await request.json()
        messages = body.get("messages") or []
        try:
            context_messages, last_message = convert_openai_messages(messages)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        proxy_tools = build_proxy_tools(body.get("tools"))
        sampler = None if proxy_tools else _make_sampler(body)
        stream = bool(body.get("stream", False))
        resp_model = body.get("model") or model_id
        cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        if not stream:
            def _run_sync():
                with _create_conv(engine, context_messages, proxy_tools, sampler) as conv:
                    return conv.send_message(last_message)

            async with state["lock"]:
                raw = await asyncio.to_thread(_run_sync)

            text = "".join(
                item.get("text", "")
                for item in (raw.get("content") or [])
                if isinstance(item, dict) and item.get("type") == "text"
            ).replace("\u2581", " ")
            raw_calls = raw.get("tool_calls") or []
            msg_out: Dict[str, Any] = {"role": "assistant", "content": text or None}
            finish_reason = "stop"
            if raw_calls:
                msg_out["tool_calls"] = [
                    {k: v for k, v in tc.items() if k != "index"}
                    for tc in format_tool_calls_openai(raw_calls)
                ]
                finish_reason = "tool_calls"
            elif msg_out["content"] is None:
                msg_out["content"] = ""

            return JSONResponse({
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": resp_model,
                "choices": [{
                    "index": 0,
                    "message": msg_out,
                    "finish_reason": finish_reason,
                }],
            })

        async def _sse_gen():
            q: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _worker():
                try:
                    with _create_conv(engine, context_messages, proxy_tools, sampler) as conv:
                        for chunk in conv.send_message_async(last_message):
                            if not isinstance(chunk, dict):
                                continue
                            txt = "".join(
                                item.get("text", "")
                                for item in (chunk.get("content") or [])
                                if isinstance(item, dict) and item.get("type") == "text"
                            ).replace("\u2581", " ")
                            if txt:
                                loop.call_soon_threadsafe(q.put_nowait, ("text", txt))
                            if chunk.get("tool_calls"):
                                loop.call_soon_threadsafe(q.put_nowait, ("tools", chunk["tool_calls"]))
                    loop.call_soon_threadsafe(q.put_nowait, ("done", None))
                except Exception as exc:  # noqa: BLE001
                    loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))

            async with state["lock"]:
                task = asyncio.create_task(asyncio.to_thread(_worker))
                initial = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": resp_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(initial, ensure_ascii=False)}\n\n".encode("utf-8")

                finish_reason = "stop"
                while True:
                    kind, payload = await q.get()
                    if kind == "text":
                        pkt = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8")
                    elif kind == "tools":
                        finish_reason = "tool_calls"
                        pkt = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{
                                "index": 0,
                                "delta": {"tool_calls": format_tool_calls_openai(payload)},
                                "finish_reason": None,
                            }],
                        }
                        yield f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8")
                    elif kind == "error":
                        pkt = {"error": {"message": payload, "type": "server_error"}}
                        yield f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8")
                        break
                    elif kind == "done":
                        pkt = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        yield f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8")
                        break
                await task
                yield b"data: [DONE]\n\n"

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    return app


def main():
    parser = argparse.ArgumentParser(description="Servidor OpenAI-compatible para LiteRT-LM.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--backend", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--ctx", type=int, default=0)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = create_app(
        model_path=args.model_path,
        model_id=args.model_id,
        backend=args.backend,
        max_num_tokens=(args.ctx if args.ctx > 0 else None),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
