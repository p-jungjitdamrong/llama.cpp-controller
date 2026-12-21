"""HTTP + websocket API and static hosting for the dashboard."""

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Panuwat Jungjitdamrong

from __future__ import annotations

import asyncio
import base64
import contextlib
import email.parser
import email.policy
import json
import os
import re
import secrets
import shutil
import signal
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import httpx
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import __author__, __url__, __version__, hub
from .config import Config, LaunchParams
from .hub import Downloader
from .imagegen import (COMPONENTS, WEIGHT_SUFFIXES, ImageGenerator, ImageParams,
                        discover as discover_components, output_suffix, preset_only)
from .metrics import Monitor
from .models import ModelIndex
from .supervisor import ServerInstance, SupervisorPool, find_external_servers
from .tuner import Tuner, build_candidates, default_candidates, suggested_sweep

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def create_app(cfg: Config) -> FastAPI:
    monitor = Monitor(history_size=cfg.history_size)
    index = ModelIndex()
    pool = SupervisorPool(cfg)
    downloader = Downloader(cfg.download_dir())
    clients: set[WebSocket] = set()

    def broadcast(kind: str, data: Any) -> None:
        payload = json.dumps({"type": kind, "data": data})
        for ws in list(clients):
            asyncio.create_task(_push(ws, payload))

    async def _push(ws: WebSocket, payload: str) -> None:
        try:
            await ws.send_text(payload)
        except Exception:
            clients.discard(ws)

    tuner = Tuner(cfg, pool, lambda event: broadcast("bench", event))
    async def free_gpu_for_image() -> list[str]:
        """Get resident chat models out of an image job's way, across every router."""
        freed: list[str] = []
        for instance in pool.ready():
            if instance.is_router:
                freed += await instance.unload_resident_models()
        return freed

    images = ImageGenerator(cfg, lambda event: broadcast("image", event),
                            free_gpu=free_gpu_for_image)

    def instance_or_404(instance_id: Any) -> ServerInstance:
        try:
            instance = pool.get(int(instance_id))
        except (TypeError, ValueError):
            instance = None
        if instance is None:
            raise HTTPException(404, f"no instance with id {instance_id}")
        return instance

    async def sampler() -> None:
        """One 1 Hz sampling loop shared by every connected client."""
        while True:
            try:
                # off the event loop: some GPU backends shell out to a tool
                sample = await asyncio.to_thread(monitor.sample_many, pool.pids)
                servers = pool.status()
                for status in servers:
                    status["process"] = sample["processes"].get(status["pid"]) if status["pid"] else None
                sample["servers"] = servers
                sample["downloads"] = downloader.public()
                payload = json.dumps({"type": "metrics", "data": sample})
                for ws in list(clients):
                    try:
                        await ws.send_text(payload)
                    except Exception:
                        clients.discard(ws)
            except Exception as exc:  # keep the loop alive whatever happens
                print(f"[sampler] {exc!r}")
            await asyncio.sleep(1.0)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(sampler())
        # in the background, so the dashboard is reachable while models load
        boot = asyncio.create_task(pool.autostart(cfg.autostart))
        try:
            yield
        finally:
            for pending in (task, boot):
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await pending
            await pool.shutdown()

    app = FastAPI(title="llama-controller", docs_url="/api/docs", lifespan=lifespan)

    # ------------------------------------------------------------------ auth

    # The page itself stays open so the browser can load it and ask for a token;
    # everything that reads state or changes it is behind the check.
    PUBLIC_PREFIXES = ("/static", "/favicon")

    def token_of(request: Request) -> str:
        header = request.headers.get("authorization", "")
        if header.lower().startswith("bearer "):
            return header[7:].strip()
        return request.headers.get("x-api-key", "") or request.query_params.get("token", "")

    def allowed(token: str, host: str) -> bool:
        if not cfg.auth_enabled or not cfg.auth_token:
            return True
        if cfg.auth_allow_localhost and host in ("127.0.0.1", "::1", "localhost"):
            return True
        return secrets.compare_digest(token or "", cfg.auth_token)

    @app.middleware("http")
    async def check_token(request: Request, call_next):
        path = request.url.path
        host = request.client.host if request.client else ""
        if path == "/" or path.startswith(PUBLIC_PREFIXES) or allowed(token_of(request), host):
            return await call_next(request)
        return JSONResponse({"detail": "authentication required"}, status_code=401)

    @app.get("/api/auth")
    async def auth_status() -> dict[str, Any]:
        return {"enabled": cfg.auth_enabled, "has_token": bool(cfg.auth_token),
                "allow_localhost": cfg.auth_allow_localhost}

    @app.post("/api/auth")
    async def auth_configure(payload: dict = Body(...)) -> dict[str, Any]:
        """Turn access control on or off. The token is returned only when minted."""
        token = None
        if "allow_localhost" in payload:
            cfg.auth_allow_localhost = bool(payload["allow_localhost"])
        if payload.get("enabled") is not None:
            cfg.auth_enabled = bool(payload["enabled"])
        if cfg.auth_enabled and (not cfg.auth_token or payload.get("rotate")):
            token = secrets.token_urlsafe(32)
            cfg.auth_token = token
        cfg.save()
        return {"enabled": cfg.auth_enabled, "allow_localhost": cfg.auth_allow_localhost,
                "has_token": bool(cfg.auth_token), "token": token}

    # ------------------------------------------------------------------ meta

    @app.get("/api/info")
    async def info() -> dict[str, Any]:
        return {
            "system": monitor.static_info(),
            "config": cfg.public_dict(),
            "server_bin_exists": cfg.server_bin.is_file(),
            "external_servers": find_external_servers(exclude_pids=pool.pids),
            "download_dir": str(downloader.dest_dir),
            "app": {"version": __version__, "author": __author__, "url": __url__},
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return cfg.public_dict()

    # What a preset may carry: "model" names the diffusion model or checkpoint,
    # the rest are ImageParams fields. Anything else is a typo that would be
    # saved and then silently ignored at generation time.
    ALLOWED_PRESET_FIELDS = {"model"} | {f.name for f in fields(ImageParams)}

    @app.post("/api/config")
    async def set_config(patch: dict = Body(...)) -> dict[str, Any]:
        if "llama_server_bin" in patch:
            binary = Path(patch["llama_server_bin"]).expanduser()
            if not binary.is_file():
                raise HTTPException(400, f"no llama-server at {binary}")
            cfg.llama_server_bin = patch["llama_server_bin"]
        if "model_dirs" in patch:
            dirs = [d for d in patch["model_dirs"] if str(d).strip()]
            if not dirs:
                raise HTTPException(400, "at least one model directory is required")
            missing = [d for d in dirs if not Path(d).expanduser().is_dir()]
            if missing:
                raise HTTPException(400, f"not a directory: {', '.join(missing)}")
            cfg.model_dirs = dirs
            downloader.dest_dir = cfg.download_dir()
        for key in ("history_size", "log_buffer_lines"):
            if key in patch:
                try:
                    setattr(cfg, key, max(10, int(patch[key])))
                except (TypeError, ValueError):
                    raise HTTPException(400, f"{key} must be a number") from None
        if "sd_cli_bin" in patch:
            raw = str(patch["sd_cli_bin"]).strip()
            # empty switches the Images tab off, which is a valid thing to want
            if raw and not Path(raw).expanduser().is_file():
                raise HTTPException(400, f"no sd-cli at {Path(raw).expanduser()}")
            cfg.sd_cli_bin = raw
        if "sd_model_dir" in patch:
            raw = str(patch["sd_model_dir"]).strip()
            if raw and not Path(raw).expanduser().is_dir():
                raise HTTPException(400, f"not a directory: {raw}")
            cfg.sd_model_dir = raw
        if "image_output_dir" in patch:
            raw = str(patch["image_output_dir"]).strip()
            if not raw:
                raise HTTPException(400, "an output directory is required")
            cfg.image_output_dir = raw
        if "api_presets" in patch:
            # Named setups for API callers. Hand-editing config.json meant
            # stopping the controller first, because it holds the config in
            # memory and writes the whole file back on the next save.
            presets = patch["api_presets"]
            if not isinstance(presets, dict):
                raise HTTPException(400, "api_presets must be an object")
            for name, body in presets.items():
                if not isinstance(body, dict):
                    raise HTTPException(400, f"preset {name!r} must be an object")
                unknown = set(body) - ALLOWED_PRESET_FIELDS
                if unknown:
                    raise HTTPException(400, f"preset {name!r} has unknown field(s): "
                                             f"{', '.join(sorted(unknown))}")
            cfg.api_presets = presets
        if "api_default_preset" in patch:
            wanted = str(patch["api_default_preset"] or "")
            if wanted and wanted not in (cfg.api_presets or {}):
                raise HTTPException(400, f"no preset named {wanted!r}")
            cfg.api_default_preset = wanted
        if "hf_token" in patch:
            # sent only when the field was actually edited, so saving the page
            # with it left blank keeps the stored token rather than wiping it
            cfg.hf_token = str(patch["hf_token"]).strip()
        if "defaults" in patch:
            cfg.defaults = LaunchParams.from_dict(patch["defaults"])
        cfg.save()
        return cfg.public_dict()

    # ---------------------------------------------------------------- models

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        found, skipped = await asyncio.to_thread(index.scan, cfg.resolved_model_dirs())
        running = {i.model_path: i.params.port for i in pool.instances.values() if i.pid}
        autostarted = {e.get("model_path") for e in cfg.autostart}
        for entry in found:
            entry["params"] = asdict(cfg.params_for(entry["path"]))
            entry["running_port"] = running.get(entry["path"])
            entry["autostart"] = entry["path"] in autostarted
            entry["benchmark"] = cfg.benchmarks.get(entry["path"])
            entry["has_preset"] = entry["path"] in cfg.presets

        dirs = []
        for directory in cfg.resolved_model_dirs():
            info: dict[str, Any] = {"path": str(directory), "exists": directory.is_dir()}
            if info["exists"]:
                with contextlib.suppress(OSError):
                    usage = shutil.disk_usage(directory)
                    info["free"] = usage.free
                    info["total"] = usage.total
                info["size"] = sum(m["size"] for m in found
                                   if m["dir"].startswith(str(directory)))
            dirs.append(info)

        return {
            "models": found,
            "skipped": skipped,
            "dirs": [str(d) for d in cfg.resolved_model_dirs()],
            "dir_info": dirs,
            "download_dir": str(downloader.dest_dir),
        }

    @app.post("/api/models/delete")
    async def delete_model(payload: dict = Body(...)) -> dict[str, Any]:
        """Delete a GGUF file. Only inside a configured directory, never in use."""
        raw = payload.get("path") or ""
        if not payload.get("confirm"):
            raise HTTPException(400, "confirm must be true")
        target = Path(raw).expanduser().resolve()
        if target.suffix.lower() != ".gguf" or not target.is_file():
            raise HTTPException(400, f"not a gguf file: {target}")
        roots = [d.resolve() for d in cfg.resolved_model_dirs()]
        if not any(target == root or root in target.parents for root in roots):
            raise HTTPException(403, "file is outside the configured model directories")
        for instance in pool.instances.values():
            if instance.pid and Path(instance.model_path).resolve() == target:
                raise HTTPException(409,
                                    f"{target.name} is being served on port "
                                    f"{instance.params.port} — stop it first")
        size = target.stat().st_size
        target.unlink()
        pool.log(f"deleted model {target} ({size / 1024**3:.2f} GB)")
        cfg.presets.pop(str(target), None)
        cfg.autostart = [e for e in cfg.autostart
                         if Path(e.get("model_path", "")).resolve() != target]
        cfg.save()
        return {"deleted": str(target), "freed": size}

    # ------------------------------------------------------------ benchmark

    @app.get("/api/bench")
    async def bench_status() -> dict[str, Any]:
        run = tuner.run
        return {
            "running": bool(run),
            "run_id": run.id if run else None,
            "model_path": run.model_path if run else None,
            "results": {path: record for path, record in cfg.benchmarks.items()},
        }

    @app.post("/api/bench/run")
    async def bench_run(payload: dict = Body(...)) -> dict[str, Any]:
        model_path = payload.get("model_path")
        if not model_path:
            raise HTTPException(400, "model_path is required")
        if tuner.busy:
            raise HTTPException(409, "a benchmark is already running")
        # a port of its own so a sweep never disturbs what is already serving
        port = int(payload.get("port") or 8199)
        candidates = payload.get("candidates")
        if not candidates and payload.get("sweep"):
            try:
                candidates = build_candidates(payload["sweep"],
                                              cfg.params_for(model_path), model_path)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
        try:
            run = tuner.start(model_path, port, candidates,
                              payload.get("ctx_size"),
                              bool(payload.get("stop_running")),
                              int(payload.get("repeats") or 1))
        except FileNotFoundError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            # 409 so the UI can offer to stop it and put it back
            raise HTTPException(409, str(exc)) from exc
        return {"run_id": run.id, "total": run.total}

    @app.post("/api/bench/cancel")
    async def bench_cancel(payload: dict = Body(...)) -> dict[str, Any]:
        if not tuner.cancel(payload.get("run_id") or ""):
            raise HTTPException(404, "no such run")
        return {"ok": True}

    @app.post("/api/bench/apply")
    async def bench_apply(payload: dict = Body(...)) -> dict[str, Any]:
        """Save a measured configuration as this model's settings."""
        model_path = payload.get("model_path") or ""
        record = cfg.benchmarks.get(model_path)
        if not record or not record.get("best"):
            raise HTTPException(404, "no benchmark result for that model")
        chosen = payload.get("result") or record["best"]
        params = asdict(cfg.params_for(model_path))
        for key in ("n_gpu_layers", "threads"):
            if chosen.get(key) is not None:
                params[key] = chosen[key]
        if record.get("ctx_size"):
            params["ctx_size"] = record["ctx_size"]
        cfg.presets[model_path] = params
        cfg.save()
        return {"model_path": model_path, "params": params}

    @app.get("/api/bench/candidates")
    async def bench_candidates(model_path: str) -> dict[str, Any]:
        """What to offer in the sweep form, sized to this particular model."""
        base = cfg.params_for(model_path)
        from .gguf import read_metadata
        return {"candidates": default_candidates(base),
                "layers": read_metadata(Path(model_path)).get("n_layer"),
                "suggested": suggested_sweep(model_path, base),
                "current": {"n_gpu_layers": base.n_gpu_layers, "threads": base.threads,
                            "ctx_size": base.ctx_size, "batch_size": base.batch_size},
                "max_candidates": 32}

    @app.post("/api/bench/preview")
    async def bench_preview(payload: dict = Body(...)) -> dict[str, Any]:
        """Expand a sweep without running it, so the UI can show the cost."""
        try:
            model_path = payload.get("model_path", "")
            candidates = build_candidates(payload.get("sweep") or {},
                                          cfg.params_for(model_path), model_path)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"candidates": candidates, "count": len(candidates)}

    # ------------------------------------------------------------- processes

    @app.get("/api/processes")
    async def processes() -> dict[str, Any]:
        return {"external": find_external_servers(exclude_pids=pool.pids),
                "ours": sorted(pool.pids)}

    @app.post("/api/processes/kill")
    async def kill_process(payload: dict = Body(...)) -> dict[str, Any]:
        """Kill a llama-server this controller does not manage."""
        try:
            pid = int(payload.get("pid"))
        except (TypeError, ValueError):
            raise HTTPException(400, "pid is required") from None
        if pid in pool.pids:
            raise HTTPException(409, "that process is one of ours — use stop instead")
        target = next((p for p in find_external_servers(exclude_pids=pool.pids)
                       if p["pid"] == pid), None)
        if target is None:
            raise HTTPException(404, f"no external llama-server with pid {pid}")

        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                break
            except PermissionError as exc:
                raise HTTPException(403, f"not allowed to signal pid {pid} "
                                         f"(different user?)") from exc
            for _ in range(20):
                await asyncio.sleep(0.25)
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pool.log(f"killed external llama-server pid {pid}")
                    return {"killed": pid, "signal": sig.name}
        raise HTTPException(500, f"pid {pid} is still alive after SIGKILL")

    # ------------------------------------------------------- huggingface hub

    @app.get("/api/hub/search")
    async def hub_search(q: str, limit: int = 20) -> dict[str, Any]:
        if not q.strip():
            return {"results": []}
        try:
            return {"results": await hub.search(q.strip(), limit, token=cfg.hf_token)}
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"hugging face unreachable: {exc}") from exc

    @app.get("/api/hub/files")
    async def hub_files(repo: str) -> dict[str, Any]:
        try:
            files = await hub.list_files(repo, token=cfg.hf_token)
        except httpx.HTTPStatusError as exc:
            raise HTTPException(exc.response.status_code, f"repo not found: {repo}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"hugging face unreachable: {exc}") from exc
        return {"repo": repo, "files": files}

    @app.post("/api/hub/download")
    async def hub_download(payload: dict = Body(...)) -> dict[str, Any]:
        repo, path = payload.get("repo"), payload.get("path")
        if not repo or not path:
            raise HTTPException(400, "repo and path are required")
        try:
            job = downloader.start(repo, path, token=cfg.hf_token)
        except (ValueError, FileExistsError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return job.public()

    @app.get("/api/hub/downloads")
    async def hub_downloads() -> dict[str, Any]:
        return {"downloads": downloader.public(), "dest": str(downloader.dest_dir)}

    @app.post("/api/hub/cancel")
    async def hub_cancel(payload: dict = Body(...)) -> dict[str, Any]:
        job_id = payload.get("id")
        if not downloader.cancel(int(job_id)) and not downloader.forget(int(job_id)):
            raise HTTPException(404, "no such download")
        return {"ok": True}

    # --------------------------------------------------------------- servers

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {"instances": pool.status()}

    @app.post("/api/server/start")
    async def start(payload: dict = Body(...)) -> dict[str, Any]:
        params = LaunchParams.from_dict(payload.get("params") or {})
        model_path = payload.get("model_path") or ""
        if params.mode != "router" and not model_path:
            raise HTTPException(400, "model_path is required")
        try:
            result = await pool.start(model_path, params, force=bool(payload.get("force")))
        except MemoryError as exc:
            # 507 so the UI can offer "start anyway" instead of just failing
            raise HTTPException(507, str(exc)) from exc
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc

        if params.mode == "router":
            cfg.defaults.models_dir = params.models_dir
        else:
            cfg.presets[model_path] = asdict(params)
            cfg.last_model = model_path
        cfg.save()
        return result

    @app.post("/api/server/stop")
    async def stop(payload: dict = Body(default={})) -> dict[str, Any]:
        instance = instance_or_404(payload.get("id"))
        await instance.stop()
        return instance.status()

    @app.post("/api/server/restart")
    async def restart(payload: dict = Body(default={})) -> dict[str, Any]:
        instance = instance_or_404(payload.get("id"))
        return await pool.restart(instance.id)

    @app.post("/api/server/remove")
    async def remove(payload: dict = Body(default={})) -> dict[str, Any]:
        instance = instance_or_404(payload.get("id"))
        if instance.pid:
            raise HTTPException(409, "instance is still running — stop it first")
        await pool.remove(instance.id)
        return {"ok": True}

    @app.post("/api/server/clear-port")
    async def clear_port(payload: dict = Body(default={})) -> dict[str, Any]:
        port = int(payload.get("port") or cfg.defaults.port)
        host = payload.get("host") or cfg.defaults.host
        try:
            cleared = await pool.clear_port(host, port)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"cleared": cleared, "port": port}

    # ------------------------------------------------------------- autostart

    @app.get("/api/autostart")
    async def get_autostart() -> dict[str, Any]:
        return {"entries": cfg.autostart}

    @app.post("/api/autostart")
    async def set_autostart(payload: dict = Body(default={})) -> dict[str, Any]:
        """Save the servers to bring up on boot — by default whatever runs now."""
        if "entries" in payload:
            cfg.autostart = payload["entries"] or []
        else:
            cfg.autostart = [
                {"model_path": instance.model_path, "params": asdict(instance.params)}
                for instance in sorted(pool.instances.values(), key=lambda i: i.id)
                if instance.pid
            ]
        cfg.save()
        return {"entries": cfg.autostart}

    # ---------------------------------------------------------------- router

    # declared before the {action} route below, which would otherwise swallow it
    @app.post("/api/router/refresh")
    async def router_refresh(payload: dict = Body(...)) -> dict[str, Any]:
        instance = instance_or_404(payload.get("id"))
        await instance.refresh_router_models()
        return {"models": instance.router_models}

    @app.post("/api/router/{action}")
    async def router_action(action: str, payload: dict = Body(...)) -> dict[str, Any]:
        if action not in ("load", "unload"):
            raise HTTPException(404, "unknown router action")
        instance = instance_or_404(payload.get("id"))
        model_id = payload.get("model")
        if not model_id:
            raise HTTPException(400, "model is required")
        try:
            return await instance.router_action(action, model_id)
        except RuntimeError as exc:
            raise HTTPException(400, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"router unreachable: {exc}") from exc

    # ------------------------------------------------------------------ logs

    @app.get("/api/logs")
    async def logs(limit: int = 500, instance: int | None = None) -> dict[str, Any]:
        return {"logs": pool.recent_logs(limit, instance)}

    @app.get("/api/metrics/history")
    async def history() -> dict[str, Any]:
        return {"history": list(monitor.history)}

    # ------------------------------------------------------------- websocket

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        host = ws.client.host if ws.client else ""
        if not allowed(ws.query_params.get("token", ""), host):
            await ws.close(code=1008, reason="authentication required")
            return
        await ws.accept()
        clients.add(ws)
        queue = pool.subscribe()
        try:
            await ws.send_text(json.dumps({
                "type": "hello",
                "data": {
                    "system": monitor.static_info(),
                    "servers": pool.status(),
                    "logs": pool.recent_logs(300),
                    "history": list(monitor.history)[-120:],
                },
            }))
            while True:
                record = await queue.get()
                await ws.send_text(json.dumps({"type": "log", "data": record}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            clients.discard(ws)
            pool.unsubscribe(queue)

    # ------------------------------------------------------ chat passthrough

    @app.post("/api/chat")
    async def chat(payload: dict = Body(...)) -> Any:
        """Forward a chat completion to one running server, streaming back."""
        instance_id = payload.pop("instance", None)
        instance = instance_or_404(instance_id) if instance_id is not None else None
        if instance is None:
            candidates = pool.ready()
            if not candidates:
                raise HTTPException(409, "no llama-server is ready")
            instance = candidates[0]
        if instance.state.value != "ready":
            raise HTTPException(409, f"{instance.name} is not ready")

        body = {"stream": True, **payload}
        url = f"{instance.base_url}/v1/chat/completions"

        async def relay():
            timeout = httpx.Timeout(10.0, read=600.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                try:
                    async with client.stream("POST", url, json=body) as response:
                        async for chunk in response.aiter_raw():
                            yield chunk
                except httpx.HTTPError as exc:
                    yield f"data: {json.dumps({'error': str(exc)})}\n\n".encode()

        return StreamingResponse(relay(), media_type="text/event-stream")

    @app.api_route("/proxy/{instance_id}/{path:path}", methods=["GET", "POST"])
    async def proxy(instance_id: int, path: str, request: Request) -> Any:
        """Thin passthrough to a server's own endpoints (/slots, /metrics …)."""
        instance = instance_or_404(instance_id)
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                response = await client.request(
                    request.method,
                    f"{instance.base_url}/{path}",
                    content=await request.body(),
                    headers={"content-type": request.headers.get("content-type",
                                                                 "application/json")},
                )
            except httpx.HTTPError as exc:
                raise HTTPException(502, f"llama-server unreachable: {exc}") from exc
        return StreamingResponse(iter([response.content]), status_code=response.status_code,
                                 media_type=response.headers.get("content-type", "text/plain"))

    # ---------------------------------------------------------------- images

    @app.get("/api/images/config")
    async def images_config() -> dict[str, Any]:
        ok, why = images.ready()
        return {
            "enabled": ok,
            "reason": why,
            "sd_cli_bin": cfg.sd_cli_bin,
            "sd_model_dir": cfg.sd_model_dir,
            "output_dir": str(images.output_dir()),
            "components": discover_components(cfg.sd_model_dir),
            "last": cfg.image_last,
            "presets": cfg.image_presets,
            "defaults": asdict(ImageParams()),
        }

    @app.get("/api/images/jobs")
    async def images_jobs() -> dict[str, Any]:
        return {"jobs": images.public(), "gallery": images.gallery()}

    @app.post("/api/images/generate")
    async def images_generate(payload: dict = Body(...)) -> dict[str, Any]:
        params = ImageParams.from_dict(payload.get("params") or {})
        try:
            job = await images.start(params)
        except MemoryError as exc:
            raise HTTPException(507, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(400, f"missing file: {exc}") from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        # the panel comes back the way it was left, prompt and all. This is the
        # panel's own scratch state and is deliberately not the model's saved
        # default: generating is how you try something, and trying something
        # should not change what the next API caller gets. Saving is a button.
        cfg.image_last = asdict(params)
        cfg.save()
        return job.public()

    @app.post("/api/images/defaults")
    async def images_save_defaults(payload: dict = Body(...)) -> dict[str, Any]:
        """Store the form's settings as this model's default, on purpose.

        Only the setup half is kept. The prompt, reference images and seed in
        the form belong to the picture being made, and a default that carried
        them would hand the next API caller someone else's experiment.
        """
        params = ImageParams.from_dict(payload.get("params") or {})
        model = params.diffusion_model or params.checkpoint
        if not model:
            raise HTTPException(400, "choose a model before saving its defaults")
        cfg.image_presets[model] = preset_only(asdict(params))
        cfg.save()
        return {"model": model, "saved": cfg.image_presets[model]}

    @app.delete("/api/images/defaults")
    async def images_clear_defaults(model: str = "") -> dict[str, Any]:
        """Forget a model's saved default, so its components are guessed again."""
        if model not in (cfg.image_presets or {}):
            raise HTTPException(404, f"nothing saved for {model!r}")
        cfg.image_presets.pop(model)
        cfg.save()
        return {"model": model, "cleared": True}

    @app.post("/api/images/cancel")
    async def images_cancel(payload: dict = Body(default={})) -> dict[str, Any]:
        job_id = payload.get("id")
        if job_id is None:
            current = images.current()
            job_id = current.id if current else None
        if job_id is None or not images.cancel(int(job_id)):
            raise HTTPException(404, "no running generation")
        return {"cancelled": int(job_id)}

    @app.get("/api/images/file/{name}")
    async def images_file(name: str) -> FileResponse:
        try:
            return FileResponse(images.resolve_output(name))
        except FileNotFoundError:
            raise HTTPException(404, f"no image named {name}") from None

    @app.post("/api/images/upload")
    async def images_upload(payload: dict = Body(...)) -> dict[str, Any]:
        """Store a reference image sent as a data URL and hand back its path."""
        data_url = str(payload.get("data") or "")
        name = Path(str(payload.get("name") or "ref")).name
        if "," not in data_url:
            raise HTTPException(400, "expected a data: URL")
        header, encoded = data_url.split(",", 1)
        if not header.startswith("data:image/"):
            raise HTTPException(400, "only images can be used as a reference")
        try:
            blob = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            raise HTTPException(400, "reference image is not valid base64") from None
        if len(blob) > 24 << 20:
            raise HTTPException(413, "reference image is larger than 24 MB")
        suffix = Path(name).suffix.lower()
        if suffix not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            suffix = ".png"
        ref_dir = images.ref_dir()
        ref_dir.mkdir(parents=True, exist_ok=True)
        dest = ref_dir / f"ref-{int(time.time() * 1000)}{suffix}"
        dest.write_bytes(blob)
        return {"path": str(dest), "name": dest.name, "size": len(blob)}

    # a text encoder runs to several gigabytes; this only stops a runaway upload
    LORA_MAX_BYTES = 16 << 30
    LORA_SUFFIXES = tuple(WEIGHT_SUFFIXES)

    # its own downloader, so component fetches never appear among the model
    # downloads in the Download tab, which reads a different list
    lora_downloads = Downloader(Path(cfg.sd_model_dir).expanduser() / "loras")

    def component_dir(kind: str) -> Path:
        """The folder one kind of component lives in.

        Read fresh each time, because Settings can move the component
        directory, and checked against the known kinds, because the name
        arrives from the browser and is joined onto a path.
        """
        key = str(kind or "loras").strip()
        if key not in COMPONENTS:
            raise HTTPException(400, f"unknown component {key!r} — "
                                     f"one of {', '.join(COMPONENTS)}")
        return Path(cfg.sd_model_dir).expanduser() / key

    def parse_hf_target(text: str) -> tuple[str, str]:
        """A Hugging Face link or `owner/name` as (repo, file path or "").

        Takes the page URL, a blob or resolve link, or the bare id, because
        those are what a person actually has to hand: the address bar, or the
        id printed on the model card.
        """
        raw = re.sub(r"^https?://(?:www\.)?huggingface\.co/", "", str(text or "").strip())
        raw = raw.split("?", 1)[0].split("#", 1)[0].strip("/")
        if not raw:
            raise HTTPException(400, "paste a Hugging Face link, or an owner/name id")
        parts = raw.split("/")
        if parts[0] in ("datasets", "spaces", "collections"):
            raise HTTPException(400, f"that is a {parts[0]} link, not a model")
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise HTTPException(400, f"{text!r} does not name a Hugging Face model")
        repo, rest = "/".join(parts[:2]), parts[2:]
        if rest and rest[0] in ("blob", "resolve"):
            return repo, "/".join(rest[2:])     # drop the revision segment too
        if rest and rest[0] == "tree":
            return repo, ""
        return repo, "/".join(rest)

    # Searching for an adapter and searching for a model want different hits:
    # "flux klein" tagged lora finds adapters for it, untagged it finds the
    # model. The destination folder already says which of the two is wanted.
    SEARCH_TAG = {"loras": "lora"}

    @app.get("/api/images/component/search")
    async def images_component_search(q: str, kind: str = "loras",
                                      limit: int = 20) -> dict[str, Any]:
        """Repos matching a plain name, so a link is not the only way in."""
        component_dir(kind)                      # rejects an unknown folder
        if not q.strip():
            return {"results": []}
        try:
            results = await hub.search(q.strip(), limit, SEARCH_TAG.get(kind, ""),
                                       cfg.hf_token)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"hugging face unreachable: {exc}") from exc
        return {"results": results}

    @app.get("/api/images/component/resolve")
    async def images_lora_resolve(url: str, kind: str = "loras") -> dict[str, Any]:
        """What a pasted link points at: the repo, and the weights inside it."""
        repo, wanted = parse_hf_target(url)
        try:
            files = await hub.list_files(repo, LORA_SUFFIXES, cfg.hf_token)
        except httpx.HTTPStatusError as exc:
            raise HTTPException(exc.response.status_code, f"repo not found: {repo}") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(502, f"hugging face unreachable: {exc}") from exc
        if not files:
            raise HTTPException(404, f"{repo} has no {', '.join(LORA_SUFFIXES)} file")
        if wanted:
            # the link named one file, so offer that rather than the whole repo
            files = [f for f in files if f["path"] == wanted] or files
        installed = {p.name for p in component_dir(kind).glob("*") if p.is_file()}
        for entry in files:
            entry["installed"] = entry["name"] in installed
        # A gated repo lists its files to anyone and refuses the bytes, so the
        # warning has to come now — by download time the choice is already made.
        gated = False
        with contextlib.suppress(httpx.HTTPError):
            gated = bool((await hub.repo_info(repo, cfg.hf_token)).get("gated"))
        return {"repo": repo, "files": files, "wanted": wanted,
                "gated": gated and not cfg.hf_token}

    @app.post("/api/images/component/fetch")
    async def images_lora_fetch(payload: dict = Body(...)) -> dict[str, Any]:
        """Download one weight file straight into its component folder."""
        repo, path = str(payload.get("repo") or ""), str(payload.get("path") or "")
        if not repo or not path:
            raise HTTPException(400, "repo and path are required")
        directory = component_dir(payload.get("kind") or "loras")
        try:
            job = lora_downloads.start(repo, path, directory, LORA_SUFFIXES, cfg.hf_token)
        except (ValueError, FileExistsError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return job.public()

    @app.get("/api/images/component/downloads")
    async def images_lora_downloads(kind: str = "loras") -> dict[str, Any]:
        return {"downloads": lora_downloads.public(), "dest": str(component_dir(kind))}

    @app.post("/api/images/component/cancel")
    async def images_lora_cancel(payload: dict = Body(...)) -> dict[str, Any]:
        job_id = int(payload.get("id") or 0)
        if not lora_downloads.cancel(job_id) and not lora_downloads.forget(job_id):
            raise HTTPException(404, "no such download")
        return {"ok": True}

    @app.post("/api/images/component/upload")
    async def images_lora_upload(request: Request) -> dict[str, Any]:
        """Install a weight file, streamed to disk rather than buffered in memory.

        The reference-image upload takes a data URL, which suits a photo and is
        hopeless here: base64 would hold the whole file, a third larger again,
        in memory before a byte reached the disk.
        """
        name = Path(str(request.query_params.get("name") or "")).name
        if not name or Path(name).suffix.lower() not in WEIGHT_SUFFIXES:
            raise HTTPException(400, f"a weight file ends in {', '.join(WEIGHT_SUFFIXES)}")
        if any(ch in Path(name).stem for ch in "<>:"):
            # the <lora:stem:weight> tag has no escape for these, so the file
            # would be unusable the moment it was installed
            raise HTTPException(400, "a weight filename cannot contain < > or :")

        directory = component_dir(request.query_params.get("kind") or "loras")
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / name
        if dest.exists():
            raise HTTPException(409, f"{name} is already installed")

        # written under a dot name first, so an upload that dies halfway cannot
        # leave a part file behind for the panel to offer as a usable component
        part = directory / f".{name}.part"
        written = 0
        try:
            with part.open("wb") as handle:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > LORA_MAX_BYTES:
                        raise HTTPException(413, "a file over 16 GB is refused")
                    handle.write(chunk)
            if not written:
                raise HTTPException(400, "the upload was empty")
            part.replace(dest)
        except HTTPException:
            part.unlink(missing_ok=True)
            raise
        except OSError as exc:
            part.unlink(missing_ok=True)
            raise HTTPException(500, f"could not write {name}: {exc}") from exc
        return {"name": name, "path": str(dest), "size": written}

    @app.post("/api/images/component/delete")
    async def images_lora_delete(payload: dict = Body(...)) -> dict[str, Any]:
        """Remove an adapter from `loras/`, and from anything that still names it.

        A preset or the last-run settings may hold the path, and a stale one
        stops the next generation with a missing-file error that points at a
        file the panel no longer shows. Forgetting the name is part of the
        delete, not a tidy-up for later.
        """
        name = Path(str(payload.get("name") or "")).name
        if not name:
            raise HTTPException(400, "which file?")
        directory = component_dir(payload.get("kind") or "loras")
        target = directory / name
        if not target.is_file():
            raise HTTPException(404, f"no {name} under {directory}")
        target.unlink()

        gone = str(target)

        def without(entry: dict[str, Any]) -> dict[str, Any]:
            kept = [l for l in entry.get("loras", []) if l.get("path") != gone]
            return {**entry, "loras": kept} if len(kept) != len(entry.get("loras", [])) else entry

        cfg.image_presets = {k: without(v) for k, v in (cfg.image_presets or {}).items()}
        cfg.image_last = without(cfg.image_last or {})
        cfg.save()
        return {"deleted": name}

    @app.post("/api/images/delete")
    async def images_delete(payload: dict = Body(...)) -> dict[str, Any]:
        try:
            path = images.resolve_output(str(payload.get("name") or ""))
        except FileNotFoundError:
            raise HTTPException(404, "no such image") from None
        path.unlink()
        return {"deleted": path.name}

    # ------------------------------------- OpenAI-compatible image endpoints

    def parse_multipart(body: bytes, content_type: str) -> dict[str, Any]:
        """Fields and files out of a multipart/form-data body, using the stdlib.

        FastAPI's own `File()`/`Form()` need python-multipart. The panel ships
        with four dependencies and one endpoint is not worth a fifth, so the
        body is handed to the email parser, which has understood MIME multipart
        since long before HTTP borrowed it.
        """
        raw = (f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n").encode() + body
        message = email.message_from_bytes(raw, policy=email.policy.default)
        fields: dict[str, Any] = {"_files": {}}
        if not message.is_multipart():
            return fields
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if not name:
                continue
            payload = part.get_payload(decode=True) or b""
            if part.get_filename():
                fields["_files"][name] = (part.get_filename(), payload)
            else:
                fields[name] = payload.decode("utf-8", "replace")
        return fields

    def find_model(wanted: str) -> tuple[str, str] | None:
        """The installed model a name refers to, or None when nothing matches.

        Diffusion models (FLUX and the like, three files) are looked up before
        single-file checkpoints (SD 1.x/SDXL), by path, file name or stem.
        """
        wanted = (wanted or "").strip()
        if not wanted:
            return None
        found = discover_components(cfg.sd_model_dir)
        for kind, key in (("diffusion", "diffusion_models"), ("checkpoint", "checkpoints")):
            for entry in found.get(key, []):
                if wanted in (entry["path"], entry["name"], Path(entry["name"]).stem):
                    return kind, entry["path"]
        return None

    def resolve_model(wanted: str) -> tuple[str, str]:
        """An OpenAI `model` name as ("diffusion" | "checkpoint", path).

        Callers send whatever their config happens to say, so a miss still
        produces a picture rather than an error. By then the default preset has
        already had its turn, and this is the last resort.
        """
        hit = find_model(wanted)
        if hit is not None:
            return hit
        found = discover_components(cfg.sd_model_dir)
        last = (cfg.image_last or {}).get("diffusion_model")
        if last and Path(last).is_file():
            return "diffusion", last
        if found.get("diffusion_models"):
            return "diffusion", found["diffusion_models"][0]["path"]
        raise HTTPException(400, f"no diffusion model installed under {cfg.sd_model_dir}")

    def resolve_lora(entry: dict[str, Any]) -> dict[str, Any]:
        """A LoRA given by file name or stem (an API caller does not know our paths) -> its path."""
        path = str(entry.get("path") or "")
        if path and Path(path).expanduser().is_absolute():
            return entry
        for found in discover_components(cfg.sd_model_dir).get("loras", []):
            if path in (found["name"], Path(found["name"]).stem):
                return {**entry, "path": found["path"]}
        raise HTTPException(400, f"no LoRA named {path!r} under {cfg.sd_model_dir}/loras")

    # FLUX.2 Klein comes in two sizes and each has its own text encoder: the 4B
    # takes Qwen3 4B, the 9B takes Qwen3 8B. Pairing them wrongly does not fail
    # loudly — it returns a picture that quietly ignored most of the prompt.
    ENCODER_FOR_SIZE = {"9b": "8b", "4b": "4b"}

    def guess_components(path: str) -> dict[str, Any]:
        """The text encoder and VAE a model probably wants, read off the folders.

        Only used when nothing has been saved for that model. A guess is better
        than borrowing another model's components, but it is still a guess, so
        it is made from the model's own name rather than from what ran last.
        """
        found = discover_components(cfg.sd_model_dir)
        stem = Path(path).stem.lower()
        guessed: dict[str, Any] = {}

        encoders = found.get("text_encoders", [])
        size = next((want for key, want in ENCODER_FOR_SIZE.items() if key in stem), "")
        pick = next((e for e in encoders if size and size in e["name"].lower()), None)
        if pick is None and len(encoders) == 1:
            pick = encoders[0]          # only one installed: no ambiguity to resolve
        if pick is not None:
            guessed["llm"] = pick["path"]

        vaes = found.get("vae", [])
        if vaes:
            guessed["vae"] = vaes[0]["path"]
        return guessed

    def preset_for(path: str) -> dict[str, Any]:
        """The saved settings for one diffusion model.

        The panel's last run is not a safe stand-in for a model that has none of
        its own: a caller naming the 9B would inherit the 4B's text encoder.
        """
        saved = (cfg.image_presets or {}).get(path)
        if saved:
            return preset_only(saved)
        last = cfg.image_last or {}
        if last.get("diffusion_model") == path:
            # the panel ran this very model last, so its components are right —
            # but its prompt, reference image and seed belong to that one run
            return preset_only(last)
        return guess_components(path)

    def apply_named_preset(data: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """Expand a `model` naming an `api_presets` entry into that preset's fields.

        The caller's own fields still win, so a preset supplies the defaults for
        a client that knows how to send little more than a prompt.
        """
        presets = cfg.api_presets or {}
        wanted = str(data.get("model") or "")
        name = wanted if wanted in presets else ""
        if not name and find_model(wanted) is None:
            # nothing installed answers to this name, and an empty one means the
            # caller expressed no preference: take the configured default rather
            # than the panel's last run, which no API caller can see
            name = cfg.api_default_preset if cfg.api_default_preset in presets else ""
        if not name:
            return data, wanted
        preset = presets[name]
        merged = dict(preset)
        merged.update({k: v for k, v in data.items() if k != "model" and v is not None})
        return merged, str(preset.get("model") or "")

    def image_params_for_request(data: dict[str, Any]) -> ImageParams:
        data, wanted = apply_named_preset(data)
        kind, path = resolve_model(wanted)
        if kind == "checkpoint":
            # a FLUX setup (text encoder, VAE, flux2 scheduler) would break a
            # checkpoint: start from the defaults instead, without a scheduler
            base: dict[str, Any] = {"scheduler": ""}
        else:
            base = preset_for(path)
        base.update({k: v for k, v in data.items() if v is not None})
        params = ImageParams.from_dict(base)
        params.loras = [resolve_lora(entry) for entry in params.loras]
        if kind == "checkpoint":
            params.checkpoint, params.diffusion_model = path, ""
            params.llm = params.vae = ""
        else:
            params.diffusion_model, params.checkpoint = path, ""
        # both are only ever set from an uploaded picture below: a caller must not
        # be able to name a path on this machine and have sd-cli read it
        params.init_image = params.mask = ""
        size = str(data.get("size") or "").strip().lower()
        if size and size != "auto":
            # reject anything unparseable rather than quietly keeping the
            # default — a caller that asked for a size wants that size
            match = re.fullmatch(r"(\d{2,5})\s*[x×]\s*(\d{2,5})", size)
            if not match:
                raise HTTPException(400, f"size should look like 512x512, not {size!r}")
            params.width, params.height = int(match.group(1)), int(match.group(2))
        return params

    async def render_images(params: ImageParams, count: int, as_url: bool,
                            request: Request) -> dict[str, Any]:
        results = []
        for index in range(count):
            shot = ImageParams.from_dict(asdict(params))
            shot.seed = params.seed + index  # n>1 must not return the same picture n times
            try:
                job = await images.run_to_completion(shot)
            except MemoryError as exc:
                raise HTTPException(507, str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(400, f"missing file: {exc}") from exc
            except (ValueError, RuntimeError) as exc:
                raise HTTPException(400, str(exc)) from exc
            if job.status != "done":
                raise HTTPException(500, job.error or f"generation {job.status}")
            if as_url:
                results.append({"url": str(request.base_url).rstrip("/")
                                + f"/api/images/file/{job.output.name}"})
            else:
                results.append({"b64_json": base64.b64encode(job.output.read_bytes()).decode()})
        return {"created": int(time.time()), "data": results,
                "output_format": output_suffix(params.output_format)}

    def image_count(raw: Any) -> int:
        try:
            count = int(raw or 1)
        except (TypeError, ValueError):
            raise HTTPException(400, "n must be a number") from None
        if not 1 <= count <= 4:
            # each one is a full diffusion run on this machine, not a cloud batch
            raise HTTPException(400, "n must be between 1 and 4")
        return count

    @app.get("/v1/models")
    async def openai_models() -> dict[str, Any]:
        """The names an OpenAI client may put in `model`.

        sd-server answered with a single "sd-cpp-local", because it holds one
        model at a time. The controller chooses a model per request, so the
        useful answer is the list `resolve_model` will actually accept.
        """
        data, seen = [], set()
        for name in (cfg.api_presets or {}):
            seen.add(name)
            entry: dict[str, Any] = {"id": name, "object": "model",
                                     "created": 0, "owned_by": "preset"}
            if name == cfg.api_default_preset:
                entry["default"] = True   # what a caller gets by naming nothing
            data.append(entry)
        found = discover_components(cfg.sd_model_dir)
        for key in ("diffusion_models", "checkpoints"):
            for entry in found.get(key, []):
                name = Path(entry["name"]).stem
                if name in seen:
                    continue   # resolve_model takes the first match, so list it once
                seen.add(name)
                try:
                    created = int(Path(entry["path"]).stat().st_mtime)
                except OSError:
                    created = 0
                data.append({"id": name, "object": "model",
                             "created": created, "owned_by": "local"})
        return {"object": "list", "data": data}

    @app.post("/v1/images/generations")
    async def openai_images_generations(request: Request) -> dict[str, Any]:
        data = await request.json()
        if not str(data.get("prompt") or "").strip():
            raise HTTPException(400, "a prompt is required")
        params = image_params_for_request(data)
        params.prompt = str(data["prompt"])
        params.ref_images = []
        return await render_images(params, image_count(data.get("n")),
                                   str(data.get("response_format") or "b64_json") == "url",
                                   request)

    @app.post("/v1/images/edits")
    async def openai_images_edits(request: Request) -> dict[str, Any]:
        """OpenAI sends this as multipart; JSON with a data URL is accepted too."""
        content_type = request.headers.get("content-type", "")
        refs: list[bytes] = []
        mask_blob: bytes | None = None

        def decoded(item: Any, what: str) -> bytes:
            encoded = str(item).split(",", 1)[-1]
            try:
                return base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError):
                raise HTTPException(400, f"{what} is not valid base64") from None

        if content_type.startswith("multipart/form-data"):
            form = parse_multipart(await request.body(), content_type)
            data = {k: v for k, v in form.items() if k != "_files"}
            for key, (_, blob) in form["_files"].items():
                if key.startswith("image"):
                    refs.append(blob)
                elif key in ("mask", "mask_image"):
                    mask_blob = blob
        else:
            data = await request.json()
            raw_images = data.get("image")
            for item in (raw_images if isinstance(raw_images, list) else [raw_images]):
                if not item:
                    continue
                refs.append(decoded(item, "image"))
            raw_mask = data.get("mask") or data.get("mask_image")
            if raw_mask:
                mask_blob = decoded(raw_mask, "mask")

        if not refs:
            raise HTTPException(400, "an image to edit is required")
        if not str(data.get("prompt") or "").strip():
            raise HTTPException(400, "a prompt is required")

        ref_dir = images.ref_dir()
        ref_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for index, blob in enumerate(refs):
            if len(blob) > 24 << 20:
                raise HTTPException(413, "an image is larger than 24 MB")
            dest = ref_dir / f"api-{int(time.time() * 1000)}-{index}.png"
            dest.write_bytes(blob)
            paths.append(str(dest))

        mask_path = ""
        if mask_blob is not None:
            if len(mask_blob) > 24 << 20:
                raise HTTPException(413, "the mask is larger than 24 MB")
            dest = ref_dir / f"api-{int(time.time() * 1000)}-mask.png"
            dest.write_bytes(mask_blob)
            mask_path = str(dest)

        params = image_params_for_request(data)
        params.prompt = str(data["prompt"])
        if params.checkpoint or mask_path:
            # Two cases land on img2img. SD 1.x/SDXL have no reference-image
            # input at all; and sd-cli's --mask only means anything beside -i,
            # so a masked edit is inpainting even for a model that could have
            # taken the picture as a reference instead.
            params.ref_images, params.init_image = [], paths[0]
            params.mask = mask_path
        else:
            params.ref_images = paths
        return await render_images(params, image_count(data.get("n")),
                                   str(data.get("response_format") or "b64_json") == "url",
                                   request)

    # ------------------------------------------------------------------- web

    if WEB_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        def asset_version(name: str) -> str:
            """A cache key that changes whenever the file does."""
            try:
                return str(int((WEB_DIR / name).stat().st_mtime))
            except OSError:
                return __version__

        @app.get("/")
        async def root() -> HTMLResponse:
            # The dashboard is served without a build step, so the browser is
            # free to keep yesterday's app.js after an upgrade — and it does.
            # Stamping the asset URLs with their mtime makes every deploy load
            # the code that was actually deployed.
            html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
            for name in ("app.js", "style.css"):
                html = html.replace(f"/static/{name}", f"/static/{name}?v={asset_version(name)}")
            return HTMLResponse(html)

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)

    return app
