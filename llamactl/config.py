"""Runtime configuration for the controller, persisted as JSON next to the app."""

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Panuwat Jungjitdamrong

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("LLAMACTL_CONFIG", APP_DIR / "config.json"))


@dataclass
class LaunchParams:
    """Flags handed to llama-server when a model is started."""

    # "single" runs one model; "router" lets llama-server host a directory of
    # models on one port and load them on demand
    mode: str = "single"
    # 0.0.0.0 so the model API is reachable from other machines, not just localhost
    host: str = "0.0.0.0"
    port: int = 8090
    # router-only
    models_dir: str = ""
    models_max: int = 2
    models_autoload: bool = True
    n_gpu_layers: int = 99
    ctx_size: int = 4096
    threads: int = 0  # 0 = let llama.cpp decide
    parallel: int = 1
    batch_size: int = 0  # 0 = llama.cpp default
    flash_attn: str = "auto"  # on | off | auto
    # "" leaves llama.cpp's own default (f16). Anything else is handed to
    # -ctk/-ctv, which is what makes a long context fit: the KV cache is the
    # part that grows with the context, and the weights are not.
    cache_type_k: str = ""
    cache_type_v: str = ""
    # Off, as llama.cpp has it. When the context fills this drops the oldest
    # tokens to make room: the conversation carries on and the beginning of it
    # is gone, with nothing said. Failing loudly is the better default.
    context_shift: bool = False
    # A Mixture-of-Experts model keeps its experts out of VRAM. With mmap on,
    # only the experts a token actually routes to are read, so a model far
    # larger than RAM still runs — at the speed of the disk it streams from.
    # n_cpu_moe does the same for the first N layers only; 0 means all of them
    # when cpu_moe is set, and none when it is not.
    cpu_moe: bool = False
    n_cpu_moe: int = 0
    # llama.cpp runs an empty pass at startup to fault the weights in. On a
    # model bigger than RAM that reads the whole file for nothing, so leave it
    # off there.
    warmup: bool = True
    mlock: bool = False
    no_mmap: bool = False
    jinja: bool = True
    extra_args: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "LaunchParams":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (data or {}).items() if k in known})


@dataclass
class Config:
    llama_server_bin: str = "~/llama.cpp/build/bin/llama-server"
    model_dirs: list[str] = field(
        default_factory=lambda: [
            "~/models",
            "~/llama.cpp/models",
            # downloads made by `llama-server -hf …` and by huggingface-cli
            "~/.cache/llama.cpp",
            "~/.cache/huggingface/hub",
            "~",
        ]
    )
    controller_host: str = "0.0.0.0"
    controller_port: int = 8080
    history_size: int = 300  # metric samples kept in memory (~5 min at 1 Hz)
    log_buffer_lines: int = 5000
    defaults: LaunchParams = field(default_factory=LaunchParams)
    # model path -> saved launch params
    presets: dict[str, dict] = field(default_factory=dict)
    # servers to bring up when the controller starts, in order:
    # [{"model_path": "...", "params": {...}}, …]
    autostart: list[dict] = field(default_factory=list)
    # model path -> {ran_at, ctx_size, results, best} from the tuner
    benchmarks: dict[str, dict] = field(default_factory=dict)
    # last model started, restored into the UI on reload
    last_model: str = ""
    # access control. The token is kept here in plain text on purpose: anyone who
    # can read this file can already start processes as this user, and it is the
    # way back in if the browser copy is lost.
    auth_enabled: bool = False
    auth_token: str = ""
    # requests from the machine itself skip the check — turn this off when the
    # controller sits behind a reverse proxy, where every request looks local
    auth_allow_localhost: bool = True
    # image generation through stable-diffusion.cpp. Empty means the Images tab
    # stays switched off, since the binary is a separate download from llama.cpp.
    sd_cli_bin: str = ""
    sd_model_dir: str = "~/sd-models"
    image_output_dir: str = "~/generated-images"
    # Unload the router's resident chat models before each image job. On a
    # shared-memory APU the BIOS carves a small fixed VRAM window out of system
    # RAM, and sd-cli's hot compute buffer — several hundred MB — drops to much
    # slower GTT the moment it does not fit. An idle chat model sitting in that
    # window until its timeout expires can cost an image more time than the
    # reload it causes. The router loads it again on the next request.
    sd_unload_llm: bool = True
    # diffusion model path -> saved ImageParams, so each model keeps its own
    # steps/size/sampler the way chat models keep their launch params
    image_presets: dict[str, dict] = field(default_factory=dict)
    # the components picked last, restored into the UI on reload
    image_last: dict = field(default_factory=dict)
    # name -> ImageParams fields, for API callers. A client that can only send a
    # prompt names one of these in `model` and gets that whole setup; anything
    # it does send still wins. Hand-written in config.json — the panel's own
    # presets are per model and are kept in image_presets above.
    api_presets: dict[str, dict] = field(default_factory=dict)
    # the api_presets entry used when a caller names nothing, or names something
    # that is not installed. Without it such a request falls back to whatever the
    # panel ran last, which an API caller can neither see nor rely on.
    api_default_preset: str = ""
    # a Hugging Face read token. Gated repos list their files to anyone but
    # refuse the download itself with a 401, so without one those models can be
    # browsed and not fetched.
    hf_token: str = ""

    def public_dict(self) -> dict:
        """Config as the dashboard may see it — never the token itself."""
        data = self.to_dict()
        data["auth_token"] = ""
        data["has_token"] = bool(self.auth_token)
        data["hf_token"] = ""
        data["has_hf_token"] = bool(self.hf_token)
        return data

    @property
    def server_bin(self) -> Path:
        return Path(self.llama_server_bin).expanduser()

    def resolved_model_dirs(self) -> list[Path]:
        seen: list[Path] = []
        for raw in self.model_dirs:
            p = Path(raw).expanduser()
            if p not in seen:
                seen.append(p)
        return seen

    def download_dir(self) -> Path:
        """Where Hub downloads land: the first configured directory, or ~/models."""
        for raw in self.model_dirs:
            path = Path(raw).expanduser()
            if path.name not in ("hub", "llama.cpp") and path != Path.home():
                return path
        return Path.home() / "models"

    def params_for(self, model_path: str) -> LaunchParams:
        saved = self.presets.get(model_path)
        return LaunchParams.from_dict(saved) if saved else LaunchParams(**asdict(self.defaults))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls) -> "Config":
        if not CONFIG_PATH.exists():
            cfg = cls()
            cfg.save()
            return cfg
        raw = json.loads(CONFIG_PATH.read_text())
        defaults = LaunchParams.from_dict(raw.pop("defaults", {}))
        known = {f for f in cls.__dataclass_fields__} - {"defaults"}
        cfg = cls(defaults=defaults, **{k: v for k, v in raw.items() if k in known})
        return cfg

    def save(self) -> None:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
