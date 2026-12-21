"""Image generation through stable-diffusion.cpp's `sd-cli`.

The controller drives `sd-cli` the same way it drives `llama-server`: one child
process, its output parsed as it runs, its progress pushed to the panel. Only
one job runs at a time on purpose — a diffusion step already saturates the GPU,
and two at once on a shared-memory iGPU is slower than either alone.

Components live in the layout stable-diffusion.cpp's own docs use, so a
directory prepared by following them is picked up without configuration:

    sd-models/
      diffusion_models/  the transformer      (--diffusion-model)
      text_encoders/     the prompt encoder   (--llm)
      vae/               the decoder          (--vae)
      loras/             optional adapters    (<lora:name:weight>)
      checkpoints/       a whole SD 1.x/SDXL model in one file (-m), instead of the three above
"""

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Panuwat Jungjitdamrong

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# what each component directory is called, and how sd-cli is told about it
COMPONENTS = {
    "diffusion_models": "--diffusion-model",
    "text_encoders": "--llm",
    "vae": "--vae",
    "loras": "<lora:name:weight> in the prompt",  # not a flag — see build_argv
    "checkpoints": "-m",
}
WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".ckpt", ".pt", ".sft")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# "  |=====>        | 1/4 -  13.84s/it - ETA 00:41"
_PROGRESS = re.compile(r"\|\s*(\d+)\s*/\s*(\d+)\s*-\s*([0-9.]+)(s/it|it/s)")
_STAGE = re.compile(r"(encode_prompt|sample|vae_decode|DGL execution) completed in ([0-9.]+) s")
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")

_next_id = 0


def _new_id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


def available_mb() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 1 << 30  # unknown: do not block the user on a number we cannot read


# How a LoRA's tensors are named, in both the conventions in the wild: PEFT's
# lora_A/lora_B and kohya's lora_down/lora_up. A base model or a text encoder
# has none of these, which is what tells the two apart — the file extension
# does not, and neither does anything else visible in a listing.
_LORA_TENSOR = re.compile(rb"lora_(?:a|b|down|up)\b|\.lora[._]", re.I)


def looks_like_lora(path: Path) -> bool:
    """Whether a weight file is an adapter rather than a model.

    Dropping a text encoder into `loras/` and applying it does not fail at
    install time — it fails much later, when sd-cli says the LoRA has no
    targets. Reading the tensor names moves that answer to where it is useful.
    Only the head of the file is read: both formats put their names there.
    """
    try:
        with path.open("rb") as handle:
            head = handle.read(4 << 20)
    except OSError:
        return True            # unreadable is not the same as wrong: don't accuse
    if path.suffix.lower() == ".safetensors":
        try:
            length = int.from_bytes(head[:8], "little")
            names = json.loads(head[8:8 + length]).keys()
        except (ValueError, UnicodeDecodeError):
            return True        # not ours to judge if the header will not parse
        return any(_LORA_TENSOR.search(name.encode()) for name in names)
    return bool(_LORA_TENSOR.search(head))


def discover(model_dir: str) -> dict[str, list[dict[str, Any]]]:
    """The component files found under `model_dir`, grouped by their directory."""
    root = Path(model_dir).expanduser()
    found: dict[str, list[dict[str, Any]]] = {name: [] for name in COMPONENTS}
    if not root.is_dir():
        return found
    for name in COMPONENTS:
        directory = root / name
        if not directory.is_dir():
            continue
        entries = []
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in WEIGHT_SUFFIXES:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            entry = {"name": path.name, "path": str(path), "size": size}
            if name == "loras":
                entry["is_lora"] = looks_like_lora(path)
            entries.append(entry)
        found[name] = entries
    return found


# what a caller may ask for -> the suffix sd-cli recognises for that encoder
OUTPUT_FORMATS = {"png": "png", "jpg": "jpg", "jpeg": "jpg", "webp": "webp"}


def output_suffix(fmt: str) -> str:
    """The file suffix for an output format, which is how sd-cli is told to encode.

    Rejects anything else rather than quietly writing a PNG: a caller that asked
    for WebP and silently got PNG would only find out downstream.
    """
    key = str(fmt or "png").strip().lower().lstrip(".")
    if key not in OUTPUT_FORMATS:
        raise ValueError(f"output_format should be png, jpg or webp, not {fmt!r}")
    return OUTPUT_FORMATS[key]


def normalise_lora(entry: Any) -> dict[str, Any]:
    """One LoRA as {path, weight}, from either that shape or a bare path."""
    if isinstance(entry, dict):
        path, weight = str(entry.get("path", "")), entry.get("weight", 1.0)
    else:
        path, weight = str(entry), 1.0
    try:
        weight = float(weight)
    except (TypeError, ValueError):
        weight = 1.0
    return {"path": path, "weight": round(max(-4.0, min(4.0, weight)), 3)}


# sd-cli's own prompt syntax, as its parser reads it: the name is taken
# relative to --lora-model-dir unless it is absolute, a missing extension is
# filled in from this list, and `|high_noise|` selects a separate set.
_PROMPT_LORA = re.compile(r"<lora:([^:>]+):([^>]+)>")
_LORA_EXTS = (".gguf", ".safetensors", ".pt", ".ckpt")
_HIGH_NOISE = "|high_noise|"


def lora_key(name: str, lora_dir: Path | None = None) -> str:
    """What sd-cli will key this adapter by, so two spellings of it compare equal.

    Its parser resolves the name to a path and uses that as the map key, so
    `face`, `face.safetensors` and the absolute path are all one adapter — and
    it is worth knowing which, because repeats do not overwrite: the parser
    does `lora_map[key] += weight` and applies the sum.
    """
    raw = str(name).strip()
    high = raw.startswith(_HIGH_NOISE)
    if high:
        raw = raw[len(_HIGH_NOISE):]
    resolved = Path(raw).expanduser()
    if not resolved.is_absolute() and lora_dir is not None:
        resolved = Path(lora_dir).expanduser() / resolved
    if not resolved.exists():
        for ext in _LORA_EXTS:
            # appended, not substituted, the way sd-cli does it: a file called
            # `style.v2` becomes `style.v2.safetensors`, not `style.safetensors`
            candidate = Path(str(resolved) + ext)
            if candidate.exists():
                resolved = candidate
                break
    # the two sets are kept apart by the parser, so the same file in both is
    # genuinely two adapters rather than a repeat
    return ("|high_noise|" if high else "") + os.path.normpath(str(resolved))


def lora_tag_name(path: str, lora_dir: Path | None = None) -> str:
    """How to spell an adapter inside the prompt so sd-cli finds that same file.

    A file sitting directly in the LoRA directory is named by its stem, which is
    what the syntax is for and what the panel has always written — keeping that
    form means the prompt recorded in a PNG's metadata does not change shape for
    anyone. Anything else — a subdirectory, or an absolute path somewhere else
    entirely — is named in full, extension included, because a bare stem would
    send sd-cli looking in the wrong place and a LoRA it cannot find is a
    warning in its log rather than a failed run. The extension is kept in that
    case rather than trimmed to match the flat one: sd-cli tries the exact path
    before it guesses, so the longer spelling is the one that cannot miss.
    """
    resolved = Path(path).expanduser()
    if lora_dir is not None:
        root = Path(lora_dir).expanduser()
        if resolved.parent == root:
            return resolved.stem
        with contextlib.suppress(ValueError):
            return resolved.relative_to(root).as_posix()
    return resolved.as_posix()


def lora_suffix(loras: list[dict[str, Any]], prompt: str = "",
                lora_dir: Path | None = None) -> str:
    """The `<lora:name:weight>` tags that go on the end of the prompt.

    An adapter the prompt already names by hand is left out, and so is a repeat
    within the list itself. Both matter because sd-cli adds the weights of
    repeats together: a preset carrying a LoRA at 1.0, with a caller that wrote
    `<lora:same:0.8>` into the prompt, would otherwise be applied at 1.8 — an
    over-cooked picture with nothing in the log to explain it.

    The prompt's own tag wins, which is the same rule the rest of the request
    follows: what the caller spelled out beats what a preset supplied.
    """
    seen = {lora_key(match.group(1), lora_dir)
            for match in _PROMPT_LORA.finditer(prompt or "")}
    tags = []
    for entry in loras:
        name = lora_tag_name(entry["path"], lora_dir)
        if not name:
            continue
        if any(ch in name for ch in "<>:"):
            # the tag has no escape for these, so a file named with one would
            # be silently mis-parsed into a different LoRA or none at all
            raise ValueError(f"rename {name!r}: a LoRA filename cannot contain < > or :")
        key = lora_key(entry["path"], lora_dir)
        if key in seen:
            continue
        seen.add(key)
        tags.append(f"<lora:{name}:{entry['weight']:g}>")
    return "".join(tags)


# What a saved per-model default is allowed to cover. Everything else in
# ImageParams describes one picture rather than a setup — the prompt, a
# reference image, a seed, an init image and its strength — and inheriting any
# of it is how the panel's last experiment ends up in the next caller's
# request. LoRAs and the negative prompt sit on the picture side of that line
# for the same reason: they change what is in the frame, not how the model is
# run. An API preset can still name them outright.
PRESET_FIELDS = frozenset({
    "diffusion_model", "checkpoint", "llm", "vae",
    "width", "height", "steps", "cfg_scale",
    "sampling_method", "scheduler",
    "offload_to_cpu", "flash_attn", "vae_tiling", "threads",
    "extra_args", "output_format",
})


def preset_only(data: dict[str, Any] | None) -> dict[str, Any]:
    """The setup half of a saved form, with the parts describing one picture dropped."""
    return {k: v for k, v in (data or {}).items() if k in PRESET_FIELDS}


@dataclass
class ImageParams:
    """Everything the panel can set for one generation."""

    diffusion_model: str = ""
    # a single-file SD 1.x/SDXL checkpoint (-m); used instead of diffusion_model + llm + vae.
    # Not called `model`: the OpenAI API already uses that key for a name, not a path.
    checkpoint: str = ""
    llm: str = ""
    vae: str = ""
    # [{"path": ..., "weight": 1.0}] — a LoRA is useless without its strength
    loras: list[dict[str, Any]] = field(default_factory=list)
    prompt: str = "a lovely cat"
    negative_prompt: str = ""
    # reference images for an edit — FLUX.2 Klein takes one or more with -r
    ref_images: list[str] = field(default_factory=list)
    # img2img: start from this picture instead of noise (-i), keeping 1 - strength of it
    init_image: str = ""
    # inpainting mask (--mask): the white area is the part that gets redrawn
    mask: str = ""
    strength: float = 0.75
    width: int = 512
    height: int = 512
    steps: int = 3
    cfg_scale: float = 1.0
    seed: int = 42
    sampling_method: str = "euler"
    scheduler: str = "flux2"
    offload_to_cpu: bool = True
    flash_attn: str = "auto"  # auto | flash | off
    vae_tiling: bool = False
    threads: int = 0
    extra_args: str = ""
    # sd-cli picks its encoder from the output file's suffix, so the format is
    # carried here and applied when the output path is named
    output_format: str = "png"

    @classmethod
    def from_dict(cls, data: dict) -> "ImageParams":
        known = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in (data or {}).items() if k in known}
        for key in ("loras", "ref_images"):
            if key in clean and not isinstance(clean[key], list):
                clean[key] = [clean[key]] if clean[key] else []
        clean["loras"] = [normalise_lora(entry) for entry in clean.get("loras", [])]
        return cls(**clean)


class ImageJob:
    """One `sd-cli` run."""

    def __init__(self, params: ImageParams, output: Path) -> None:
        self.id = _new_id()
        self.params = params
        self.output = output
        self.status = "queued"  # queued | running | done | error | cancelled
        self.error = ""
        self.step = 0
        self.total_steps = max(1, params.steps)
        self.secs_per_step = 0.0
        self.stages: dict[str, float] = {}
        self.argv: list[str] = []
        self.started = time.time()
        self.finished: float | None = None
        self.log: list[str] = []
        self.proc: asyncio.subprocess.Process | None = None
        self.task: asyncio.Task | None = None

    @property
    def eta(self) -> float:
        """Seconds of sampling still to go, 0 once the steps are done."""
        remaining = self.total_steps - self.step
        return max(0.0, remaining * self.secs_per_step)

    def public(self) -> dict[str, Any]:
        percent = round(100 * self.step / self.total_steps, 1) if self.total_steps else 0.0
        elapsed = (self.finished or time.time()) - self.started
        return {
            "id": self.id,
            "status": self.status,
            "error": self.error,
            "step": self.step,
            "total_steps": self.total_steps,
            "percent": percent,
            "secs_per_step": round(self.secs_per_step, 2),
            "eta": round(self.eta),
            "elapsed": round(elapsed, 1),
            "stages": {k: round(v, 2) for k, v in self.stages.items()},
            "output": self.output.name if self.status == "done" else "",
            "prompt": self.params.prompt,
            "size": f"{self.params.width}x{self.params.height}",
            "steps": self.params.steps,
            "seed": self.params.seed,
            "refs": len(self.params.ref_images),
            "command": " ".join(shlex.quote(a) for a in self.argv),
            "log": self.log[-40:],
        }


class ImageGenerator:
    """Runs one `sd-cli` job at a time and keeps the recent ones for the panel."""

    def __init__(self, cfg: Any, on_event: Callable[[dict], None] | None = None,
                 free_gpu: Callable[[], Any] | None = None) -> None:
        self.cfg = cfg
        self.jobs: dict[int, ImageJob] = {}
        self.on_event = on_event
        # awaited just before sd-cli is spawned, to get resident chat models out
        # of the way. Injected rather than reached for: this module knows about
        # sd-cli and nothing about llama-server, and keeping it that way means an
        # image job can be run in a test without a server pool behind it.
        self.free_gpu = free_gpu
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------- inspection

    def binary(self) -> Path:
        return Path(self.cfg.sd_cli_bin).expanduser()

    def ready(self) -> tuple[bool, str]:
        binary = self.binary()
        if not self.cfg.sd_cli_bin.strip():
            return False, "no sd-cli configured — set it in Settings"
        if not binary.is_file():
            return False, f"no sd-cli at {binary}"
        if not os.access(binary, os.X_OK):
            return False, f"{binary} is not executable"
        return True, ""

    def output_dir(self) -> Path:
        return Path(self.cfg.image_output_dir).expanduser()

    def ref_dir(self) -> Path:
        return self.output_dir() / "refs"

    def gallery(self, limit: int = 60) -> list[dict[str, Any]]:
        directory = self.output_dir()
        if not directory.is_dir():
            return []
        images = []
        for path in directory.iterdir():
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                stat = path.stat()
            except OSError:
                continue
            images.append({"name": path.name, "size": stat.st_size, "mtime": stat.st_mtime})
        images.sort(key=lambda i: -i["mtime"])
        return images[:limit]

    def resolve_output(self, name: str) -> Path:
        """A gallery file by name, refusing anything that escapes the directory."""
        directory = self.output_dir().resolve()
        candidate = (directory / name).resolve()
        if candidate.parent != directory or not candidate.is_file():
            raise FileNotFoundError(name)
        return candidate

    def public(self) -> list[dict[str, Any]]:
        return [job.public() for job in sorted(self.jobs.values(), key=lambda j: -j.id)][:10]

    def current(self) -> ImageJob | None:
        for job in sorted(self.jobs.values(), key=lambda j: -j.id):
            if job.status in ("queued", "running"):
                return job
        return None

    # ---------------------------------------------------------------- running

    def build_argv(self, params: ImageParams) -> list[str]:
        argv = [str(self.binary())]
        if params.checkpoint:
            argv += ["-m", params.checkpoint]
        if params.diffusion_model:
            argv += ["--diffusion-model", params.diffusion_model]
        if params.llm:
            argv += ["--llm", params.llm]
        if params.vae:
            argv += ["--vae", params.vae]
        for ref in params.ref_images:
            argv += ["-r", ref]
        if params.init_image:
            argv += ["-i", params.init_image,
                     "--strength", str(max(0.0, min(1.0, float(params.strength))))]
        if params.mask:
            argv += ["--mask", params.mask]
        # stable-diffusion.cpp has no --lora flag: a LoRA is named inside the
        # prompt as <lora:name:weight>, where the name is a path under this
        # directory (its extension optional) or an absolute one.
        lora_dir = Path(self.cfg.sd_model_dir).expanduser() / "loras"
        if lora_dir.is_dir():
            # passed whenever the directory exists, so a prompt that spells the
            # syntax out by hand works too — the API has nowhere else to put it
            argv += ["--lora-model-dir", str(lora_dir)]
        argv += [
            # the prompt goes in too: a tag already written there names an
            # adapter this must not append a second time
            "-p", params.prompt + lora_suffix(params.loras, params.prompt, lora_dir),
            "-W", str(params.width),
            "-H", str(params.height),
            "--steps", str(params.steps),
            "--cfg-scale", str(params.cfg_scale),
            "-s", str(params.seed),
            "--sampling-method", params.sampling_method,
        ]
        if params.negative_prompt.strip():
            argv += ["-n", params.negative_prompt]
        if params.scheduler:
            argv += ["--scheduler", params.scheduler]
        if params.offload_to_cpu:
            argv.append("--offload-to-cpu")
        if params.vae_tiling:
            argv.append("--vae-tiling")
        if params.flash_attn and params.flash_attn != "auto":
            argv += ["--attn-type", "flash" if params.flash_attn == "on" else "off"]
        if params.threads:
            argv += ["-t", str(params.threads)]
        if params.extra_args.strip():
            argv += shlex.split(params.extra_args)
        return argv

    async def start(self, params: ImageParams, queue: bool = False) -> ImageJob:
        """Begin a generation. With `queue`, wait for the one in flight instead
        of refusing — the panel wants the refusal, an API caller wants the turn.
        """
        ok, why = self.ready()
        if not ok:
            raise RuntimeError(why)
        if not params.diffusion_model and not params.checkpoint and not params.extra_args:
            raise ValueError("a diffusion model or checkpoint is required")
        if not queue and self.current() is not None:
            raise RuntimeError("a generation is already running")

        lora_paths = [entry["path"] for entry in params.loras]
        for path in [params.checkpoint, params.diffusion_model, params.llm, params.vae,
                     *lora_paths, *params.ref_images, params.init_image, params.mask]:
            if path and not Path(path).expanduser().is_file():
                raise FileNotFoundError(path)

        # sd-cli answers this with "LoRA has no diffusion or text-encoder
        # targets", which is accurate and tells nobody what to do about it.
        # Saying it here also saves loading the base model first to find out.
        for path in lora_paths:
            if not looks_like_lora(Path(path).expanduser()):
                raise ValueError(
                    f"{Path(path).name} is a model or text encoder, not a LoRA — "
                    f"it has no adapter weights in it. Move it out of loras/ into "
                    f"the component directory it belongs to.")

        # Weights are read into RAM before they reach the GPU, so a run started
        # with little left will take the machine down rather than fail politely.
        # merging a LoRA stages a second copy of the weights it touches, so the
        # adapters are counted in as well rather than treated as free
        needed = sum(Path(p).expanduser().stat().st_size for p in
                     (params.checkpoint, params.diffusion_model, params.llm, params.vae, *lora_paths)
                     if p) // (1 << 20)
        if available_mb() < needed + 1024:
            raise MemoryError(
                f"needs about {needed + 1024} MB with headroom, "
                f"{available_mb()} MB available — stop a model first")

        directory = self.output_dir()
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        output = directory / f"img-{stamp}-{params.seed}.{output_suffix(params.output_format)}"

        job = ImageJob(params, output)
        self.jobs[job.id] = job
        job.task = asyncio.create_task(self._run(job))
        return job

    async def run_to_completion(self, params: ImageParams) -> ImageJob:
        """Start a job and wait for it — what a plain HTTP caller expects."""
        job = await self.start(params, queue=True)
        if job.task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await job.task
        return job

    def cancel(self, job_id: int) -> bool:
        job = self.jobs.get(job_id)
        if job is None or job.status not in ("queued", "running"):
            return False
        if job.proc is not None and job.proc.returncode is None:
            job.proc.terminate()
        elif job.task is not None:
            job.task.cancel()
        return True

    def _emit(self, job: ImageJob) -> None:
        if self.on_event is not None:
            self.on_event(job.public())

    async def _run(self, job: ImageJob) -> None:
        async with self._lock:
            if self.free_gpu is not None and getattr(self.cfg, "sd_unload_llm", False):
                # inside the lock and before argv, so it happens once per job and
                # cannot overlap the next one. A failure here is not the job's
                # fault: the picture is still worth making on a crowded GPU.
                try:
                    freed = await self.free_gpu()
                except Exception as exc:  # noqa: BLE001 - never fail a job over this
                    job.log.append(f"[controller] could not free the GPU first: "
                                   f"{type(exc).__name__}: {exc}")
                else:
                    if freed:
                        job.log.append(f"[controller] unloaded first: {', '.join(freed)}")
            argv = self.build_argv(job.params) + ["-o", str(job.output), "-v"]
            job.argv = argv
            job.status = "running"
            job.started = time.time()
            self._emit(job)
            try:
                job.proc = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    cwd=str(self.binary().parent),
                )
                await self._consume(job)
                code = await job.proc.wait()
                if job.status == "cancelled":
                    pass
                elif code != 0:
                    job.status = "error"
                    job.error = self._last_error(job) or f"sd-cli exited with code {code}"
                elif not job.output.is_file():
                    job.status = "error"
                    job.error = "sd-cli finished but wrote no image"
                else:
                    job.status = "done"
            except asyncio.CancelledError:
                job.status = "cancelled"
                raise
            except (OSError, ValueError) as exc:
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.finished = time.time()
                self._emit(job)

    @staticmethod
    def _last_error(job: ImageJob) -> str:
        for line in reversed(job.log):
            if "[E]" in line or "error" in line.lower():
                return line.strip()[:400]
        return ""

    async def _consume(self, job: ImageJob) -> None:
        """Read sd-cli's output, which uses \\r to redraw the progress bar."""
        assert job.proc is not None and job.proc.stdout is not None
        buffer = ""
        last_step_at = time.time()
        while True:
            chunk = await job.proc.stdout.read(4096)
            if not chunk:
                break
            buffer += chunk.decode("utf-8", "replace")
            parts = re.split(r"[\r\n]", buffer)
            buffer = parts.pop()
            for line in parts:
                line = line.rstrip()
                if not line:
                    continue
                self._absorb(job, line, last_step_at)
                if _PROGRESS.search(line):
                    last_step_at = time.time()
        if buffer.strip():
            self._absorb(job, buffer.strip(), last_step_at)

    def _absorb(self, job: ImageJob, line: str, last_step_at: float) -> None:
        progress = _PROGRESS.search(line)
        if progress:
            job.step = int(progress.group(1))
            job.total_steps = max(job.step, int(progress.group(2)))
            value = float(progress.group(3))
            job.secs_per_step = value if progress.group(4) == "s/it" else (1 / value if value else 0)
            self._emit(job)
            return

        stage = _STAGE.search(line)
        if stage:
            job.stages[stage.group(1)] = float(stage.group(2))
            self._emit(job)

        # the verbose log is long; keep what a person would want to read
        if any(tag in line for tag in ("[E]", "[W]", "[I]")):
            job.log.append(line[:300])
            if len(job.log) > 400:
                del job.log[:200]
