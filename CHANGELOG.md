# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Until 1.0.0 the API may change between minor versions; anything that would break
an existing `config.json` is called out under **Changed**.

## [Unreleased]

## [0.5.0] — 2026-12-21

### Added
- An **Images** tab that generates pictures with
  [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp). Pick a
  diffusion model, text encoder and VAE from what is installed, set the
  parameters, and watch the steps tick by with a running estimate. Each
  diffusion model remembers its own settings, the way chat models remember their
  launch flags. The tab stays hidden until Settings points at an `sd-cli`, since
  it is a separate binary from llama.cpp.
- Reference images: drop one or more in and the model edits the picture instead
  of starting from noise. Needs an edit-capable checkpoint — the FLUX.2 Klein
  ones are.
- OpenAI-compatible `POST /v1/images/generations` and `POST /v1/images/edits`,
  so anything that already talks to an image API can point at the panel instead.
  `/v1/images/edits` takes OpenAI's multipart form or JSON with a base64 image.
- Single-file SD 1.x/SDXL checkpoints from `checkpoints/` over the image API
  (`-m`), with img2img (`-i`/`--strength`) when an edit is sent to one, and
  LoRAs named by file name or stem, so a caller does not need the host's paths.
- A generation is refused with `507` when the weights would not fit in the RAM
  that is left, instead of taking the machine into swap. On a 13 GB box a 4B
  diffusion model and its text encoder do not share well with a loaded LLM.
- Click a picture to see it full size in a dialog — Escape, the close button or
  the backdrop dismisses it — and a delete button on each thumbnail, which asks
  first because the file does not come back.
- LoRAs: tick the adapters to apply and set each one's strength. They are
  appended to the prompt as `<lora:name:weight>` with `--lora-model-dir`
  pointing at `loras/`, which is how stable-diffusion.cpp takes them — there is
  no `--lora` flag. The directory is passed whenever it exists, so a prompt that
  spells the tag out by hand works too.

### Fixed
- The browser no longer serves yesterday's dashboard after an upgrade. The panel
  has no build step, so `app.js` and `style.css` are now stamped with their
  modification time when the page is served.
- The Images tab no longer flickers. A finished job asked for a job list, which
  re-rendered the finished job, which asked again — an endless loop that polled
  the API flat out and rebuilt the picture on every pass, with a fresh
  cache-busting URL each time so the browser re-fetched it. The preview is now
  redrawn only when the filename changes, and the gallery only when the list
  does.

## [0.4.2] — 2026-12-21

### Fixed
- Routers start again on llama.cpp b13368 (v1.2.0) and later. That build folded
  `--mmap`, `--no-mmap` and `--mlock` into a single `--load-mode MODE`, and a
  router rejects its whole preset over one key it does not know, so every router
  died at startup with `option 'mmap' not recognized in preset '*'` — no model
  loaded, and the panel only showed the instance in error.
- The memory flags are now chosen per binary rather than assumed: the controller
  reads `--help` once per llama-server path and writes `load-mode` or the older
  `mmap`/`mlock` pair to match. Pointing `llama_server_bin` back at an older
  build keeps working, which is the point — the panel is meant to drive whatever
  llama.cpp a machine happens to have.

## [0.4.1] — 2026-07-27

### Added
- Every running server can show the exact command line it was started with, and
  each model a router holds shows the argv the router itself reports it will use,
  alongside the preset section behind it. That is the only real answer to whether
  a per-model preset reached the model — the router is asked rather than trusted.
- Models in the Hugging Face cache get their own preset section too, keyed the
  way a router names them — `org/repo:QUANT` rather than a filename — so settings
  reach every model a router can see, not only the ones inside its directory.
  Where two files share one router name, the sections collapse to one and the
  file that was shadowed is written into the preset as a comment.
- Router mode says what the launch fields actually are now that presets are
  written per model: the `[*]` section, reaching only models that have none of
  their own, named and counted from the running router.

### Fixed
- Flags that belong to one model — `--embedding`, `--pooling`, `-m`, `--hf-repo`,
  `--alias` — are refused on a router, because llama.cpp hands a router's own
  flags to every model it spawns. A router started with `--embedding` in Extra
  args quietly put every chat model into embedding mode.
- Extra args no longer carry across when switching between One model and Router:
  they belong to the selected model, and a router is not one.

## [0.4.0] — 2026-07-27

### Added
- Sweeps no longer measure the same configuration several times over: offload
  values are clamped to the model's layer count first, so 25, 50, 75 and 99 all
  collapse to "all on GPU" for a 24-layer model — ten runs became four. The form
  shows the layer count, since the field takes a count and not a percentage.
- With more than one run per configuration, the first is measured and discarded.
  It pays for warm-up: an embedding call costs 266 ms cold and settles at about
  190 ms, and letting that into the median made rankings meaningless.
- A winner whose rivals fall inside its own run-to-run range is reported as tied
  rather than crowned.
- The tuning sweep is now yours to define: comma-separated values for GPU layers,
  threads, context, batch and flash attention, expanded into every combination,
  with a preview of how many runs that is and roughly how long. GPU layers is a
  count rather than a switch, so partial offload is offered too — the suggested
  values come from the model's own layer count. Each configuration can be run
  several times, reported as a median with the spread.
- **Tune** in the Manage tab: each candidate configuration is started for real,
  asked the same question, and timed, with prompt processing and generation
  reported separately. Any row can be saved as that model's settings, which then
  apply when it is started on its own and when a router loads it. Sweeps GPU
  offload and thread count by default, because those are the two that moved the
  numbers on modest hardware.
- Each model's saved settings are shown in the Manage tab, marked when they are
  the model's own rather than the controller's defaults. Until now the only way
  to see them was to select the model and read the Launch panel.
- Optional access control: a token checked on the API, the websocket and the
  proxy routes, usable as `Authorization: Bearer …` by any OpenAI-compatible
  client. Requests from the machine itself are exempt unless you say otherwise,
  the token is readable in `config.json`, and `--no-auth` starts without it —
  three ways back in if a token is lost.
- A Settings tab for the binary path, model directories, defaults for new models
  and retention, with the paths validated before they are saved.
- Router presets now carry a section per model, built from the settings each
  model was last started with, so a model tuned in "One model" mode keeps that
  tuning when a router loads it. Only the values that differ from the shared
  `[*]` section are written.

### Fixed
- Tuning an embedding model raised `NameError` after a variable was renamed in
  one place and not the other. `scripts/check-names.py` now walks the AST of
  every module and reports names that are used but never defined — the same
  fault class as the helper lost with the agent removal, and one that neither
  compiling nor the route smoke test can see.
- Benchmarking an embedding model failed on every configuration: those servers
  have no chat endpoint. They are now detected from the GGUF architecture or the
  `--embedding` flag and probed with `/v1/embeddings`, ranked by latency instead
  of tokens per second. On this hardware the GPU turns out to be twelve times
  faster at it than the CPU.
- Benchmarking a model that was already serving failed once per configuration
  with "already running". The clash is now reported once, before the sweep, with
  the option to stop the running copy and start it again afterwards.

## [0.3.0] — 2026-07-27

### Added
- Plain-language help under every launch flag, with a `?` toggle in the Launch
  panel that remembers your choice. Written around what surprises people: that
  `-np` divides the context rather than multiplying it, and that GPU offload is
  not automatically faster on an integrated GPU.
- `scripts/smoke-test.py`, which walks the app's own route table and calls every
  endpoint with a harmless body, so a helper deleted by a careless edit cannot
  hide behind Python's late name binding.
- Screenshots in the README, and an architecture diagram.

### Fixed
- Every endpoint that resolves a server by id — stop, restart, remove, chat,
  the router controls — raised `NameError` after a helper was removed with the
  agent code.
- The test chat looked frozen with a reasoning model: it streams thinking in
  `reasoning_content` and leaves `content` empty until it is done. Thinking now
  streams into a collapsible block that folds away when the answer starts.
- Metric cards stayed empty for a second after every page load, ignoring the
  five minutes of history the websocket handshake already carries.

### Changed
- Licence is now Apache-2.0 rather than MIT, for the explicit patent grant.
  Source files carry an SPDX identifier; `NOTICE` records that llama.cpp remains
  MIT and is never redistributed here.
- The agent prototype was removed; it lives on the `agent-phase1` branch and
  belongs in a project of its own.

## [0.2.0] — 2026-07-26

### Added
- **Several models at once.** One `llama-server` process per model, ports
  allocated automatically, each with its own state, endpoint, logs and controls.
- **Router mode** driving llama.cpp's own `--models-dir` server, including the
  model list, resident state and explicit load/unload.
- **Per-model GPU usage** from DRM fdinfo (AMD/Intel) or `nvidia-smi`: VRAM, GTT
  and the share of the GPU each model is using, not just the card total.
- **Hugging Face downloads** — search, browse quantisations by size, resumable
  transfers with live progress.
- **Manage tab** listing every discovered GGUF with quantisation, architecture,
  size, context, running state and disk headroom, plus delete.
- **Startup set** — save what is running and have it come back on boot, with a
  systemd unit installed by `scripts/install-service.sh`.
- **Memory guard** measuring weights plus KV cache against what is already
  promised to running instances, with `MemoryMax` in the unit as a backstop.
- `scripts/bench-models.py`, which ranks models by what an agent loop depends on:
  tool-call support, correctness, speed and prompt-cache reuse.

### Fixed
- Router children ran on the CPU. llama.cpp spawns a child per loaded model and,
  without a preset, starts it with plain defaults and no `-ngl`. The launch flags
  are now written to an INI preset passed with `--models-preset`.
- A llama-server orphaned by a crashed controller kept its port; the next start
  now clears it, matched strictly on binary and port.
- `pkill -f` over SSH matched the remote shell's own command line and killed the
  session; `scripts/ctl.sh` uses a pid file.

## [0.1.0] — 2026-07-25

### Added
- First working panel: start and stop one `llama-server`, live CPU, memory
  and GPU metrics from `/proc` and `/sys`, streamed logs, GGUF discovery with
  header parsing, and a streaming test chat.

[Unreleased]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/p-jungjitdamrong/llama.cpp-controller/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/p-jungjitdamrong/llama.cpp-controller/releases/tag/v0.1.0
