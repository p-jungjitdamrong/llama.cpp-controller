# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Until 1.0.0 the API may change between minor versions; anything that would break
an existing `config.json` is called out under **Changed**.

## [Unreleased]

### Added
- **One page for model files.** Downloading and managing them was spread over
  two tabs and the Images form: text models were listed under Manage and
  fetched under Download, while diffusion models, encoders, VAEs and LoRAs
  could only be installed from inside the picture form, which is where you go
  to make a picture, not to curate a library. Models now holds both, behind a
  segmented control, and the image side lists every component folder with its
  files, their sizes and a delete. The Images form keeps what belongs to one
  picture: which components to use, and which LoRAs to apply at what weight.
- **`--context-shift`**, off as llama.cpp has it. On, a full context no longer
  stops the request: the oldest tokens are dropped to make room. This is not a
  summary — the beginning of the conversation is gone and nothing says so,
  which is why it is a switch rather than the default.
- **KV cache quantisation** (`-ctk` / `-ctv`, as *KV cache K* and *KV cache V*
  in the launch form, and carried into the router preset). This is the lever
  that makes a long context fit: the weights are a fixed cost, the KV cache is
  the part that grows with the context, and on a 14 GB box it is what runs out
  first. A 9B at 65,536 tokens needs 8.0 GB of f16 cache on top of 6.0 GB of
  weights and the controller refuses to start it; at `q8_0` the same context
  costs 4.2 GB and it starts and serves. Measured on a Vega 10 at depth 8,192,
  `q8_0` for both costs about 5% of throughput (289.98 → 274.67 pp, 21.64 →
  20.49 tg) and `q4_0` about 8% at generation. Quantising V wants flash
  attention on rather than auto.
- The memory estimate behind that refusal now knows the cache type, and sizes K
  and V separately, so the two can differ. A quantised cache stores a block of
  32 values plus its scale, so the cost per element is the block size over 32,
  not a round fraction — `q8_0` is 34/32 bytes, not 1.
- **Free the GPU before each image** (`sd_unload_llm`, on by default, with a
  switch in Settings). Resident chat models are unloaded before `sd-cli` starts
  and the router loads them again on the next request. On a shared-memory APU
  the BIOS carves a small fixed VRAM window out of system RAM, and an idle 2B
  model was holding 1,333 MiB of 2,048 MiB, which pushed the diffusion compute
  buffer into much slower GTT: measured on a Vega 10 at 512×768 in 4 steps,
  81/83/85 s with the model resident against 68/71/73 s without it. The wait is
  part of those numbers — the router's unload answers HTTP 200 before the child
  process has exited, so the controller polls until the memory is actually back.
- `GET /v1/models`, listing the names `model` accepts on the image endpoints.
  `sd-server` answered this with a single fixed entry because it holds one model
  at a time; the panel chooses per request, so it lists what is installed.
- `mask` on `POST /v1/images/edits`, OpenAI's inpainting input, as a multipart
  file or base64. A masked edit runs as img2img from the first picture, because
  `sd-cli`'s `--mask` only has meaning beside `-i`.
- Searching Hugging Face by name from the Images tab, so a link is no longer
  the only way in: a word with no slash in it is treated as a search, anything
  with one as a repo or a link. A search for a LoRA looks only at repos tagged
  as adapters, which is why "flux klein" finds adapters when the destination is
  `loras/` and the model itself when it is `diffusion_models/`.
- Installing any component from the Images tab, not only LoRAs: a folder
  picker beside the link box sends the file to `text_encoders/`, `vae/`,
  `diffusion_models/`, `checkpoints/` or `loras/`, and the dropdowns pick it
  up without a reload, keeping whatever is selected. Paste a Hugging Face link — the page,
  `blob` or `resolve` form, or a bare `owner/name` — and the controller fetches
  the adapter itself, resumable and with progress, straight into `loras/`. A
  repo holding several weight files offers them with their sizes, which is also
  what keeps a multi-gigabyte base model from being installed as an adapter.
- A Hugging Face token in Settings, for gated repos. These list their files to
  anyone and refuse the download itself with a 401, so the panel now says a repo
  is gated before the download rather than after it fails, and a refusal reads
  as a sentence instead of an HTTP error. The token also reaches the model
  downloads in the Download tab, which hit the same wall.
- A delete button on each adapter in the Images tab, which also drops the file
  from any preset still naming it — a stale path would otherwise stop the next
  generation with a missing-file error pointing at something no longer listed.
- An upload button beside it, for a file already on disk. It is streamed as raw
  bytes rather than a data URL: base64 would hold a 370 MB adapter, a third
  larger again, in the browser before any of it left.
- `api_presets` and `api_default_preset` in `config.json`: named setups an API
  caller selects through `model`, and the one used when it names nothing
  installed. The caller's own fields still win.
- `output_format` on both image endpoints: `png` (the default), `jpg` or `webp`.
  An unknown format is refused rather than quietly written as a PNG, and the
  chosen format is echoed in the response.

- API presets are managed from Settings now, and saved from the Images tab with
  **Save as API preset** — the form is where a setup is actually tuned, so
  retyping twenty fields into Settings would have been the real work. Editing
  `config.json` by hand meant stopping the controller first, because it holds
  the config in memory and writes the whole file back on the next save.
- A delete button beside each component dropdown, not only in the LoRA list,
  and a **Stop download** button for a fetch that is already running.
- [docs/tuning-vega-apu.md](docs/tuning-vega-apu.md) — what it took to get a
  15W Vega 10 APU running local models near its memory-bandwidth limit: a fixed
  BIOS frame buffer that made every larger model thrash, an IOMMU mode that cost
  half the generation speed, a `ggml-vulkan` tile heuristic that excluded the
  hardware, and how 12 of the machine's 13.5 GB were put within the GPU's reach
  without leaving the OS too little to survive on. Each change is listed with
  how to undo it. A second round, added after Secure Boot was turned off,
  covers raising the APU power limit against an embedded controller that
  rewrites it, and finding that `stable-diffusion.cpp` links its own `ggml`
  and had never received the tile patch — one call accounted for 86.9% of
  image generation, and fixing it was worth 1.77× at equal power, bit-exact.
  A third round takes it to 2.38× by reserving the compute buffer's space in
  the VRAM window before the weights are staged, rather than letting them fill
  it first. It also records what the measurement cost: polling the power
  registers every two seconds made the workload 30% slower than leaving it
  alone, and lists the ideas that were tried and dropped.

### Changed

- The interface follows Apple's Human Interface Guidelines, in two layouts
  chosen by viewport width rather than by device: macOS-like above 900px,
  iOS-like below it, where the tab strip becomes a bottom tab bar and hit
  targets grow from 28 to 44px (`accessibility.md › Mobility`).
- Light and dark both follow the system setting. There is deliberately no
  in-app theme switch (`dark-mode.md › Best practices`), so the dashboard
  matches whatever the machine is already set to. Every text pair was computed
  against the surface it actually sits on and clears 4.5:1 in both schemes —
  28 pairs, including the chart colours, which now come from the stylesheet
  instead of being hard-coded for a dark background.
- Translucency is confined to the navigation layer, the toolbar and the tab
  bar, and never sits behind body text (`materials.md › Liquid Glass`). It
  falls back to an opaque surface where the blur is unavailable or where the
  reader asked for reduced transparency.
- Reduced motion, reduced transparency and increased contrast are all honoured,
  keyboard focus is visible everywhere, and every icon-only control carries an
  accessible name.

### Fixed

- Generating no longer rewrites a model's saved settings. Every **Generate**
  used to store the whole form under that model, prompt and reference images
  and seed included, so trying something was indistinguishable from saving it —
  and the result was inherited by API callers who named that model. Saving is
  now a **Save as model default** button, and it keeps only the setup half:
  components, size, steps, sampler, scheduler and flags. The panel still comes
  back the way it was left, from its own scratch record.
- Switching diffusion model no longer wipes the prompt you just typed. It
  applies that model's settings and leaves everything describing the picture
  alone.
- Flash attention had no control in the Images form at all, and the form did
  not send the field, so the panel always ran with `auto` whatever was in the
  config. There is a selector now. Measured on a Vega 10 at 512×768 in 4 steps
  it is worth about 13% — and it changes the numbers, so a fixed seed gives a
  different picture with it on than off.
- **Save as API preset** left `flash_attn` out of what it stored.
- The toggle that hides the explanation under each field only existed in the
  Launch panel, nowhere near the Images form it also controls. The Images tab
  has its own now, sharing the same state.
- A LoRA named both by the request and by hand in the prompt was applied at the
  sum of the two weights. `sd-cli` keys adapters by resolved path and does
  `lora_map[key] += weight`, so a preset carrying one at 1.0 plus a caller who
  wrote `<lora:same:0.8>` got 1.8 — an over-cooked picture with nothing in the
  log to explain it. Anything the prompt already names is now left out, as is a
  repeat within the list, matched on the resolved path so `face`,
  `face.safetensors` and the absolute path count as one adapter. A
  `|high_noise|` tag stays separate, because `sd-cli` keeps those in their own
  map. Fixed alongside it: a LoRA in a subdirectory, or given by absolute path
  from outside the LoRA directory, was named in the prompt by bare stem, which
  sent `sd-cli` looking in the wrong place — and it treats a LoRA it cannot find
  as a log warning rather than a failed run.
- The full-size image view used `--bg-card` and `--fg`, neither of which was
  ever declared, so it fell back to the browser's own colours.

- A model or text encoder sitting in `loras/` is now shown as unusable and
  refused up front. Applying one used to reach sd-cli and come back as "LoRA
  has no diffusion or text-encoder targets" — true, and no help. The two are
  told apart by their tensor names: an adapter carries `lora_A`/`lora_B` or
  `lora_down`/`lora_up` weights, a model carries none.
- An image request naming a model took its text encoder and VAE from the panel's
  last run, so asking the API for Klein 9B ran it with the 4B's Qwen3 4B
  encoder — a picture that quietly ignored most of the prompt rather than an
  error. Settings now come from that model's own preset, or are guessed from
  the installed files.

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
