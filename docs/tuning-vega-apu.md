# Tuning a Vega 10 APU for local inference

Notes from making a 15 W laptop APU — Ryzen 7 PRO 3700U with Radeon
Vega 10 (`gfx902`, GCN 5, 10 CU), 16 GB DDR4-2400 dual channel — run
local models at something close to what its memory bus allows.

Measured on Ubuntu 26.04, Linux 7.0, Mesa 26.0.3 (RADV), llama.cpp
`b13368` and `stable-diffusion.cpp` `master-1278`. Numbers are from
that one machine; the reasoning generalises to any GCN-era APU, the
specific constants do not.

It covers four rounds: a driver and kernel pass, a Vulkan shader
patch, raising the power limit once Secure Boot was off and carrying
that shader patch into the image generator, and finally getting the
right buffers into the VRAM window rather than merely enough of them.

## The ceiling worth knowing

Token generation on a dense model reads every weight once per token, so
it is bound by memory bandwidth, not arithmetic:

    tokens/sec  ≈  memory bandwidth  ÷  model size

DDR4-2400 dual channel is 38.4 GB/s in theory, about 31–32 GB/s from
the memory controller in practice. For a 6 GB model that is a hard
ceiling near 5 tok/s, whatever else is tuned. Knowing the ceiling is
what makes it possible to tell a tuning problem from physics — before
this work the 9 B model ran at roughly half its ceiling, which is what
said there was something to find.

## What was actually wrong

**The 2 GB VRAM eviction cliff.** The BIOS carves a fixed 2 GB frame
buffer out of system RAM. RADV asks for `VRAM|GTT` on every buffer, so
on any model larger than that carve-out the weights, the hot activation
and KV buffers (50–105 MB), and the ephemeral `pp512` scratch buffers
(485–505 MB) all competed for the same 2 GB. TTM then bounced buffers
between VRAM and GTT continuously. One hot activation buffer spilling
to GTT halved prompt processing.

**IOMMU in translated mode.** The default AMD-Vi `Translated` mode
doubles address-translation overhead on GTT buffers. This alone cost
nearly half of generation speed on GTT-resident weights: 4.53 vs
9.61 tok/s on the 4 B, 2.78 vs 5.25 on the 9 B.

**A 50 % TTM cap, GFXOFF, and a memory clock dip.** The kernel capped
GTT at 6.5 GB. Picasso's `GFXOFF` produced `Fence fallback timer
expired on ring gfx`. The GPU sat on `BOOTUP_DEFAULT`, letting the
memory clock fall to 933 MHz instead of 1200.

**A tile heuristic that excluded this hardware.** In `ggml-vulkan`,
`ggml_vk_amd_large_tile_supported()` disabled the 128×128 tile for
`Q4_K`, `Q4_0`, `Q8_0` and `IQ4_XS` on GCN + RADV, and used a 64×64
warptile where 32×128 suits 10 CUs at wave64. `Q4_K` alone is about
two thirds of the 4 B model's prompt-processing time.

## What was changed

Three layers, each revertible on its own.

**Userspace driver interposer.** A shim intercepts
`DRM_IOCTL_AMDGPU_GEM_CREATE`, filtered by `/proc/self/comm` so only
the llama.cpp and stable-diffusion.cpp processes are affected and the
Python controller is not. It queries live VRAM usage and places
buffers in three tiers: hot buffers up to 160 MB pinned in VRAM,
weight blocks packed into what remains, and overflow plus the giant
scratch buffers sent straight to GTT. Nothing then thrashes.

Wired in through a systemd drop-in rather than by editing the
controller, so the application stays unaware of it.

**GPU power profile.** `power_dpm_force_performance_level=manual`,
`pp_power_profile_mode=5` (COMPUTE), memory clock locked to 1200 MHz,
and the shader clock left free to idle at 200 MHz.

**Kernel command line.**

    iommu=pt
    ttm.pages_limit=3145728 ttm.page_pool_size=3145728
    amdgpu.ppfeaturemask=0xfff73fff
    amdgpu.lockup_timeout=10000,60000

`iommu=pt` is passthrough, which is what nearly doubled 9 B generation.
The TTM limits raise GTT from 6.5 to 12 GB, which with the 2 GB
carve-out puts 14 GB in reach of the GPU. The feature mask clears only
bit 15, `PP_GFXOFF_MASK`, which is what stops the fence timer warnings;
the rest of the default mask is kept.

**Reclaiming the rest of the RAM.** Running headless
(`multi-user.target`, `lightdm` disabled) returned about 1.5–2 GB and
most of the idle VRAM — 83–150 MB down to 25 MB. Dropping the kdump
`crashkernel` reservation returned another 512 MB, raising `MemTotal`
from 13.03 to 13.53 GB. Idle use is about 0.5 GB, so roughly 12.6 GB
is free.

**A net under it.** Granting the GPU 12 GB of a 13.5 GB machine leaves
only about 1.5 GB of OS headroom, which is thin enough that an
overcommit would otherwise take the box down rather than one model.
Two things catch that: 2 GB of zstd-compressed `zram` swap with
`vm.swappiness=10`, so it is a backstop and not a path the kernel takes
willingly, and `MemoryHigh=90%` / `MemoryMax=94%` on the controller's
own cgroup, so the pressure lands on the process that caused it. The
limits were 78 % / 85 % before, which had become the binding constraint
once the rest of the memory was freed.

**A 42-line patch to `ggml-vulkan`.** Enables the 128×128 large tile
for the four quantisation types above, and switches the GCN APU
warptile to `{256, 128, 128, 32, 32, 128, 2, 4, 4, 1, 64}`. It applies
only when the device is `AMD_GCN && uma && eMesaRadv`, and
`GGML_VK_GCN_APU_TUNING=0` turns it off at runtime. Built into a
separate binary directory so the stock build stays as a fallback.

## Results

Live through the controller's API, one model at a time, 636-token
prompt, 64 tokens generated.

| Model | Size | Before | After | |
|---|---|---|---|---|
| Qwen3.5-2B `Q4_K_M` | 1.18 GiB | pp 320, tg 21.5 | pp 325, tg 22.4 | pp +13–25%, tg +4–7% |
| Qwen3.5-4B `Q4_K_M` | 2.51 GiB | pp 51.6–55.9, tg 6.6–7.6 | pp 135, tg 10.2 | **pp 2.6×**, tg +34–54% |
| Qwen3.5-9B `IQ4_XS` | 5.95 GiB | pp 51.5–59.3, tg 2.6–2.8 | pp 69.5, tg 4.5 | pp +51%, **tg ~2×** |

The 2 B model barely moves because it already fitted inside the 2 GB
carve-out — it never had the eviction problem. The gain tracks how far
over that line a model sits, which is the clearest evidence the
diagnosis was right.

After tuning, the dense models run at roughly 85–98 % of what the
DDR4-2400 bus can deliver. That looked like the end of the road, and
for token generation on the larger models it was — but two things were
still being left on the table, and both are below.

`test-backend-ops` passes 565/565 on both backends, identical to
stock, and the fence-timer warnings are gone from `dmesg`.

## Raising the power limit

Everything above was done with Secure Boot on, which is why the first
write-up ended at "the clock is the wall and we cannot move it".
Turning Secure Boot off in the BIOS drops the kernel's integrity
lockdown, and `RyzenAdj` can then write the SMU registers directly.

The limits that matter on a 3700U are STAPM — a long-window thermal
budget the embedded controller enforces — and the two PPT windows.
Stock here is 17 W STAPM, not the 15 W in the chip's specification;
that figure is a TDP class rather than a limit anything reads. The
service sets 22 W STAPM, 28 W fast, 24 W slow, and a 93 °C Tctl limit
on a part whose TjMax is 105 °C.

**The embedded controller fights back.** Lenovo's EC rewrites those
registers on its own schedule, so setting them once does not hold. The
service re-applies them every 16 seconds, which is cheap and is the
only thing that makes the change stick.

More power is only useful with more air. The same service drives
`/proc/acpi/ibm/fan` on a curve with hysteresis — full speed at 70 °C
holding until it falls below 62 °C, level 7 at 62 °C or whenever the
GPU is more than 70 % busy, holding until 56 °C, and back to `auto`
when idle. The hysteresis is the point: without it the fan hunts
audibly at the threshold, and the service restores `auto` on stop so a
crash does not leave the machine screaming.

## The image generator had the same bug

`stable-diffusion.cpp` links its own copy of `ggml`, so none of the
Vulkan work above reached it — the two binaries were built weeks apart
and the patch only ever touched one of them. Image generation was
roughly 2–3× slower than it had been before any of this started, which
is the kind of result that looks like a regression from the tuning and
is in fact a layer the tuning never got to.

`GGML_VK_PERF_LOGGER=1` named the culprit in one run: `MUL_MAT q4_0`
was **86.9 %** of total runtime, moving at 272–343 GFLOPS/s. That is
the same upstream line as before — `mul_mat_l` forced off for
non-coopmat devices — reached by a different binary. The same patch,
applied to the matching release tag and extended to the quantisation
types diffusion models actually use, took peak `MUL_MAT` throughput to
1,083–1,481 GFLOPS/s.

**The output is bit-exact.** MAE 0.0000 and PSNR 99.99 dB against the
stock build, which is the only evidence that matters for a shader
change: a tile-size patch that altered a single pixel would be a bug,
not an optimisation.

One thing had to be undone. The allocator interposer is now filtered to
`llama*` processes only. `sd-cli` run with `--offload-to-cpu` wants its
455 MB compute workspace in real VRAM, and the interposer was pushing
it to GTT — excluding the diffusion binary is worth 13.6 % on its own.

| Build and power | Wall clock |
|---|---|
| Stock build, 17 W (the regressed state) | 175–285 s |
| Stock build, 22 W | 166 s |
| Patched build, 22 W, with interposer | 111 s |
| Patched build, 22 W, interposer excluded | 108 s |
| Patched build, 25 W | **94 s** |

512×768 at 4 steps, FLUX.2 Klein 4B `Q4_0`, `--flash-attn on
--conv-direct on`, fixed seed. 1.77× against the stock build at the
same 22 W, and back under the pre-tuning baseline of about 23 s/step.

Measured again through the controller's own API on a later day — five
runs at 22 W, no instrumentation attached — the same workload came in
at 92–102 s, which agrees with the bench figures. It did not stop
there: where the memory goes turned out to matter as much as how fast
the arithmetic is, and that is the next section but one.

## What the clock is doing now

With 22 W granted and the fan at full speed, the shader clock still
never reaches its 1400 MHz ceiling. Sampled every two seconds across a
full image generation, reading only sysfs:

    sclk      avg 945 MHz, max 1183 MHz        (ceiling 1400)
    GPU busy  95 %
    edge      90–97 °C
    core      max 89 °C                       (limit 93)
    STAPM     avg 21.1 W, max 21.9 W          (limit 22)
    PPT fast  avg 24.6 W, max 28.1 W          (limit 28)
    EDC VDD   avg 45–51 A, max 59.8–60.0 A    (limit 60)

There is no single lever left. STAPM averages 96 % of its limit, core
temperature peaks at 96 % of its, PPT fast touches its ceiling, and EDC
reaches 60 A on peaks while averaging well below it. The part is
against the edge of its envelope on four axes at once, which is a
different situation from the one before Secure Boot came off — then,
one policy number was holding everything back.

That matters for what to try next. Raising EDC alone would only widen
the peaks; the averages say STAPM and temperature would take over
immediately. And EDC is not a policy number in the way STAPM is — it
describes what the voltage regulator is built to deliver, so moving it
is a claim about the hardware. Small steps, with a stability check at
each one, or not at all.

### A measurement that measured itself

The power figures above come from runs with a sampler attached, and the
sampler is not free. Polling `ryzenadj -i` every two seconds made the
same generation take 129 s and 137 s; with nothing attached it took
92–102 s. **The instrument cost about 30 %.**

That was isolated rather than assumed — a clean run started from an
already-hot 77 °C machine, so heat soak could not be the explanation.
It is worth stating because it probably accounts for part of the
188–285 s spread in an earlier round of A/B tests that could not be
made to isolate anything, and because the clock and temperature figures
here are trustworthy for the opposite reason: reading sysfs files costs
nothing measurable, so those were sampled the same way without
disturbing the result.

## Where the memory actually goes

The patch above made the arithmetic fast and left a second problem
standing: the 4 B diffusion model still ran with its hottest buffer in
GTT, on a machine whose VRAM was empty when the job started.

`sd-cli` reports what it wants. The weights are 2,346 MiB. The buffer
it reads and writes on every step is 395.8 MiB for text-to-image, and
668.0 MiB when a reference picture is passed with `-r`. The VRAM
window is 2,048 MiB. Nothing fits all at once, which is expected — but
*which* part ends up outside it is not a detail. The weights are
streamed through once per step; the compute buffer is read and written
over and over inside each step, which is what "hot" means here. Put the
streamed thing in fast memory and the re-read one in slow memory and
the ratio works against you every time.

**Allocation order decided it, not size.** Weights are staged first and
take what they can get, so they filled all 2,048 MiB before the compute
buffer was asked for at all. The buffer then had nowhere to go but GTT,
where `MUL_MAT q4_0` fell back to around 972 GFLOPS/s — most of the
tile patch's gain handed straight back.

The interposer could not help, because it had been excluded from
`sd-cli` on purpose: its threshold for sending a block to GTT was
380 MB, chosen for LLM weight blocks, and the 395.8 MiB compute buffer
is just over it. The one allocation that most needed to stay in VRAM
was the one the rule was most certain to evict.

### Reserving the space before it is asked for

Two changes, and the second is the one that matters.

**Smaller staging chunks.** Weights were staged in 1 GiB blocks, which
is the wrong granularity for a 2 GiB window: each block that does not
quite fit leaves roughly 270 MB stranded behind it. Capping the chunk
at 128 MB when the interposer is loaded packs about 95–96 % of the
window instead.

**Headroom, declared in advance.** `sd-cli` measures the GPU workspace
it will need before it stages any weights, and that number was simply
being thrown away. It is now handed to the interposer —
`x395_drv_set_weight_headroom(workspace + 64 MB)` — which stops filling
VRAM with weights that much short of the end. The reservation sizes
itself to the job: 459–519 MB for text-to-image, 732 MB for a `-r`
portrait, 595 MB for the 9 B, 64 MB for the VAE pass. Weight
allocations are tagged Tier-2, workspace allocations Tier-1, so the
allocator can tell the two apart rather than guessing from size.

The interposer also stopped pretending one profile fits both
workloads. `llama*` processes keep the v4.1 behaviour exactly,
environment variables and all; `sd-*` gets its own thresholds and
ignores the LLM ones the controller's unit exports, which is why the
diffusion binary could be brought back under the interposer instead of
being carved out of it.

### Convolution, where the generic path won

`--conv-direct on` sounds like the faster choice and is the slower
one here: 7.3 s against 5.9 s for the VAE decode. Direct convolution
avoids building the im2col matrix, but what it avoids is exactly the
`MUL_MAT` the tile patch had just made fast — so the generic path,
im2col followed by a 128×128 tiled multiply, now beats the specialised
one. The controller's default changed to `off`. Output is identical
either way.

### Results

| Build and settings | Wall | encode | sample | VAE |
|---|---|---|---|---|
| Stock, before any of this | 166.19 s | ~6 s | 153.07 s | ~7 s |
| Tile patch, `--conv-direct on` | 95.33 s | 3.45 s | 83.35 s | 7.30 s |
| Tile patch, `--conv-direct off` | 92.38 s | 3.00 s | 82.35 s | 5.94 s |
| **…plus VRAM packing and headroom** | **69.83 s** | 3.22 s | **59.57 s** | 5.92 s |

512×768 at 4 steps, FLUX.2 Klein 4B `Q4_0`, a clean VRAM window, 22 W.
**2.38× against stock, and bit-exact at every step** — MAE 0.0000,
PSNR 99.99 dB. Sampling works out to about 14.9 s per iteration against
stock's 38.3.

Passing a reference image with `-r` makes the compute buffer 668 MB
instead of 396 MB, so there is more to find room for and the headroom
reservation grows to 732 MB to match. Sampling there runs at 31.2 s
per iteration against 42.5 without the reservation — 36 % — for a
139.95 s run, and again bit-exact.

### The last 1,333 MiB

One more thing was sitting in that window, and it was the controller's
own doing: the router keeps a chat model resident for its whole idle
timeout, and an idle 2 B model holds 1,333 MiB of the 2,048. Unloading
it before a job and waiting for the memory to come back is worth
81/83/85 s against 68/71/73 s, measured three runs each way. The
controller now does this by default, which is the one piece of this
chapter that is in this repository rather than in a patch to something
else.

### Tried and not kept

Recorded because the negative results cost as much to get as the
positive ones, and because each of them is a plausible idea:

- **2D L2 tile swizzling** in `mul_mm.comp` (`SW=8/2`) — within ±1 %,
  which on this machine means no effect at all. Reverted.
- **Other warptiles for `Q4_0`** — 64×64 with `WMITER=2/4` came in 7–9 %
  behind the 32×128 the patch settles on.
- **`RADV_PERFTEST=transfer_queue`** — slightly slower, 19.43 → 20.26
  s/it.
- **Step-skipping caches.** `easycache` skipped none of the four steps.
  `spectrum` with `warmup=2,window=2,stop=0.95` does save about a
  quarter of sampling time, but at MAE 9.23 / PSNR 23.96 dB / SSIM
  0.8833 it is a draft mode, not a free one; `taylorseer` (SSIM 0.7666)
  and simply dropping to 3 steps (0.7991) are softer still. Kept
  available, not made the default: 4 lossless steps is what a detailed
  portrait needs.
- **Further driver-level knobs** — Linux 7.0 with Mesa 26.0.3 already
  uses 2 MB GPU pages (`vm_fragment_size=9`), a 2048 M BAR, the COMPUTE
  DPM profile and a locked 1,200 MHz MCLK. Picasso exposes no voltage
  curve through `pp_od_clk_voltage`, so there is no undervolt to find.

## What is left

**Power, but not much of it.** Four limits are now within a few per
cent of binding at once, so there is no obvious single number left to
raise — see above. Anything further would mean lifting STAPM, EDC and
the thermal limit together, on a chassis whose fan is already at full
speed, and the clock would still be short of its 1400 MHz ceiling.

**The bandwidth wall.** Dense models are now at the bus limit, and the
extra watts prove it from the other direction: the 2 B model gained
9–13 % from the power unlock, the 9 B gained nothing at all. Measured
through the API, the 9 B moves 5.19 tok/s × 6.39 GB = 33.2 GB/s, which
is 86 % of DDR4-2400's theoretical peak, while the 2 B manages only
28.7 GB/s. The small model had headroom for a faster clock to claim;
the large one did not. Going faster means reading fewer bytes per
token: a mixture-of-experts model with 1–3 B active parameters, or
1.58-bit / IQ2 quantisation.

**Model residency.** Keeping a 4 B and a 9 B loaded at once uses
9–10 GB and splits the 2 GB carve-out between them. For peak speed on
the 9 B, let idle models unload — the controller now does this for
image jobs on its own, but two chat models competing is still worth
avoiding by hand.

**Which buffer, not how much.** The gain in the last section came from
deciding what the 2 GB window holds rather than from making anything
faster, and that question is not finished. The reservation is sized
from a number `sd-cli` already measures; nothing equivalent exists on
the llama.cpp side, where the interposer is still working from fixed
size thresholds. Whether a 4 B or 9 B chat model would gain the same
way has not been tested.

## Reverting

Each layer is independent:

- Stock binary — restore the backed-up `config.json`, restart the service
- Vulkan patch only — set `GGML_VK_GCN_APU_TUNING=0`
- Interposer — remove the systemd drop-in, `daemon-reload`, restart
- Power profile — disable the boost service, set `power_dpm_force_performance_level` back to `auto`
- Kernel parameters — run the revert script, reboot
- kdump reserve — move the backed-up `kdump-tools.cfg` back, set `USE_KDUMP=1`, `update-grub`
- zram — disable the service, `swapoff /dev/zram0`
- Desktop — `set-default graphical.target`, enable `lightdm`
- Power and fan — disable the power/fan service, which restores `level auto`
- VRAM packing — restore the v4.1 interposer from its backup, restart the service
- Freeing the GPU before an image — untick it in Settings, or `sd_unload_llm: false`
- Diffusion patch — restore the backed-up `config.json`, restart the service
