# Tuning llama.cpp for a Vega 10 APU

Notes from making a 15 W laptop APU — Ryzen 7 PRO 3700U with Radeon
Vega 10 (`gfx902`, GCN 5, 10 CU), 16 GB DDR4-2400 dual channel — run
local models at something close to what its memory bus allows.

Measured on Ubuntu 26.04, Linux 7.0, Mesa 26.0.3 (RADV), llama.cpp
`b13368`. Numbers are from that one machine; the reasoning generalises
to any GCN-era APU, the specific constants do not.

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
DDR4-2400 bus can deliver. That is the end of the road for this
approach: what remains is physics, not configuration.

`test-backend-ops` passes 565/565 on both backends, identical to
stock, and the fence-timer warnings are gone from `dmesg`.

## What is left

**Sustained power.** Under continuous GPU load for more than about
three minutes the embedded controller's STAPM limit pulls the shader
clock toward 350 MHz even at 75 °C. Raising it needs `RyzenAdj`
writing to the SMU, which Secure Boot's integrity lockdown prevents.

**The bandwidth wall.** Dense models are now at the bus limit. Going
faster means reading fewer bytes per token: a mixture-of-experts model
with 1–3 B active parameters, or 1.58-bit / IQ2 quantisation.

**Model residency.** Keeping a 4 B and a 9 B loaded at once uses
9–10 GB and splits the 2 GB carve-out between them. For peak speed on
the 9 B, let idle models unload.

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
