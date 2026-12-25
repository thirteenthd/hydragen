# Model Files — Artifacts, Layout, and Download

Model weights are not committed to this repository (their license travels with the weights). HydraGen `v0.1.0` serves **Qwen/Qwen3.8-Flash-Next** with **ISTA-DASLab's GSQ-RCO quantization** and shares Strata's on-disk pack layout, so an existing Strata model directory can be reused directly without re-downloading.

## Artifact Layout

| CLI Flag | Path (under your model root) | Approximate Size | Source |
|---|---|---:|---|
| `--native` | `models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | ~47 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), `IQ3_XXS/` (routed-expert weights shard) |
| `--ple-gguf` | `models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | ~29 GB | Same repo (n-gram / PLE table shard — streamed from disk, not loaded into RAM) |
| `--pack` | `packs/iq3_xxs/` | ~75 GB | Built from the GGUFs by `engine/tools/iq_pack.py` (also exports `tokenizer/`) |
| `--expert-profile` | `engine/data/expert-profile.bin` | 196 KB | **Ships in this repo** (boot routing seed) |
| `--draft-model` *(optional)* | `<your-model-root>/dflash2/` | ~3–5 GB | Optional DFlash2 speculative drafter pack (paired with `--drafter hybrid --spec 6`; `--drafter auto` picks it up automatically when present) |

### `IQ3_XXS` vs. `IQ3_S`

- **`IQ3_XXS`** (default): lowest host-RAM and I/O footprint (~47 GB shard 1 + ~29 GB PLE shard).
- **`IQ3_S`**: higher-precision 3.5-bit tier (~55 GB shard 1 + the same ~29 GB PLE shard, pack built under `packs/iq3_s/`). Recommended when 64 GB+ host RAM is available (or paired with `HG_HOST_EXPERT_MODE=hybrid`; see [TUNING.md](TUNING.md)).

---

## Fetching Weights & Building the Pack

The supported route is `hf download` for the published shards plus `engine/tools/iq_pack.py` for the
pack (the pack step also exports `packs/<tier>/tokenizer/`):

```bash
# Linux / Windows (PowerShell) — pack-layout presets
uvx hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF \
    --include "IQ3_XXS/*" --local-dir /data/models/models/IQ3_XXS
.venv/bin/python engine/tools/iq_pack.py \
    --gguf /data/models/models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --out /data/models/packs/iq3_xxs
```

`./install.sh --download-models` (or `.\install.ps1 -DownloadModels`) runs exactly these two steps
for the selected preset. (`uvx` comes from `pip install -U uv`; plain `hf` works via
`pip install -U huggingface_hub`.)

> **Tokenizer note:** `engine/serve/server.py` requires the `tokenizer/` folder exported inside `--pack` during pack creation (`vocab.json` / `merges.txt`). If the server reports a missing tokenizer, complete the pack export step first.

> **`--expert-profile` note:** `engine/data/expert-profile.bin` is a per-artifact routing seed — its
> header carries the layer/expert counts and `read_expert_profile` refuses a profile cut for a
> different model. Ship it only with the preset it was cut for (Qwen3.8-Flash-Next); omit the flag
> for any other model and the engine learns routing at boot.

## Published Qwen4-35B-A3B (direct `--gguf`, no pack)

The published 2-shard GGUFs load directly — no pack, no `--ple-gguf`, no external tokenizer
directory (the `qwen4` tokenizer is read from the GGUF):

```bash
uvx hf download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-IQ3_XXS/*" --local-dir /data/models/models/qwen4-35b-a3b

.venv/bin/python engine/serve/server.py --engine hydragen \
    --config configs/hydragen-12gb-qwen4-iq3xxs.json --port 8080
```

`./install.sh --model qwen4-35b-a3b-ud-iq3_xxs` (or `-ud-q4_k_xl`) resolves the same paths;
`--gguf <path>` takes any other GGUF directly.

### Automatic model selection

When `--model` is omitted, `install.sh`, `install.ps1` and `engine/tools/configure.py` pick the
Qwen4-35B-A3B quant from the GPU you actually have:

| GPU memory | Model selected |
|---|---|
| under 20000 MiB (12 GB class) | `qwen4-35b-a3b-ud-iq3_xxs` |
| 20000 MiB and above (24 GB class) | `qwen4-35b-a3b-ud-q4_k_xl` |

The Qwen3.8-Flash-Next pack is never selected automatically; it requires an explicit
`--model qwen3.8-flash-next`. Expert residency follows the same rule of thumb: hosts under
24576 MiB of RAM mmap without pinning, and hosts from 24576 MiB up run the hybrid expert tier
with a pinned hot set instead of pinning the whole arena.

### Prebuilt engine binaries

`install.sh` and `install.ps1` install a prebuilt `hydragen_serve` from the GitHub Release
matching `HYDRAGEN_VERSION` instead of compiling, and fall back to a source build only when the
asset is missing or fails verification. The assets are named per platform without a version
(`hydragen-linux-cuda-x86_64.tar.gz`, `hydragen-windows-cuda-x86_64.zip`), the checksum sidecar is
`SHA256SUMS.txt`, and the archive root also carries `BUILD_INFO.json` with the version, commit,
platform, CUDA version, architectures and binary digests. Override the source with
`HYDRAGEN_RELEASE_BASE_URL` (alias `HYDRAGEN_PREBUILT_URL`); `file://` URLs are accepted, which is
how an air-gapped host installs from a local copy. On Linux the shipped binary resolves its bundled
CUDA libraries from its own directory, so no `LD_LIBRARY_PATH` is required.

To confirm an installed engine answers the config you installed, run
`engine/tools/configure.py --verify`; with no `--config` argument it verifies the generated
`hydragen.json` at the repository root and prints the path it used.

---

## Licenses

- Weights derive from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) through GSQ-RCO quantization and carry the **Qwen Community License 1.0** (see the model repo card).
- Engine provenance and licenses: [NOTICE](../NOTICE), [LICENSE](../LICENSE), and [UPSTREAM_DELTA.md](UPSTREAM_DELTA.md).
