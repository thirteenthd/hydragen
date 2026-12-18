# Model Files — Artifacts, Layout, and Download

Model weights are not committed to this repository (their license travels with the weights). HydraGen `v0.1.0` serves **Qwen/Qwen3.8-Flash-Next** with **ISTA-DASLab's GSQ-RCO quantization** and shares Strata's on-disk pack layout, so an existing Strata model directory can be reused directly without re-downloading.

## Artifact Layout

| CLI Flag | Path (under your model root) | Approximate Size | Source |
|---|---|---:|---|
| `--native` | `models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | ~47 GB | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), `IQ3_XXS/` (routed-expert weights shard) |
| `--ple-gguf` | `models/IQ3_XXS/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` | ~29 GB | Same repo (n-gram / PLE table shard — streamed from disk, not loaded into RAM) |
| `--pack` | `packs/iq3_xxs/` | ~75 GB | Built from the GGUFs by `engine/tools/iq_pack.py` (also exports `tokenizer/`) |
| `--expert-profile` | `engine/data/expert-profile.bin` | 196 KB | **Ships in this repo** (boot routing seed) |
| `--draft-model` *(optional)* | `<your-model-root>/dflash2/` | ~3–5 GB | Optional DFlash2 speculative drafter pack (paired with `--draft dflash2 --spec 4`) |

### `IQ3_XXS` vs. `IQ3_S`

- **`IQ3_XXS`** (default): lowest host-RAM and I/O footprint (~47 GB shard 1 + ~29 GB PLE shard).
- **`IQ3_S`**: higher-precision 3.5-bit tier (~55 GB shard 1 + the same ~29 GB PLE shard, pack built under `packs/iq3_s/`). Recommended when 64 GB+ host RAM is available (or paired with `HG_HOST_EXPERT_MODE=hybrid`; see [TUNING.md](TUNING.md)).

---

## Fetching Weights & Building the Pack

The vendored Strata setup script downloads the pinned GGUFs over parallel connections with resume and SHA-256 verification, builds the native pack, and exports `packs/<tier>/tokenizer/`:

```bash
# Linux
bash engine/setup.sh --model IQ3_XXS --data-dir /data/models
```

```bat
:: Windows
cmd /c engine\SETUP.bat --model IQ3_XXS --data-dir D:\models
```

> **Tokenizer note:** `engine/serve/server.py` requires the `tokenizer/` folder exported inside `--pack` during pack creation (`vocab.json` / `merges.txt`). If the server reports a missing tokenizer, complete the pack export step first.

### Using Your Own Downloader

Download both shards keeping their original filenames, then run setup against `--gguf-dir` so it verifies hashes and builds the pack without re-downloading:

```bash
uvx hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF \
    --include "IQ3_XXS/*" --local-dir /data/gguf
bash engine/setup.sh --gguf-dir /data/gguf
```

(`uvx` comes from `pip install -U uv`; plain `hf` works via `pip install -U huggingface_hub`.)

---

## Licenses

- Weights derive from [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) through GSQ-RCO quantization and carry the **Qwen Community License 1.0** (see the model repo card).
- Engine provenance and licenses: [NOTICE](../NOTICE), [LICENSE](../LICENSE), and [UPSTREAM_DELTA.md](UPSTREAM_DELTA.md).
