# Reproduce, measure, extend

This repository is a research harness for one Blackwell desktop GPU, not a self-contained inference distribution. The flagship is an externally cloned and patched qwen4_fast engine. The vendored llama.cpp tree remains a research baseline and fallback.

## Environment and inputs

The checked-in [machine manifest](../benchmarks/machine-manifest.json) records an RTX 5070 Ti (16 GB nominal, SM 12.0, 70 SMs), Intel i7-14700F (28 logical CPUs), approximately 47 GiB RAM, WSL2 Linux, CUDA toolkit 12.9 and driver 617.42. Use a compatible CUDA compiler that supports `sm_120a`, Git, Python and the dependencies required by the upstream packing/serving tools. CMake is needed for the llama.cpp branch.

The root [pyproject.toml](../pyproject.toml) only declares NumPy and Python >=3.14; it is not a complete environment lock for qwen4_fast. Setup chooses `QWEN4_PY` (default a machine-local Python 3.12 path, falling back to `python3`). Set it to your actual interpreter with the upstream dependencies, including huggingface_hub. No fully pinned upstream source or dependency lock is present.

From a checkout:

```bash
export QWEN4_ROOT="$PWD"
export MODELS="$QWEN4_ROOT/models"   # or an absolute model directory
export QWEN4_PY="$(command -v python3)"
```

The [setup script](../scripts/setup_qwen4_fast.sh) expects these files before it can pack the flagship. Model files are not committed.

| Relative to MODELS | Purpose |
|---|---|
| `GSQ-RCO-Sub10G-MTP/Qwen4-35B-A3B-GSQ-RCO-Sub10G-MTP.gguf` | Mixed-bit target |
| `GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf` | Source embedding and target provenance |
| `GSQ-RCO-IQ2_S/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf` | PLE input supplied to runtime |
| `DFlash2/dflash2-Qwen4-35B-A3B-Q8_0.gguf` | Q8 draft weights |

The setup downloads a Q4 packed drafter and tokenizer-compat files from [chenwainuo/Qwen4-35B-A3B-qwen4_fast](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) and uses them to construct the Q8 pack. The source GGUFs and calibration/imatrix input are not automatically acquired by setup. Record their origin, revision, license and hashes rather than substituting arbitrary quantizations. The generic [download.sh](../scripts/download.sh) defaults to unsloth UD-IQ3_XXS, **not** the current flagship inputs.

The [Sub10G builder](../scripts/build_gsq_sub10g_mtp.sh) additionally expects `imatrix_unsloth.gguf` and a built llama-quantize, and hardcodes the original author's checkout root. Inspect/adapt that path locally before using the builder; it does not honor the environment variables above. The target tensor recipe is [gsq_sub10g_mtp_types.txt](../scripts/gsq_sub10g_mtp_types.txt). The L4 and NVFP4 builders are historical experiments, not interchangeable production recipes.

## Flagship launch

```bash
./scripts/setup_qwen4_fast.sh
./scripts/launch.sh
# Or stop that server and run:
MAX_SEQ=262144 PORT=8080 ./scripts/launch.sh
```

What setup does: clones qwen4_fast into `engines/qwen4_fast` if absent; applies the [local patch](../patches/qwen4_fast_iq1s.patch) if its IQ1_S marker is absent; compiles `csrc/engine_iq.cu` with `sm_120a`; packs target and drafter if missing. Launch supplies the PLE GGUF, int4 KV, the selected context allocation and DFlash2 mode. The API is bound to loopback.

**Reproduction caveats:** the external clone tracks upstream HEAD, not a known immutable commit. The marker only checks one patch feature, and existing binaries and packs are reused. For a clean rerun, verify the full upstream revision and patch before building; use a fresh engine/pack directory or explicitly rebuild stale artifacts after saving them. Do not assume a successful setup proves the tested binary was reconstructed. The original Wave 42/46 upstream SHA and model hashes are not fully recorded in their receipts.

Smoke test (while the service runs):

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Write a Python function that merges two sorted lists."}],"temperature":0,"max_tokens":128}'
```

This confirms API functionality, not benchmark parity. Launch forwards extra arguments to upstream serve.py. The patch adds `hybrid-copy` as an optional decode mode; default DFlash2 remains preferable for the three W42 measured workloads.

## llama.cpp baseline

```bash
./scripts/build.sh
# Inspect actual supported flags and choose the intended GGUF:
"$QWEN4_ROOT/engines/llama.cpp/build-sm120/bin/llama-server" --help
```

[build.sh](../scripts/build.sh) configures CUDA and the 120a-real architecture. [serve.sh](../scripts/serve.sh) launches the selected `MODEL` and accepts additional llama-server flags. **It terminates existing llama-server processes** before starting its own; use a dedicated test machine/session. Older sweeps use GPU placement, KV format and speculative flags that do not automatically translate to qwen4_fast. Consult the [evidence ledger](evidence.md) before reproducing a historical configuration.

## Measure correctly

The [API benchmark harness](../scripts/bench_api.py) was written for llama-server; it expects `/health` and uses llama-specific metadata/timing endpoints when present. Do not assume all are available in the qwen4_fast upstream API. Check endpoint support first; if exact tokenization or timings are absent, record the limitation, use the engine's tokenizer and direct timing output, and distinguish estimates from measured values.

Example on a compatible server (use an exact fixed prompt file of your own):

```bash
python3 scripts/bench_api.py \
  --url http://127.0.0.1:8080 --model qwen4 \
  --prompt-file /path/to/fixed-prompt.txt \
  --max-tokens 1024 --no-thinking --seed 0 \
  --condition warm_weights --runs 5 --keep-samples \
  --json-out /tmp/qwen4-code-edit.json
```

For an occupied-context sweep, use `--context` to approximate the combined prompt + generation budget; verify the returned actual prompt token count. Do not reuse the same cache state accidentally. `cold_weights`, `warm_weights` and `warm_kv` are separate conditions. Set the model paths/hashes explicitly where the harness cannot infer them. Avoid system-wide cache eviction on a shared host.

The [quality harness](../scripts/quality_check.py) supports fixed deterministic probes:

```bash
python3 scripts/quality_check.py --list-cases
python3 scripts/quality_check.py --only needle \
  --needle-lengths 8192 32768 65536 98304 122880 \
  --needle-depths 0.1 0.5 0.9 --no-thinking \
  --json-out /tmp/qwen4-needles.json
```

The quality harness requires exact tokenizer compatibility for meaningful lengths and llama-style endpoint support for some cases. The coding grader and [LiveCodeBench runner](../scripts/eval_lcb_v6.py) execute generated code; use an isolated disposable environment, not a privileged workstation with secrets. The LCB runner requires a local dataset and is not evidence of a completed LCB evaluation.

For each new run:
1. Save the repository and upstream revision, artifact hashes, exact prompt and tokenizer, configuration, context allocation and actual occupied tokens. Keep requests and cache conditions identical across modes.
2. Compare speculative and no-spec greedy output token IDs before accepting a performance change. Include long rollback and context-boundary tests; separately compare quantized targets against a quality baseline.
3. Record engine prefill/decode, request wall throughput, first-token latency, actual committed token counts, peak/idle GPU memory, host RAM and power. If measuring GPU deltas, sample baseline and peak under comparable conditions.
4. Run repeated trials (at least five where practical), report median and spread, preserve raw output and failures. Do not overwrite the historical JSONs.

A fresh [manifest.py](../scripts/manifest.py) run writes the machine-manifest path; save the existing artifact first, and store new snapshots separately if preserving history. Its `--hash` option records model hashes; its output schema is not identical to the currently checked-in compact manifest.

## Repository map

| Area | Role |
|---|---|
| [patches/](../patches/) | Specialized external qwen4_fast engine changes; IQ1_S dispatch, SM12 geometry, staging, hybrid-copy |
| [engines/llama.cpp/](../engines/llama.cpp/) | Vendored experimental baseline, not generated documentation |
| [benchmarks/](../benchmarks/) | Historical measurement receipts and analyzer output |
| [scripts/](../scripts/) | Build, serve, quantize, benchmark and quality tools |
| [tools/](../tools/) | GGUF inventory and Looped Qwen4 adapter/reference/parity tools |
| [tests/](../tests/) | Self-contained adapter GGUF fixture tests (not GPU serving validation) |
| [data/draft-vocab/](../data/draft-vocab/) | Draft vocabulary data; not prose |
| [assets/](../assets/) | Generated figures from W42, W45 and W46 receipts |

Other research entry points: [L4 analyzer](../scripts/lightcone_quant_analyze.py) and [L4 builder](../scripts/build_l4_nvfp4_sub10g.sh); [GSQ/NVFP4 hybrid builder](../scripts/build_gsq_nvfp4_hybrid.sh); [FlashHead builder](../scripts/build_flashhead.py); [draft vocab pruning](../scripts/build_dflash2_d2t40k.py); [KV sweep](../scripts/kv_sweep.sh); [warm sweep](../scripts/sweep.sh); [Basalt reference runner](../scripts/bench_basalt_v071.py). Some scripts contain machine-local paths, historical defaults and experimental assumptions. Inspect before executing; none is required for the flagship API smoke test.

The loop adapter tools and [fixture tests](../tests/test_loop_adapter_gguf.py) are inherited experimental work. They do not establish that the flagship qwen4_fast path supports loop adapters or that looped inference was benchmarked here.

Regenerate documentation figures after changing the underlying selected receipts:

```bash
python3 scripts/gen_rtx5070ti_svgs.py
```

The current figures and tables deliberately depict the recorded short workloads and occupied needle probes separately. New sustained occupied-context results deserve a new figure and receipt, not a relabeling of the existing one.
