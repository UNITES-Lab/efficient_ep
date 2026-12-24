# Hexa-MoE

Balanced co-activation expert placement, deduplicated domain-aware communication, and sparse fused-dispatch kernels for distributed Mixture-of-Experts (MoE) training and inference.

## Overview

In Expert Parallelism (EP), standard All-to-All dispatch sends up to $k$ copies of each token hidden state across ranks and often suffers from severe expert load imbalance or redundant cross-domain transfers when multiple selected experts reside in the same GPU communication domain.

Hexa-MoE builds on Occult’s rank-level token deduplication, SFD/EPD formats, and local atomic aggregation. The following components work together.

1. **Balanced Co-Activation Expert Placement**: Profiles per-expert activation frequencies and pairwise co-activation graphs, groups strongly co-activated experts into compact units, and assigns units across GPUs via balanced optimization (CP-SAT) to minimize absolute deviations from the target assignment load.
2. **Simplified (SFD) and expanded (EPD) token formats with deduplicated exchange**: Eliminates redundant token transmissions across ranks and supports both single-stage deduplicated All-to-All and two-stage domain-aware exchange (forwarding once per remote domain and broadcasting locally within the domain), with optional ordered returns for live prefill.
3. **CUDA / Triton Sparse Kernels & DeepEP/DeepGEMM Extensions**: Executes expert FFNs directly from deduplicated SFD tokens using compact tiled metadata and atomic aggregation, alongside BF16 SM90/SM100 DeepGEMM adaptations and a DeepEP layout patch.

The repository includes a CPU reference, GPU drivers, and analysis tools. The CPU tests use the rounded latency observations from Supplementary Table C7. For a new run, supply the checkpoint, data, and expert layouts.

## Architecture

![Hexa-MoE placement and two-stage domain-aware dispatch overview](docs/figures/overview.svg)

*Figure 1. Overview of the Hexa-MoE placement pipeline (routing profiling, co-activation grouping, balanced GPU assignment) and a comparison between direct single-stage dispatch and two-stage domain-aware dispatch across four 2-GPU domains.*

### Repository Layout

| Directory | Contents |
| :--- | :--- |
| [reference/](reference/) | CPU reference implementation of routing profiling ([routing.py](reference/routing.py)), co-activation unit construction and CP-SAT solver ([archived_solver.py](reference/archived_solver.py)), and synthetic end-to-end demo ([demo.py](reference/demo.py)). |
| [runtime/](runtime/) | Installable `hexa_moe` PyTorch/CUDA/Triton package implementing SFD/EPD dispatch, deduplicated combine, block-sparse GEMM, tiled metadata, and forward/backward autograd operators ([setup.py](runtime/setup.py)). |
| [kernels/](kernels/) | SM90 ([kernels/sm90/](kernels/sm90/)) and SM100 ([kernels/sm100/](kernels/sm100/)) BF16 DeepGEMM trees plus the DeepEP elastic-layout patch ([kernels/deepep/](kernels/deepep/)). |
| [experiments/ep8/](experiments/ep8/) | 8-GPU EP8 fixed-route replay, bitwise-verified ordered prefill, frozen-router SFT, numerical validation, baseline adapters (Occult, Tutel, Megatron-Core, native), layout builder, and controlled NCCL topology verifier. |
| [experiments/h200/](experiments/h200/) & [experiments/b200/](experiments/b200/) | Qwen3 / Qwen3.5 end-to-end prefill, decode, training, iso-memory, and stage-profiling benchmarks for Hopper (SM90) and Blackwell (SM100), plus benchmark configuration ([qwen3_matrix.json](experiments/h200/configs/qwen3_matrix.json)). |
| [experiments/physical/](experiments/physical/) | Model-family routing profilers, prefill runners, and SFT trainers for OLMoE, Qwen3-MoE, and Qwen3.5-MoE. |
| [analysis/](analysis/) | Statistical aggregation for user-generated measurements ([reproduce.py](analysis/reproduce.py)), communication-saving policy calibration ([fit_rule.py](analysis/fit_rule.py)), and Qwen3 benchmark command planner ([table07_plan.py](analysis/table07_plan.py)). |
| [tests/](tests/) | CPU unit tests for routing, placement validation, synthetic PyTorch kernels, topology checks, and statistical aggregation ([tests/](tests/)). |

## Installation

### CPU Reference and Unit Tests

```sh
python -m pip install -r requirements.txt
```

`requirements.txt` installs `numpy`, `ortools` (for the CP-SAT placement solver), and `pytest`. Installing `torch` (CPU) additionally enables the CPU reference tensor tests in [tests/test_torch_cpu.py](tests/test_torch_cpu.py).

### Hexa-MoE CUDA / Triton Runtime

On a Linux GPU host with PyTorch, CUDA Toolkit, Triton, and Ninja installed:

```sh
export TORCH_CUDA_ARCH_LIST=9.0   # Use 10.0 for Blackwell (SM100)
python -m pip install setuptools wheel packaging ninja numpy
python -m pip install --no-build-isolation ./runtime
python -c "import hexa_moe, hexa_moe_ops"
```

### Baseline compatibility

- Apply [elastic.patch](kernels/deepep/elastic.patch) to DeepEP commit `01dc3aaac82068020353dce2c302e38153c0bfaa` and copy [moe_layout.py](kernels/deepep/moe_layout.py) into DeepEP’s `deep_ep/` directory.
- [experiments/ep8/baseline_patch.py](experiments/ep8/baseline_patch.py) generates the Occult and Tutel compatibility patches and verifies the patched files.
- The repository does not include the MegaBlocks launcher used for the reported speedup of up to 2.65×.

The [DeepGEMM kernels](kernels/) support the GPU comparisons. The [topology tool](experiments/ep8/topology.py) checks the NCCL transport used for H1 and H2.

## Quick Start

Run the CPU test suite (includes synthetic checks and a C7 regression test):

```sh
python -m pytest -q
```

Run the synthetic CPU comparison of placement and direct vs. two-stage dispatch (requires `ortools`):

```sh
python -m reference.demo
```

Run an 8-GPU synthetic fixed-route replay smoke test (no checkpoint required):

```sh
torchrun --standalone --nproc-per-node=8 experiments/ep8/run.py replay --arm A --synthetic --output-dir outputs/synthetic
torchrun --standalone --nproc-per-node=8 experiments/ep8/run.py replay --arm D --synthetic --output-dir outputs/synthetic
```

## Expert Placement

The placement pipeline separates routing statistics collection from offline layout generation:

1. **Activation & Co-Activation Profiling**: `reference.routing.profile(expert_ids, num_experts)` computes activation frequencies $v$ and normalized co-activation matrix $P$. For full checkpoints, capture real routes with `experiments/ep8/inputs.py` or the profilers in [experiments/physical/fineweb_profiler/](experiments/physical/fineweb_profiler/).
2. **Co-Activation Unit Construction & Balanced Assignment**: `reference.archived_solver.units_from_graph` pairs co-activated experts into fixed-size units, and `reference.routing.place_ep8` assigns units across ranks with a CP-SAT solver enforcing exact per-GPU capacity.
3. **Layout Serialization & Validation**: [experiments/ep8/layouts.py](experiments/ep8/layouts.py) builds, validates, and loads EP8 permutation maps (`8 ranks x 32 local experts`, 40 layers):

```sh
# Build layouts from captured per-layer route NPZ files
python -m experiments.ep8.layouts build --routes-dir outputs/calibration --unit-size 2 4 --seconds 1 --output outputs/layouts.json
python experiments/ep8/layouts.py validate --layout-file outputs/layouts.json

# Or generate deterministic synthetic layouts for smoke testing
python -m experiments.ep8.layouts generate-synthetic --output outputs/synthetic_layouts.json --seed 0
```

Pass the calibrated file via `--layout-file outputs/layouts.json` or `export HEXA_LAYOUT_FILE="$PWD/outputs/layouts.json"`. The `identity` layout is always generated on demand.

## Distributed Execution

Hexa-MoE supports two deduplicated communication schedules over the same SFD/EPD runtime (`runtime/hexa_moe/`):

- **Single-Stage Deduplicated All-to-All** (`dispatch_infer_op` / `dispatch_train_op`, `compute_*_op`, `combine_*_op`): Each source rank sends at most one copy of a token to each destination rank hosting one or more selected experts, eliminating duplicate per-expert token payloads.
- **Two-Stage Domain-Aware Exchange** ([experiments/ep8/two_stage.py](experiments/ep8/two_stage.py)): Groups ranks into high-bandwidth local domains (e.g., 2-GPU NVLink/P2P pairs). Tokens cross inter-domain links at most once per destination domain leader and are fanned out locally within each domain; combine reverses the hierarchy with intra-domain aggregation followed by inter-domain return.
- **Ordered-Return Combine** ([experiments/ep8/compact_cuda.py](experiments/ep8/compact_cuda.py)): Accumulates returned expert outputs in deterministic expert order to ensure bitwise agreement with a single-device reference during ordered prefill evaluation.
- **Controlled Single-Host Topologies** ([experiments/ep8/topology.py](experiments/ep8/topology.py)): Patches a private NCCL `v2.27.3-1` build to switch between uniform full-P2P (H1) and paired-domain P2P+SHM (H2), and verifies all 56 directed world-group links from NCCL initialization logs.

## Benchmarking

Use a fresh output directory for each condition. The EP8 training driver stores checkpoints and measurements under `experiments/ep8/raw/`.

- **EP8 Fixed-Route Replay & Ordered Prefill** ([experiments/ep8/run.py](experiments/ep8/run.py)): Use [factorial.py](experiments/ep8/factorial.py) for a matched `2x2` placement × exchange factorial design across arms `A` (baseline co-activation + single-stage), `B` (baseline + two-stage), `C` (Hexa balanced + single-stage), and `D` (Hexa balanced + two-stage).
- **Frozen-Router SFT** ([experiments/ep8/prepare_sft.py](experiments/ep8/prepare_sft.py), [experiments/ep8/sft_run.py](experiments/ep8/sft_run.py), [experiments/ep8/quality_eval.py](experiments/ep8/quality_eval.py)): End-to-end distributed fine-tuning and downstream evaluation on Qwen3.5-35B-A3B.
- **Qwen3 End-to-End & Iso-Memory Benchmarks** ([experiments/h200/qwen3_e2e.py](experiments/h200/qwen3_e2e.py), [experiments/h200/bench_iso_memory.py](experiments/h200/bench_iso_memory.py), [experiments/b200/bench_b200.py](experiments/b200/bench_b200.py)): Prefill, decode, and SFT comparisons against DeepEP + grouped-GEMM baselines across EP2, EP4, and EP8.

## Reproducing Experiments

Use separate documents for calibration and evaluation. For EP8, calibrate all 40 layers and capture held-out routes for layers 0, 10, 20, 30, 36, and 39. To count one-way cross-domain traffic for a given layout, run

~~~sh
python -m analysis.traffic --routes-dir outputs/replay_routes --layout-file outputs/layouts.json --output outputs/traffic.csv --summary outputs/summary.csv
~~~

The script counts distinct remote token–rank pairs in each layer. Tables 3 and A3 report the recorded volumes. Counts for a new run depend on its per-layer routes and layouts.

For physical training, [sft_batch](experiments/physical_protocol.py) fills the input tensor before copying the target labels. Earlier trainers copied labels before inserting tokens. The trainer version for Figures 18–19 is unverified. Those figures report recorded timings and memory. Table 26 covers complete EP8 training steps.

The Qwen3 training commands from [table07_plan.py](analysis/table07_plan.py) time forward and backward passes with detached routing scores. Pass `--score-to-input` to [qwen3_e2e.py](experiments/h200/qwen3_e2e.py) to include the score-to-input gradient in Eq. (11).

For Qwen3 run planning and endpoint model fitting on separate measurement files, use

~~~sh
python analysis/table07_plan.py --output-dir outputs
python analysis/fit_rule.py --calibration outputs/raw_csv/calibration_pairs.csv --eval outputs/raw_csv/eval_pairs.csv --output-dir outputs/policy
python experiments/h200/aggregate_paper.py --ledger outputs/table07_fresh.jsonl --attn flash_attention_3 --out outputs/qwen3_summary.md
~~~

## Numerical Validation

- **CPU unit tests**: `python -m pytest -q` validates routing frequency/co-activation math, exact single-stage and two-stage CPU dispatch/combine reconstruction, EP8 permutation invertibility, token packing, route validation, NCCL topology verification, statistical aggregation, and (when `torch` is installed) CPU reference kernels in [tests/test_torch_cpu.py](tests/test_torch_cpu.py).
- **Single-layer GPU forward/backward checks**: [experiments/ep8/numerical_check.py](experiments/ep8/numerical_check.py) (synthetic weights) and [experiments/ep8/checkpoint_numerical_check.py](experiments/ep8/checkpoint_numerical_check.py) (real Qwen3.5 checkpoint weights) compare BF16 forward outputs, input gradients, routing-score gradients, and expert weight gradients against both FP32 and materialized BF16 references across `identity` and custom layouts, including skewed and empty-peer routing cases.
- **Bitwise ordered prefill**: `experiments/ep8/run.py prefill` asserts exact SHA-256 hash agreement across token IDs, router logits, ordered expert IDs, BF16 coefficients, all 40 block outputs and final hidden states on all 8 ranks before and after timing.
- **Kernel-level Hopper/Blackwell checks**: `experiments/h200/test_numerics.py` and `experiments/b200/test_numerics.py` validate SFD/EPD DeepGEMM forward and backward kernels.

## Hardware Requirements

| Workload | Minimum Hardware | Key Software Requirements |
| :--- | :--- | :--- |
| CPU tests & reference placement | Multi-core CPU | Python 3.12, `numpy`, `ortools`, `pytest` (optional: CPU `torch`) |
| Standalone EP8 synthetic replay & numerics | 1 × 8-GPU node (Hopper H100/H200 or Blackwell B200) | Linux, CUDA 12.9+, PyTorch 2.8+, Triton 3.4+, Ninja |
| Qwen3.5-35B-A3B replay, ordered prefill, SFT | 1 × 8-GPU node (≥80 GiB/GPU for reference prefill validation) | Above + `transformers`, `safetensors`, FlashAttention 2, `flash-linear-attention`, `causal-conv1d`, local checkpoint |
| Qwen3-30B / 235B end-to-end benchmarks | 2–8 × H200 or B200 GPUs | Above + DeepEP, CUTLASS v4.2.1, FlashAttention 3, NVSHMEM, NCCL dev headers, local checkpoints & datasets |

## License

This repository is released under the [Apache License 2.0](LICENSE). Third-party components (DeepGEMM SM90/SM100, DeepEP integration, and adapted Hugging Face model files) retain their respective upstream licenses and attributions; see [NOTICE.md](NOTICE.md) and [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).
