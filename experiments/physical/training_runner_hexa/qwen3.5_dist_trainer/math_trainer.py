#!/usr/bin/env python3
"""Distributed SFT for Qwen3.5-MoE (hexa EP) on NuminaMath-style JSONL, mirroring dist_profiler.py."""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ep_gradients import supervision_weight, split_dp_and_ep_params, sync_and_clip, verify_replicas
import physical_protocol as protocol
from hexa_protocol import freeze_routers, verify_routers
import time
from typing import Any

import torch
import torch.distributed as dist
from torch.optim import AdamW
from transformers import AutoTokenizer

from qwen35_moe_dist.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from qwen35_moe_dist.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM

DEFAULT_MODEL_DIR = "models/Qwen3.5-35B-A3B"
DEFAULT_DATA_DIR = "data/training_datasets"
DATASET_PATHS = {
    "numinamath": os.path.join(DEFAULT_DATA_DIR, "numinamath-1.5-valid.jsonl"),
    "dolly": os.path.join(DEFAULT_DATA_DIR, "databricks-dolly-15k.jsonl"),
    "evol_instruct": os.path.join(DEFAULT_DATA_DIR, "data-evol_instruct-decontaminated.jsonl"),
}
PROMPT_PREFIX = "### Problem\n{problem}\n\n### Solution\n"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    protocol.add_arguments(p)
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p.add_argument("--verify-replicas", action="store_true",
                   help="Compare final replicated trainable weights across ranks outside timing")
    p.add_argument("--freeze-router", action=argparse.BooleanOptionalAction, default=False,
                   help="Freeze routed gates and check their weights after training")
    p.add_argument(
        "--dataset",
        type=str,
        # default="numinamath",
        # default="dolly",
        default="evol_instruct",
        choices=sorted(DATASET_PATHS),
        help="选择一份内置训练集；不会把多份数据拼接训练",
    )
    p.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="覆盖 --dataset，直接指定单个 JSONL/JSON 训练文件",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="每个 rank 每步样本数；全局每步 batch_size×world_size 条，交错划分",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=1024,
        help="单条序列截断长度（含 prompt+answer）；batch 内统一 pad 到此长度，形状固定为 (batch, max_length)",
    )
    p.add_argument(
        "--add-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="分词是否加 special tokens",
    )
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=None, help="全局优化步数上限（跨 rank 同步计数）")
    p.add_argument("--max-samples", type=int, default=None, help="仅使用前 N 条样本（调试）")
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10, help="每多少 optimizer step 打一次 loss")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn-implementation", type=str, default="flash_attention_2",
                   choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument(
        "--output-router-logits",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否加 HF router aux loss（默认关，与 Qwen3.5-MoE config / megablocks 训练一致："
             "megablocks 不在 MoE forward 里累加 LBL；config 里 output_router_logits=false）",
    )
    p.add_argument(
        "--router-aux-loss-coef",
        type=float,
        default=None,
        help="覆盖 config.router_aux_loss_coef；仅 --output-router-logits 时生效",
    )
    p.add_argument(
        "--fused-adam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="使用 PyTorch CUDA fused AdamW（显存/步时通常更好；不兼容时可 --no-fused-adam）",
    )
    p.add_argument(
        "--enable-tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="允许 TF32 用于 matmul / cuDNN（Hopper/Ada 等上常加速 attention/Linear）",
    )
    return p.parse_args()


def init_distributed() -> tuple[bool, int, int, int]:
    if not dist.is_available():
        return False, 0, 1, 0
    if dist.is_initialized():
        return (
            True,
            dist.get_rank(),
            dist.get_world_size(),
            int(os.environ.get("LOCAL_RANK", "0")),
        )
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False, 0, 1, 0

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)
        try:
            dist.init_process_group(backend=backend, device_id=dev)
        except TypeError:
            dist.init_process_group(backend=backend)
    else:
        dist.init_process_group(backend=backend)
    return True, dist.get_rank(), dist.get_world_size(), local_rank


def log(rank: int, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][rank {rank}] {msg}", file=sys.stderr, flush=True)


def nvidia_smi_used_mib(gpu_index: int) -> int | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_index),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
            stderr=subprocess.DEVNULL,
        )
        line = out.strip().splitlines()[0].strip()
        return int(line)
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError, IndexError, OSError):
        return None


def _cross_rank_mean(
    device: torch.device,
    is_dist: bool,
    world_size: int,
    values: list[float],
) -> list[float]:
    """对多个标量一次性 all_gather，返回各 rank 值的算术平均。"""
    vec = torch.tensor(values, dtype=torch.float64, device=device)
    if is_dist and dist.is_initialized() and world_size > 1:
        gathered = [torch.empty_like(vec) for _ in range(world_size)]
        dist.all_gather(gathered, vec)
        mat = torch.stack([x.detach().float().cpu() for x in gathered])
        return [float(mat[:, i].mean().item()) for i in range(len(values))]
    return list(values)


def load_samples(data_path: str, max_samples: int | None) -> list[dict]:
    with open(data_path, "r", encoding="utf-8") as f:
        head = f.read(8192)
        f.seek(0)
        if head.lstrip().startswith("["):
            samples = json.load(f)
            if not isinstance(samples, list):
                raise ValueError("JSON 根须为数组")
            out = [x for x in samples if isinstance(x, dict)]
            if max_samples is not None:
                out = out[:max_samples]
        else:
            out: list[dict] = []
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"第 {line_no} 行 JSON 解析失败: {e}") from e
                if not isinstance(rec, dict):
                    raise ValueError(f"第 {line_no} 行须为 JSON 对象")
                out.append(rec)
                if max_samples is not None and len(out) >= max_samples:
                    break
    if max_samples is not None:
        return out[:max_samples]
    return out


def format_sft_pair(rec: dict) -> tuple[str, str, str]:
    """返回 (prompt, answer, full_text)。无 prompt 时 answer 为空、full 即整段 input。"""
    if "input" in rec and isinstance(rec["input"], str):
        text = rec["input"]
        return "", "", text
    if "instruction" in rec and "response" in rec:
        instruction = str(rec["instruction"]).strip()
        response = str(rec["response"]).strip()
        context = str(rec.get("context") or "").strip()
        if context:
            prompt = f"### Instruction\n{instruction}\n\n### Context\n{context}\n\n### Response\n"
        else:
            prompt = f"### Instruction\n{instruction}\n\n### Response\n"
        return prompt, response, prompt + response
    if "problem" not in rec or "solution" not in rec:
        raise ValueError("样本须含 problem+solution、instruction+response 或 input 字段")
    problem = str(rec["problem"]).strip()
    solution = str(rec["solution"]).strip()
    prompt = PROMPT_PREFIX.format(problem=problem)
    return prompt, solution, prompt + solution


def _leading_special_id(tokenizer: Any, add_special_tokens: bool) -> int | None:
    if not add_special_tokens:
        return None
    sid = tokenizer.bos_token_id
    if sid is None:
        sid = tokenizer.eos_token_id
    return sid


def _encode_sft_ids(
    tokenizer: Any,
    prompt: str,
    answer: str,
    *,
    max_length: int,
    add_special_tokens: bool,
) -> tuple[list[int], int]:
    """单次拼接分词再截断，避免 prompt/full 分别 truncate 导致 plen 错位或全无监督 token。"""
    if not prompt:
        ids = tokenizer(
            answer or prompt,
            add_special_tokens=add_special_tokens,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        return ids, 0

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
    ids: list[int] = []
    sid = _leading_special_id(tokenizer, add_special_tokens)
    if sid is not None:
        ids.append(sid)
    ids.extend(prompt_ids)
    ids.extend(answer_ids)
    if len(ids) > max_length:
        ids = ids[:max_length]

    offset = 1 if sid is not None and len(ids) > 0 and ids[0] == sid else 0
    plen = offset
    for j, tid in enumerate(prompt_ids):
        pos = offset + j
        if pos >= len(ids) or ids[pos] != tid:
            break
        plen = pos + 1
    return ids, plen


def build_batch_specs(
    n_samples: int,
    bs: int,
    world_size: int,
    rank: int,
    indices: list[int],
) -> list[tuple[int, list[int]]]:
    """与 dist_profiler 相同交错：idx = base + rank + k * world_size。"""
    specs: list[tuple[int, list[int]]] = []
    step = bs * world_size
    for base in range(0, n_samples - step + 1, step):
        idxs: list[int] = []
        for k in range(bs):
            pos = base + rank + k * world_size
            if pos >= n_samples:
                break
            idxs.append(indices[pos])
        if idxs:
            specs.append((base, idxs))
    return specs


def collate_sft_batch(
    tokenizer: Any,
    samples: list[dict],
    sample_indices: list[int],
    *,
    max_length: int,
    add_special_tokens: bool,
    device: torch.device,
) -> dict[str, torch.Tensor | int]:
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    seqs: list[list[int]] = []
    plens: list[int] = []
    for i in sample_indices:
        prompt, answer, _full = format_sft_pair(samples[i])
        ids, plen = _encode_sft_ids(
            tokenizer,
            prompt,
            answer if prompt else _full,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
        )
        seqs.append(ids)
        plens.append(plen)

    pad_val = pad_id if pad_id is not None else 0
    return protocol.sft_batch(seqs, plens, max_length, pad_val, device)


def main() -> None:
    args = parse_args()
    if args.max_steps is not None and args.max_steps <= args.warmup_steps:
        raise ValueError("--max-steps must include at least one timed update after warmup")
    if args.grad_accum_steps < 1 or args.warmup_steps < 0 or args.log_every < 1:
        raise ValueError("Invalid accumulation, warmup, or logging interval")
    is_dist, rank, world_size, local_rank = init_distributed()
    log(rank, f"dist={is_dist} rank={rank} world={world_size} local_rank={local_rank}")

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    log(rank, "loading model ...")
    torch_dtype = getattr(torch, args.dtype)
    config = protocol.model_config(args, Qwen3_5MoeTextConfig, world_size)
    model = Qwen3_5MoeForCausalLM.from_pretrained(
        args.model_dir,
        config=config,
        dtype=torch_dtype,
        torch_dtype=torch_dtype,
        device_map=None,
        attn_implementation=args.attn_implementation,
        local_files_only=True,
    )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available() and args.enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model.to(device)
    layout = protocol.check_layout(model, config, world_size)
    log(rank, f"expert placement: {layout}")
    model.train()
    frozen = freeze_routers(model) if args.freeze_router else None
    log(rank, f"freeze_router={args.freeze_router} frozen_parameters={len(frozen or {})}")
    model.config.output_router_logits = args.output_router_logits
    if args.router_aux_loss_coef is not None:
        model.router_aux_loss_coef = args.router_aux_loss_coef
        model.config.router_aux_loss_coef = args.router_aux_loss_coef
    # if hasattr(model, "gradient_checkpointing_enable"):
    #     model.gradient_checkpointing_enable()
    log(
        rank,
        f"model ready on {device} (train) "
        f"output_router_logits={args.output_router_logits} "
        f"router_aux_loss_coef={model.router_aux_loss_coef}",
    )
    dp_params, ep_params = split_dp_and_ep_params(model)
    log(
        rank,
        "param sync groups: "
        f"dp_params={len(dp_params)} ({sum(p.numel() for _, p in dp_params):,} elems), "
        f"ep_local_expert_params={len(ep_params)} ({sum(p.numel() for _, p in ep_params):,} elems)",
    )

    data_path = args.data_path if args.data_path is not None else DATASET_PATHS[args.dataset]
    data_path = os.path.abspath(data_path)
    if not os.path.isfile(data_path):
        log(rank, f"数据文件不存在: {data_path}")
        sys.exit(1)

    dataset_label = "custom" if args.data_path is not None else args.dataset
    log(rank, f"loading data[{dataset_label}]: {data_path}")
    try:
        samples = load_samples(data_path, args.max_samples)
    except (ValueError, OSError) as e:
        log(rank, str(e))
        sys.exit(1)

    n_samples = len(samples)
    if n_samples == 0:
        log(rank, "数据为空")
        sys.exit(1)
    log(rank, f"loaded {n_samples} samples")

    bs = max(1, args.batch_size)
    adam_kw: dict[str, Any] = {"lr": args.lr, "weight_decay": args.weight_decay}
    if args.fused_adam and device.type == "cuda":
        adam_kw["fused"] = True
    try:
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad], **adam_kw)
    except (TypeError, RuntimeError):
        adam_kw.pop("fused", None)
        optimizer = AdamW([p for p in model.parameters() if p.requires_grad], **adam_kw)
        log(rank, "fused AdamW 不可用，已回退到默认实现")

    global_step = 0
    micro_step = 0
    running_loss = 0.0
    running_loss_count = 0
    lat_sum = 0.0
    lat_count = 0
    mem_sum = 0.0
    mem_count = 0
    max_nsmi_mib = 0
    step_times = []
    skipped = 0
    optim_step_t0: float | None = None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        ini_smi = nvidia_smi_used_mib(local_rank)
        if ini_smi is not None:
            max_nsmi_mib = max(max_nsmi_mib, ini_smi)

    if is_dist:
        dist.barrier()

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        indices = list(range(n_samples))
        if args.shuffle:
            rng = random.Random(args.seed + epoch)
            rng.shuffle(indices)

        specs = build_batch_specs(n_samples, bs, world_size, rank, indices)
        log(rank, f"epoch {epoch + 1}/{args.epochs}: {len(specs)} micro-batches on this rank")

        if not specs:
            raise ValueError("Need at least one full global batch")
        for base, idxs in specs:
            batch = collate_sft_batch(
                tokenizer,
                samples,
                idxs,
                max_length=args.max_length,
                add_special_tokens=args.add_special_tokens,
                device=device,
            )

            n_supervised = int(batch["n_supervised_cpu"])
            weight = supervision_weight(n_supervised, device)
            if not weight:
                skipped += 1
                continue
            if optim_step_t0 is None:
                if is_dist:
                    dist.barrier()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                optim_step_t0 = time.perf_counter()

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                use_cache=False,
                output_router_logits=args.output_router_logits,
            )
            loss = outputs.loss
            if loss is None:
                log(rank, "forward 未返回 loss，请检查 labels")
                sys.exit(1)

            loss_val = float(loss.detach().item())
            if rank == 0 and global_step == 0 and micro_step == 0:
                aux = outputs.aux_loss
                aux_f = float(aux.detach().item()) if aux is not None else 0.0
                coef = float(model.router_aux_loss_coef)
                lm_loss = (
                    loss_val - coef * aux_f
                    if args.output_router_logits and aux is not None
                    else loss_val
                )
                log(
                    0,
                    f"loss(首步, 与 megablocks/HF 默认同为 CE): lm_loss={lm_loss:.6f} "
                    f"total={loss_val:.6f} aux_raw={aux_f:.6f} coef={coef} "
                    f"n_supervised={n_supervised}",
                )
            (loss * (weight / args.grad_accum_steps)).backward()
            micro_step += 1
            running_loss += loss_val * weight
            running_loss_count += 1

            if micro_step % args.grad_accum_steps == 0:
                sync_and_clip(dp_params, ep_params, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if optim_step_t0 is not None:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    step_dt = time.perf_counter() - optim_step_t0
                    optim_step_t0 = None
                    if global_step <= args.warmup_steps:
                        if global_step == args.warmup_steps and device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats()
                            max_nsmi_mib = 0
                        if args.max_steps is not None and global_step >= args.max_steps:
                            break
                        continue
                    step_times.append(step_dt)
                    lat_sum += step_dt
                    lat_count += 1
                    mib = nvidia_smi_used_mib(local_rank) if torch.cuda.is_available() else None
                    if mib is not None:
                        mem_sum += float(mib)
                        mem_count += 1
                        max_nsmi_mib = max(max_nsmi_mib, mib)

                if global_step % args.log_every == 0 or global_step == 1:
                    n_loss = max(running_loss_count, 1)
                    avg_loss = running_loss / n_loss
                    running_loss = 0.0
                    running_loss_count = 0
                    loss_t = torch.tensor([avg_loss], dtype=torch.float64, device=device)
                    if is_dist and dist.is_initialized() and world_size > 1:
                        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                        avg_loss = float((loss_t / world_size).item())

                    local_avg_lat = lat_sum / lat_count if lat_count else float("nan")
                    local_avg_mem = mem_sum / mem_count if mem_count else float("nan")
                    cross_lat, cross_mem = _cross_rank_mean(
                        device,
                        is_dist,
                        world_size,
                        [local_avg_lat, local_avg_mem],
                    )
                    if rank == 0:
                        log(
                            0,
                            f"step={global_step} loss={avg_loss:.6f} "
                            f"(默认纯 CE；开 aux 时 total=CE+{model.router_aux_loss_coef}×aux) "
                            f"avg_per_step_latency_s={cross_lat:.4f} "
                            f"avg_per_rank_mem_MiB={cross_mem:.1f}",
                        )
                    log(
                        rank,
                        f"step={global_step} 本 rank 累计: "
                        f"avg_step_latency_s={local_avg_lat:.4f} n={lat_count}, "
                        f"avg_mem_MiB={local_avg_mem:.1f} n={mem_count}, peak_mem_MiB={max_nsmi_mib}",
                    )

                if args.max_steps is not None and global_step >= args.max_steps:
                    break

            if torch.cuda.is_available():
                torch.cuda.synchronize()

        if args.max_steps is not None and global_step >= args.max_steps:
            break

    if is_dist:
        dist.barrier()

    local_avg_lat = lat_sum / lat_count if lat_count else float("nan")
    local_avg_mem = mem_sum / mem_count if mem_count else float("nan")
    cross_lat, cross_mem = _cross_rank_mean(
        device, is_dist, world_size, [local_avg_lat, local_avg_mem],
    )
    if rank == 0:
        tail_loss = (
            running_loss / running_loss_count
            if running_loss_count > 0
            else float("nan")
        )
        log(
            0,
            f"训练结束汇总: optimizer_steps={global_step} "
            f"tail_avg_loss={tail_loss:.6f} (未凑满 log_every 的 micro-batch 平均) "
            f"avg_per_step_latency_s={cross_lat:.4f} avg_per_rank_mem_MiB={cross_mem:.1f}",
        )
    log(
        rank,
        f"done. optimizer_steps={global_step} "
        f"本 rank avg_step_latency_s={local_avg_lat:.4f} avg_mem_MiB={local_avg_mem:.1f} "
        f"peak_mem_MiB={max_nsmi_mib}",
    )
    if frozen is not None:
        verify_routers(model, frozen)
        log(rank, "Frozen router weights unchanged")
    replica_hash = verify_replicas(dp_params) if args.verify_replicas else None
    protocol.report(args, layout, step_times, max_nsmi_mib, task="sft",
                    trainable_replicas_sha256=replica_hash,
                    data_path=data_path, freeze_router=args.freeze_router,
                    grad_accum_steps=args.grad_accum_steps, max_grad_norm=args.max_grad_norm,
                    warmup_steps=args.warmup_steps, steps=global_step, skipped_batches=skipped,
                    incomplete_microsteps=micro_step % args.grad_accum_steps,
                    loss_weighting="global_supervised_tokens_per_microbatch",
                    optimizer="AdamW", lr=args.lr, weight_decay=args.weight_decay,
                    seed=args.seed, shuffle=args.shuffle, max_samples=args.max_samples,
                    output_router_logits=args.output_router_logits, sync="world_mean_global_clip",
                    timing_scope="first_forward_through_optimizer_zero_grad")
    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
