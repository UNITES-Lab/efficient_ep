#!/usr/bin/env python3

import argparse
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import physical_protocol as protocol
from hexa_protocol import forward_seconds
import time
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from qwen35_moe_dist.configuration_qwen3_5_moe import Qwen3_5MoeConfig
from qwen35_moe_dist.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration

DEFAULT_MODEL_DIR = "models/Qwen3.5-397B-A17B"
DEFAULT_DATA_PATH = "data/text_4plus_gt2k.jsonl"  # Math


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    protocol.add_arguments(p)
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p.add_argument("--sample-offset", type=int, default=20)
    p.add_argument("--dispatch-profile", action="store_true",
                   help="Measure row counts in a separate pass after timing")
    p.add_argument("--timing-scope", choices=("legacy", "backbone", "full"), default="legacy",
                   help="Original wall clock, forward without LM head, or forward with LM head")
    p.add_argument(
        "--data-path",
        type=str,
        default=DEFAULT_DATA_PATH,
        help="HELMET RULER 合并后的 JSONL（每行一个 JSON 对象，需含 input 字段）；"
             "若以 '[' 开头则仍按整文件 JSON 数组解析以兼容旧格式",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="每个 rank 每步最多处理的样本数；全局每步覆盖 batch_size×world_size 条样本，"
             "按 idx = base + rank + k×world_size 交错分配，各 rank 样本互不重叠",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=2048,
        dest="max_length",
        metavar="N",
        help="单条序列截断长度；padding 下为每条上限；packed 下每条截断后再拼接，"
             "总长约 batch_size×N，过大仍可能触发 FLA/linear_attn 问题，需减小 --batch-size 或改用 padding",
    )
    p.add_argument(
        "--add-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="分词时是否加 special tokens",
    )
    p.add_argument("--max-batches", type=int, default=None,
                   help="与 --profile-batches 同时存在时取较小值，限制每轮 forward 步数")
    p.add_argument(
        "--profile-batches",
        type=int,
        default=16,
        help="每个 warmup/timed 轮次内执行的 forward 批次数（不跑满数据集）",
    )
    p.add_argument(
        "--warmup-rounds",
        type=int,
        default=2,
        help="计时前 warmup 轮数（不计入平均时间）",
    )
    p.add_argument(
        "--timed-rounds",
        type=int,
        default=5,
        help="正式计时的轮数，平均时间为这些轮 wall time 的算术平均",
    )
    p.add_argument("--cleanup-every-batches", type=int, default=16,
                   help="每隔 N 个 batch 做一次显存/对象清理（0=关闭；建议 50/100 起）")
    p.add_argument("--cleanup-every-secs", type=float, default=0.0,
                   help="每隔 N 秒做一次显存/对象清理（0=关闭；建议 30/60 起）")
    p.add_argument("--dtype", type=str, default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--attn-implementation", type=str, default="flash_attention_2",
                   choices=["eager", "sdpa", "flash_attention_2"])
    p.add_argument(
        "--attention-mask-mmap-max-rows",
        type=int,
        default=None,
        metavar="N",
        help="可选：累积 attention_mask mmap 的最大行数（总样本数），默认不设上限。"
             "与 MoE mmap 一样是按需 truncate 扩容，不设此项则文件会持续变长直至跑完。",
    )
    return p.parse_args()


def init_distributed() -> tuple[bool, int, int, int]:
    """Returns: (is_dist, rank, world_size, local_rank)"""
    if not dist.is_available():
        return False, 0, 1, 0
    if dist.is_initialized():
        return (True, dist.get_rank(), dist.get_world_size(),
                int(os.environ.get("LOCAL_RANK", "0")))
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
            # Older PyTorch: no device_id
            dist.init_process_group(backend=backend)
    else:
        dist.init_process_group(backend=backend)
    return True, dist.get_rank(), dist.get_world_size(), local_rank


def log(rank: int, msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}][rank {rank}] {msg}", file=sys.stderr, flush=True)


def _finite_mean_min_max(t: torch.Tensor) -> tuple[float, float, float] | None:
    """仅对有限元素求 mean/min/max；无有限元素时返回 None（兼容无 torch.nanmean/nanmin 的旧版）。"""
    finite = t[torch.isfinite(t)].double()
    if finite.numel() == 0:
        return None
    return (
        float(finite.mean().item()),
        float(finite.min().item()),
        float(finite.max().item()),
    )


def _distribution_balance_line(name: str, col: torch.Tensor) -> str | None:
    """对一列标量计算跨 rank 均衡度：CV、max/mean、Jain、Gini、(max−min)/mean、max−min。至少 2 个有限样本。"""
    finite = col[torch.isfinite(col)].double()
    n = int(finite.numel())
    if n < 2:
        return None
    mean = finite.mean()
    if not torch.isfinite(mean) or mean <= 0:
        return None
    std = finite.std(unbiased=False)
    cv = float((std / mean).item())
    max_over_mean = float((finite.max() / mean).item())
    sum_x = finite.sum()
    sum_x2 = (finite * finite).sum().clamp(min=1e-30)
    jain = float(((sum_x * sum_x) / (n * sum_x2)).item())
    xmin = finite.min()
    xmax = finite.max()
    rng = xmax - xmin
    range_over_mean = float((rng / mean).item())
    range_abs = float(rng.item())
    # Gini（Lorenz）：非负序列上 0=完全均衡，越大越不均衡；存在负值时记 nan（与 MiB/latency 常见语义一致）
    if float(xmin.item()) < 0.0:
        gini = float("nan")
    elif float(sum_x.item()) <= 0.0:
        gini = 0.0
    else:
        xs, _ = torch.sort(finite)
        rank_idx = torch.arange(1, n + 1, dtype=torch.float64, device=xs.device)
        gini = float((2.0 * (rank_idx * xs).sum() / (n * sum_x) - (n + 1) / n).item())

    gini_s = f"{gini:.4f}" if math.isfinite(gini) else "nan"
    return (
        f"{name}: CV={cv:.4f}, max/mean={max_over_mean:.4f}, Jain={jain:.4f} (1=完全均衡), "
        f"Gini={gini_s} (0=完全均衡), (max-min)/mean={range_over_mean:.4f}, max-min={range_abs:.4f}, "
        f"n_ranks={n}"
    )


def load_samples(data_path: str) -> list[dict]:
    """读取 JSONL（每行一条）；若文件去掉空白后以 '[' 开头则按整文件 JSON 数组解析。"""
    with open(data_path, "r", encoding="utf-8") as f:
        head = f.read(8192)
        f.seek(0)
        if head.lstrip().startswith("["):
            samples = json.load(f)
            if not isinstance(samples, list):
                raise ValueError("JSON 根须为数组")
            return samples
        samples: list[dict] = []
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"第 {line_no} 行 JSON 解析失败: {e}") from e
            if not isinstance(rec, dict):
                raise ValueError(f"第 {line_no} 行须为 JSON 对象（字典）")
            samples.append(rec)
        return samples


def nvidia_smi_used_mib(gpu_index: int) -> int | None:
    """当前进程可见 GPU 的已用显存（MiB），与 nvidia-smi 一致。"""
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


def build_profile_specs(
    samples: list[dict],
    n_samples: int,
    bs: int,
    world_size: int,
    rank: int,
    max_batches: int,
    sample_offset: int = 20,
) -> list[tuple[int, list[str]]]:
    """与主循环相同的交错划分，只保留前 max_batches 个非空 batch。"""
    step = bs * world_size
    specs: list[tuple[int, list[str]]] = []
    for base in range(sample_offset, n_samples - step + 1, step):
        texts: list[str] = []
        for k in range(bs):
            idx = base + rank + k * world_size
            if idx >= n_samples:
                break
            rec = samples[idx]
            if not isinstance(rec, dict) or "input" not in rec:
                raise ValueError(f"样本 {idx} 缺少 input 字段")
            texts.append(rec["input"])
        if texts:
            specs.append((base, texts))
        if len(specs) >= max_batches:
            break
    return specs


def main() -> None:
    args = parse_args()
    if args.sample_offset < 0 or args.warmup_rounds < 0 or args.timed_rounds < 1:
        raise ValueError("Invalid sample offset or round count")
    is_dist, rank, world_size, local_rank = init_distributed()
    log(rank, f"dist={is_dist} rank={rank} world={world_size} local_rank={local_rank}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir, local_files_only=True, trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    log(rank, "loading model ...")
    torch_dtype = getattr(torch, args.dtype)
    config = protocol.model_config(args, Qwen3_5MoeConfig, world_size)
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model_dir,
        config=config,
        dtype=torch_dtype,
        torch_dtype=torch_dtype,
        device_map=None,
        attn_implementation=args.attn_implementation,
        local_files_only=True,
    )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    layout = protocol.check_layout(model, config, world_size)
    log(rank, f"expert placement: {layout}")
    log(rank, f"model ready on {device}")

    data_path = os.path.abspath(args.data_path)
    if not os.path.isfile(data_path):
        log(rank, f"数据文件不存在: {data_path}")
        sys.exit(1)

    log(rank, f"loading data: {data_path}")
    try:
        samples = load_samples(data_path)
    except ValueError as e:
        log(rank, str(e))
        sys.exit(1)
    except OSError as e:
        log(rank, f"读取数据失败: {e}")
        sys.exit(1)
    n_samples = len(samples)
    if n_samples == 0:
        log(rank, "数据为空")
        sys.exit(1)

    bs = max(1, args.batch_size)
    per_round_cap = max(1, args.profile_batches)
    if args.max_batches is not None:
        per_round_cap = min(per_round_cap, max(1, args.max_batches))

    try:
        specs = build_profile_specs(samples, n_samples, bs, world_size, rank, per_round_cap, args.sample_offset)
    except ValueError as e:
        log(rank, str(e))
        sys.exit(1)
    if not specs:
        log(rank, "profile 批列表为空（请检查 batch_size / 数据量）")
        sys.exit(1)

    if is_dist:
        dist.barrier()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    max_nsmi_mib = 0
    initial_nsmi_mib: int | None = None
    if torch.cuda.is_available():
        initial_nsmi_mib = nvidia_smi_used_mib(local_rank)
        if initial_nsmi_mib is not None:
            max_nsmi_mib = initial_nsmi_mib

    log(rank, f"timing_scope={args.timing_scope}")
    forward_times = []

    def forward_one(texts: list[str]) -> int:
        with torch.inference_mode():
            enc = tokenizer(
                texts,
                add_special_tokens=args.add_special_tokens,
                padding=True,
                padding_side="left",
                truncation=args.max_length is not None,
                max_length=args.max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            batch_tokens = int(attention_mask.sum().item())

            if args.timing_scope == "legacy":
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            else:
                forward_times.append(forward_seconds(model, args.timing_scope, input_ids, attention_mask))

            del enc, input_ids, attention_mask
        return batch_tokens

    def poll_nsmi() -> None:
        nonlocal max_nsmi_mib
        if not torch.cuda.is_available():
            return
        v = nvidia_smi_used_mib(local_rank)
        if v is not None:
            max_nsmi_mib = max(max_nsmi_mib, v)

    log(
        rank,
        f"profile: 每轮 {len(specs)} batches, warmup={args.warmup_rounds}, timed={args.timed_rounds}",
    )

    n_batches_profile = 0
    last_cleanup_batches = 0
    last_cleanup_time = 0.0

    def maybe_cleanup() -> None:
        nonlocal last_cleanup_batches, last_cleanup_time
        do_cleanup = False
        if args.cleanup_every_batches and (
            n_batches_profile - last_cleanup_batches
        ) >= args.cleanup_every_batches:
            do_cleanup = True
        if args.cleanup_every_secs:
            t = time.time()
            if last_cleanup_time == 0.0:
                last_cleanup_time = t
            elif (t - last_cleanup_time) >= args.cleanup_every_secs:
                do_cleanup = True
                last_cleanup_time = t
        if do_cleanup:
            last_cleanup_batches = n_batches_profile
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    for w in range(args.warmup_rounds):
        log(rank, f"warmup round {w + 1}/{args.warmup_rounds}")
        for base, texts in specs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _ = forward_one(texts)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            poll_nsmi()
            n_batches_profile += 1
            maybe_cleanup()

    if is_dist:
        dist.barrier()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        max_nsmi_mib = 0
    round_times: list[float] = []
    for t in range(args.timed_rounds):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        forward_times.clear()
        t0 = time.perf_counter()
        for base, texts in specs:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            _ = forward_one(texts)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            poll_nsmi()
            n_batches_profile += 1
            maybe_cleanup()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        dt = t1 - t0 if args.timing_scope == "legacy" else sum(forward_times)
        round_times.append(dt)
        log(rank, f"timed round {t + 1}/{args.timed_rounds} scope={args.timing_scope} elapsed_s={dt:.4f}")

    if is_dist:
        dist.barrier()

    avg_s = sum(round_times) / len(round_times) if round_times else 0.0
    if not torch.cuda.is_available():
        ini_s = max_s = "N/A"
        ini_f = float("nan")
        max_f = float("nan")
    else:
        ini_s = f"{initial_nsmi_mib} MiB" if initial_nsmi_mib is not None else "N/A"
        max_s = f"{max_nsmi_mib} MiB" if max_nsmi_mib > 0 else "N/A"
        ini_f = float(initial_nsmi_mib) if initial_nsmi_mib is not None else float("nan")
        max_f = float(max_nsmi_mib) if max_nsmi_mib > 0 else float("nan")
    log(
        rank,
        "profile 汇总(本 rank): "
        f"end2end 平均每轮 latency={avg_s:.4f}s, "
        f"nvidia-smi 起始显存={ini_s}, 过程峰值={max_s}, "
        f"timed 轮次={args.timed_rounds}, 单轮 forward 步数={len(specs)}",
    )

    # 跨 rank：各 rank 的 timed 平均 wall 时间、nvidia-smi 起始/峰值显存 的算术平均与范围
    vec = torch.tensor([avg_s, ini_f, max_f], dtype=torch.float64)
    if torch.cuda.is_available():
        vec = vec.to(device)
    if is_dist and dist.is_initialized() and world_size > 1:
        gathered = [torch.empty_like(vec) for _ in range(world_size)]
        dist.all_gather(gathered, vec)
        if rank == 0:
            mat = torch.stack([x.detach().float().cpu() for x in gathered])
            lat = mat[:, 0]
            ini_col = mat[:, 1]
            max_col = mat[:, 2]
            lat_mean = float(lat.mean().item())
            lat_min = float(lat.min().item())
            lat_max = float(lat.max().item())
            ini_s3 = _finite_mean_min_max(ini_col)
            mx_s3 = _finite_mean_min_max(max_col)
            if ini_s3 is not None:
                ini_mean, ini_min, ini_max = ini_s3
            else:
                ini_mean = ini_min = ini_max = float("nan")
            if mx_s3 is not None:
                max_mean, mx_min, mx_max = mx_s3
            else:
                max_mean = mx_min = mx_max = float("nan")
            log(
                0,
                "profile 汇总(跨 rank 平均每个 rank): "
                f"round_latency_mean={lat_mean:.4f}s [min={lat_min:.4f}, max={lat_max:.4f}], "
                f"nvidia-smi_mem_init_mean_MiB={ini_mean:.1f} [min={ini_min:.1f}, max={ini_max:.1f}], "
                f"nvidia-smi_mem_peak_mean_MiB={max_mean:.1f} [min={mx_min:.1f}, max={mx_max:.1f}]",
            )
            lat_line = _distribution_balance_line("latency_balance(s)", lat)
            if lat_line is not None:
                log(0, f"profile 分布均衡度: {lat_line}")
            peak_line = _distribution_balance_line("mem_peak_balance(MiB)", max_col)
            if peak_line is not None:
                log(0, f"profile 分布均衡度: {peak_line}")
    elif rank == 0:
        log(
            0,
            "profile 汇总(单进程，等同跨 rank 均值): "
            f"round_latency_mean={avg_s:.4f}s, "
            f"nvidia-smi_mem_init_mean_MiB={ini_f:.1f}, nvidia-smi_mem_peak_mean_MiB={max_f:.1f}",
        )
        log(
            0,
            "profile 分布均衡度: 单进程仅 1 个 rank，不计算 "
            "CV / max/mean / Jain / Gini / (max-min)/mean / max-min（需至少 2 个 rank）",
        )

    protocol.report(args, layout, round_times, max_nsmi_mib, task="prefill",
                    data_path=data_path, sample_offset=args.sample_offset,
                    timing_scope=args.timing_scope, forwards_per_round=len(specs),
                    warmup_rounds=args.warmup_rounds, timed_rounds=args.timed_rounds)
    if args.dispatch_profile:
        protocol.profile_dispatch(model, forward_one, specs, args.report, world_size)
    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
