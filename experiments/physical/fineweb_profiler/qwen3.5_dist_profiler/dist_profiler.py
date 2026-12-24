#!/usr/bin/env python3

import argparse
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoTokenizer

from qwen35_moe_dist.modeling_qwen3_5_moe import Qwen3_5MoeForConditionalGeneration

DEFAULT_MODEL_DIR = "models/Qwen3.5-397B-A17B"
DEFAULT_DATA_DIR = "data/fineweb-edu-100b-shuffle"


class _AttentionMaskMmapAppender:

    __slots__ = ("ncols", "max_rows", "_row_next", "path", "meta_path")

    def __init__(
        self,
        root_model_dir: str,
        rank_index: int,
        ncols: int,
        max_rows: int | None,
    ) -> None:
        if max_rows is not None and max_rows < 1:
            raise ValueError("attention-mask-mmap-max-rows 若为设置则必须 >= 1")
        if ncols < 1:
            raise ValueError("固定列宽 ncols 必须 >= 1（请设置 --max-length）")
        self.ncols = ncols
        self.max_rows = max_rows
        self._row_next = 0
        out_dir = os.path.join(
            os.path.abspath(root_model_dir),
            "fineweb_edu_attention_mask",
            f"rank_{rank_index}",
        )
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "attention_masks.mmap")
        self.meta_path = os.path.join(out_dir, "attention_masks_meta.json")
        for p in (self.path, self.meta_path):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError as e:
                raise RuntimeError(f"无法删除旧输出文件以便从头写入: {p}") from e

    def append(self, attn_mask_cpu_01: torch.Tensor) -> None:
        arr = attn_mask_cpu_01.detach().cpu().numpy().astype(np.bool_, copy=False)
        if arr.ndim != 2:
            raise ValueError(f"attention_mask 期望 2D，得到 shape={arr.shape}")
        bs, L = arr.shape
        if L > self.ncols:
            arr = arr[:, -self.ncols :]
        elif L < self.ncols:
            pad_w = self.ncols - L
            arr = np.concatenate(
                [np.zeros((bs, pad_w), dtype=np.bool_), arr], axis=1
            )

        payload = np.ascontiguousarray(arr)

        row_bytes = self.ncols * int(np.dtype(np.bool_).itemsize)
        new_total = self._row_next + bs
        if self.max_rows is not None and new_total > self.max_rows:
            raise RuntimeError(
                f"attention_mask memmap 将超过行数上限: 需要累计 {new_total} 行，"
                f"上限 {self.max_rows}（可用 --attention-mask-mmap-max-rows 调整）"
            )

        if not os.path.isfile(self.path):
            mm = np.memmap(
                self.path, dtype=np.bool_, mode="w+", shape=(bs, self.ncols)
            )
            mm[:] = payload
            mm.flush()
            del mm
            self._row_next = new_total
            return

        file_size = os.path.getsize(self.path)
        n_old_rows, rem = divmod(file_size, row_bytes)
        if rem != 0:
            raise ValueError(
                f"attention_mask mmap {self.path} 大小 {file_size} 不能被 "
                f"每行字节数 row_bytes={row_bytes}（ncols={self.ncols}）整除；"
                "若改过 --max-length 请删掉旧 mmap 后再跑。"
            )
        if n_old_rows != self._row_next:
            raise ValueError(
                f"mmap 行数记账异常: 盘上 {n_old_rows} 行，内存 _row_next={self._row_next}。"
                "请勿多进程同时写同一 mmap。"
            )

        new_rows = n_old_rows + bs
        with open(self.path, "r+b") as f:
            f.truncate(new_rows * row_bytes)
        mm = np.memmap(
            self.path, dtype=np.bool_, mode="r+", shape=(new_rows, self.ncols)
        )
        mm[n_old_rows:] = payload
        mm.flush()
        del mm
        self._row_next = new_total

    def finalize(self) -> None:
        nrows = self._row_next
        nbytes = int(os.path.getsize(self.path)) if os.path.isfile(self.path) else 0
        meta = {
            "dtype": "bool",
            "shape": [nrows, self.ncols],
            "path": os.path.basename(self.path),
            "file_size_bytes": nbytes,
        }
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


def _build_packed(
    batch_input_ids: list[list[int]], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    flat: list[int] = []
    pos: list[int] = []
    for ids in batch_input_ids:
        L = len(ids)
        flat.extend(ids)
        pos.extend(range(L))
    input_ids = torch.tensor([flat], dtype=torch.long, device=device)
    position_ids = torch.tensor([pos], dtype=torch.long, device=device)
    return input_ids, position_ids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                   help="含 shard_*.parquet 的目录")
    p.add_argument("--batch-size", type=int, default=16,
                   help="每个 rank 每步处理的文档条数；packed 模式下会拼成 1 条长序列")
    p.add_argument(
        "--varlen-mode",
        choices=("padding", "packed"),
        default="padding",
        help="padding=左填充+attention_mask（便于 prefill 后接 batched decode 对齐末尾）。packed=拼接长序列，"
             "对 GatedDeltaNet/FLA 风险高，且必须同时传 --max-length",
    )
    p.add_argument(
        "--max-length",
        type=int,
        default=1024,
        dest="max_length",
        metavar="N",
        help="单条序列截断长度；默认 4096。padding 下为每条上限；packed 下每条截断后再拼接，"
             "总长约 batch_size×N，过大仍可能触发 FLA/linear_attn 问题，需减小 --batch-size 或改用 padding",
    )
    p.add_argument(
        "--add-special-tokens",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="分词时是否加 special tokens",
    )
    p.add_argument("--max-batches", type=int, default=None,
                   help="最多处理多少个 batch（调试用）")
    p.add_argument("--cleanup-every-batches", type=int, default=4,
                   help="每隔 N 个 batch 做一次显存/对象清理（0=关闭；建议 50/100 起）")
    p.add_argument("--cleanup-every-secs", type=float, default=0.0,
                   help="每隔 N 秒做一次显存/对象清理（0=关闭；建议 30/60 起）")
    p.add_argument("--skip-lm-head", action=argparse.BooleanOptionalAction, default=True,
                   help="仅跑 language_model 主干，不算 lm_head logits")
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


def main() -> None:
    args = parse_args()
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
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        args.model_dir,
        torch_dtype=torch_dtype,
        device_map=None,
        attn_implementation=args.attn_implementation,
        local_files_only=True,
    )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    log(rank, f"model ready on {device}")

    lm = model.model.language_model if args.skip_lm_head else None
    log(rank, f"varlen_mode={args.varlen_mode} max_length={args.max_length}")

    pattern = os.path.join(os.path.abspath(args.data_dir), "shard_*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        log(rank, f"未找到 parquet: {pattern}")
        sys.exit(1)

    if is_dist:
        dist.barrier()

    pbar = tqdm(unit="batch", desc="prefill", total=args.max_batches) if rank == 0 else None

    bs = max(1, args.batch_size)
    if args.varlen_mode == "packed" and args.max_length is not None:
        est_packed = bs * args.max_length
        if est_packed > 65536:
            log(
                rank,
                f"警告：packed 下单条 forward 总长约 ≤{est_packed} tokens（≈batch_size×max_length={bs}×{args.max_length}），"
                "易触发 GatedDeltaNet(FLA) 非法访存；建议减小 --batch-size、降低 --max-length，或改用 --varlen-mode padding。",
            )
    total_docs = 0
    total_tokens = 0
    n_batches = 0
    last_cleanup_batches = 0
    last_cleanup_time = 0.0

    mask_appender: _AttentionMaskMmapAppender | None = None
    if args.varlen_mode == "padding" and args.max_length is not None:
        mask_appender = _AttentionMaskMmapAppender(
            args.model_dir,
            rank,
            int(args.max_length),
            args.attention_mask_mmap_max_rows,
        )
        cap_msg = (
            f"max_rows={args.attention_mask_mmap_max_rows}"
            if args.attention_mask_mmap_max_rows is not None
            else "无行数上限"
        )
        log(
            rank,
            f"attention_mask mmap（MoE 式增长）: {mask_appender.path} "
            f"ncols={args.max_length} bool, {cap_msg}",
        )
    elif args.varlen_mode == "padding" and args.max_length is None:
        log(
            rank,
            "未设置 --max-length，无法固定列宽做 memmap 累积，已跳过 attention_mask 落盘",
        )

    for path in files:
        pf = pq.ParquetFile(path)
        for record_batch in pf.iter_batches(batch_size=bs * world_size, columns=["text"]):
            texts_all = record_batch.column(0).to_pylist()
            if not texts_all:
                continue

            start = rank * bs
            end = start + bs
            texts = texts_all[start:end]
            if not texts:
                continue

            with torch.inference_mode():
                if args.varlen_mode == "packed":
                    enc = tokenizer(
                        texts,
                        add_special_tokens=args.add_special_tokens,
                        padding=False,
                        truncation=args.max_length is not None,
                        max_length=args.max_length,
                    )
                    batch_ids: list[list[int]] = enc["input_ids"]
                    batch_tokens = sum(len(x) for x in batch_ids)
                    total_docs += len(batch_ids)
                    total_tokens += batch_tokens
                    input_ids, position_ids = _build_packed(batch_ids, device)
                    if lm is not None:
                        lm(
                            input_ids=input_ids,
                            attention_mask=None,
                            position_ids=position_ids,
                            use_cache=False,
                        )
                    else:
                        model(
                            input_ids=input_ids,
                            attention_mask=None,
                            position_ids=position_ids,
                            use_cache=False,
                            pixel_values=None,
                        )
                    del enc, batch_ids, input_ids, position_ids
                else:
                    enc = tokenizer(
                        texts,
                        add_special_tokens=args.add_special_tokens,
                        padding=True,
                        padding_side="left",
                        truncation=args.max_length is not None,
                        max_length=args.max_length,
                        return_tensors="pt",
                    )
                    if mask_appender is not None:
                        mask_appender.append(enc["attention_mask"])
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc["attention_mask"].to(device)
                    batch_tokens = int(attention_mask.sum().item())
                    total_docs += enc["input_ids"].shape[0]
                    total_tokens += batch_tokens

                    # if local_rank == 0:
                    #     print(f"input_ids.shape: {input_ids.shape}") # [bs, seq_len]
                    #     print(f"attention_mask.shape: {attention_mask.shape}") # [bs, seq_len]
                    #     print(attention_mask[0]) # 0,0,0, ..., 1,1,1

                    if lm is not None:
                        lm(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            position_ids=None,
                            use_cache=False,
                        )
                    else:
                        model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                            pixel_values=None,
                        )
                    del enc, input_ids, attention_mask

            n_batches += 1
            if pbar is not None:
                pbar.set_postfix(
                    docs=total_docs,
                    tokens=total_tokens,
                    last_tok=batch_tokens,
                    shard=os.path.basename(path),
                    refresh=False,
                )
                pbar.update(1)
            if n_batches % 10 == 0 or n_batches == 1:
                if args.varlen_mode == "packed":
                    shape_info = f"packed_len≈batch_tokens docs={len(texts)}"
                else:
                    mx = args.max_length
                    shape_info = (
                        f"shape=[{bs},{mx}]" if mx is not None else f"shape=[{bs},var]"
                    )
                log(rank, f"batch {n_batches}: real_tokens={batch_tokens} "
                          f"{shape_info} "
                          f"total_tokens={total_tokens} shard={os.path.basename(path)}")

            # 显存堆积多为 CUDA caching allocator；定期 Python gc + empty_cache。
            do_cleanup = False
            if args.cleanup_every_batches and (
                n_batches - last_cleanup_batches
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
                last_cleanup_batches = n_batches
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            if args.max_batches is not None and n_batches >= args.max_batches:
                break

        if args.max_batches is not None and n_batches >= args.max_batches:
            break

    if is_dist:
        dist.barrier()

    if pbar is not None:
        pbar.close()

    if mask_appender is not None:
        mask_appender.finalize()
        log(rank, f"attention_mask mmap 已写入 {mask_appender.meta_path}（有效行数见 meta）")

    log(rank, f"done: batches={n_batches} documents={total_docs} total_tokens={total_tokens}")

    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
