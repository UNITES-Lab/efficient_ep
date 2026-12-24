import os
import json
import warnings
import torch
import numpy as np

from hexa_moe import build_vector, build_graph

base_dir = \
    'models/OLMoE-1B-7B-0924-Instruct'
base_save_dir = os.path.join(os.environ.get("HEXA_PROFILE_ROOT", "data"), "vec_graph")

os.makedirs(base_save_dir, exist_ok=True)

mask_subfolder_name = 'fineweb_edu_attention_mask'
topk_subfolder_name = 'fineweb-edu'

num_ranks = 8
num_routed_experts = 64
layer_idx_list = np.arange(0, 16).tolist()
top_k = 8
attention_mask_ncols = 1024

def selected_experts_mmap_dtype(num_experts: int) -> np.dtype:
    if num_experts <= 256:
        return np.dtype(np.uint8)
    if num_experts <= 65536:
        return np.dtype(np.uint16)
    raise ValueError(
        "MoE mmap 仅支持 num_experts<=65536；"
        f"got num_experts={num_experts}"
    )


def open_attention_mask_mmap(
    mask_path: str,
    *,
    ncols: int | None = None,
) -> np.memmap:
    dtype = np.bool_
    el_size = int(np.dtype(dtype).itemsize)
    meta_path = os.path.join(os.path.dirname(mask_path), 'attention_masks_meta.json')

    if os.path.isfile(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        nrows, ncols_meta = int(meta['shape'][0]), int(meta['shape'][1])
        if meta.get('dtype') not in (None, 'bool'):
            raise ValueError(f"不支持的 attention_mask mmap dtype: {meta.get('dtype')}")
        if ncols is not None and ncols != ncols_meta:
            raise ValueError(
                f"传入 ncols={ncols} 与 meta 中的 {ncols_meta} 不一致，请只传一个或删掉 meta。"
            )
        return np.memmap(mask_path, dtype=dtype, mode='r', shape=(nrows, ncols_meta))

    effective_ncols = ncols if ncols is not None else attention_mask_ncols
    if effective_ncols is None or effective_ncols < 1:
        raise ValueError(
            "未找到 attention_masks_meta.json，且未设置列宽。\n"
            "请设置 read_mmap.attention_mask_ncols（或传给 open_attention_mask_mmap(ncols=...)，"
            "数值须与生成 mmap 时 dist_profiler 的 --max-length 相同。"
        )

    file_size = os.path.getsize(mask_path)
    row_bytes = effective_ncols * el_size
    nrows, rem = divmod(file_size, row_bytes)
    if rem != 0:
        raise ValueError(
            f"{mask_path} 大小 {file_size} 无法整除 row_bytes={row_bytes} "
            f"(ncols={effective_ncols}, dtype=bool)。请确认 --max-length 是否写对。"
        )
    return np.memmap(mask_path, dtype=dtype, mode='r', shape=(nrows, effective_ncols))


def open_selected_experts_mmap(path: str, top_k: int, num_experts: int) -> np.memmap:
    mmap_dtype = selected_experts_mmap_dtype(num_experts)
    row_bytes = top_k * int(mmap_dtype.itemsize)
    file_size = os.path.getsize(path)
    n_rows, rem = divmod(file_size, row_bytes)
    if rem != 0:
        raise ValueError(
            f"{path} 大小 {file_size} 不能被 row_bytes={row_bytes} "
            f"(top_k={top_k}, dtype={mmap_dtype}) 整除。"
        )
    return np.memmap(path, dtype=mmap_dtype, mode='r', shape=(n_rows, top_k))


def filter_topk_rows_by_mask(
    topk: np.ndarray,
    mask_2d: np.ndarray,
    *,
    align_if_mismatch: bool = True,
) -> np.ndarray:
    """
    与 dist_profiler padding 模式一致：mask 为 (累计样本数, ncols)，模型 topk 行为
    (bs * ncols,) 顺序（与 hidden_states.view(-1, H) 一致）。展平 mask 后按 True 取行。

    若 mask 与 topk 总 token 数不一致（常见：mask 多写了若干 batch 行，或某层 topk 未跑满），
    在 align_if_mismatch=True 时截断到二者较短长度再过滤，并发出警告。
    """
    if mask_2d.ndim != 2:
        raise ValueError(f"mask 期望 2D，得到 shape={mask_2d.shape}")
    flat = np.asarray(mask_2d, dtype=np.bool_).reshape(-1)
    n_tok = int(topk.shape[0])
    n_mask = int(flat.shape[0])
    if n_mask != n_tok:
        if not align_if_mismatch:
            raise ValueError(
                f"mask 展平长度 {n_mask} 与 topk 行数 {n_tok} 不一致。"
                "请确认与生成时相同的 --max-length / rank / 数据顺序；"
                "或设 filter_topk_rows_by_mask(..., align_if_mismatch=True)（默认已开启对齐）。"
            )
        n_common = min(n_mask, n_tok)
        warnings.warn(
            f"mask 与 topk 长度不一致（mask={n_mask}, topk={n_tok}），"
            f"已截断到前 {n_common} 个位置再按 mask 过滤；请核对是否应重新对齐生成流程。",
            UserWarning,
            stacklevel=2,
        )
        flat = flat[:n_common]
        topk = np.asarray(topk)[:n_common]
    return np.asarray(topk)[flat]


for layer_idx in layer_idx_list:
    topk_valid_per_rank: list[np.ndarray] = []
    for local_rank in range(num_ranks):
        mask_path = os.path.join(base_dir, mask_subfolder_name, f'rank_{local_rank}', 'attention_masks.mmap')
        topk_path = os.path.join(base_dir, topk_subfolder_name, f'rank_{local_rank}', f'layer_{layer_idx:03d}_selected_experts.mmap')

        mask_2d = open_attention_mask_mmap(mask_path, ncols=attention_mask_ncols)
        topk = open_selected_experts_mmap(topk_path, top_k, num_routed_experts)
        topk_valid = filter_topk_rows_by_mask(topk, mask_2d)
        topk_valid_per_rank.append(topk_valid)

    topk_all_ranks = torch.from_numpy(np.concatenate(topk_valid_per_rank, axis=0))
    print(
        f"layer_{layer_idx:03d}: "
        f"per_rank_valid_rows={[x.shape[0] for x in topk_valid_per_rank]}, "
        f"concat shape={topk_all_ranks.shape}, dtype={topk_all_ranks.dtype}"
    )

    # Move to GPU
    topk_all_ranks_cuda = topk_all_ranks.to('cuda:0')

    # 1. Vector Construction: Compute the Activation Frequency from sampled data
    print("\nBuilding vector from sampled tokens...")
    vec = build_vector(topk_all_ranks_cuda, num_routed_experts)

    # 2. Graph Construction: Compute the Co-Activation Frequency from sampled data
    print("Building graph from sampled tokens...")
    graph = build_graph(topk_all_ranks_cuda, num_routed_experts).to(torch.int64)

    print(vec.shape)
    print(vec.min())
    print(vec.max())

    print()
    print(graph.shape)
    print(graph.min())
    print(graph.max())

    print()

    # Normalize vec and graph for visualization (values between 0 and 1)
    if vec.sum() == 0:
        raise ValueError("Calibration contains no valid assignments")
    vec_normalized = vec / vec.sum()
    graph_normalized = (graph / graph.sum(dim=1, keepdim=True).clamp_min(1)).to(torch.float64)

    print("Normalized vec stats:")
    print(f"  Min: {vec_normalized.min().item():.6f}")
    print(f"  Max: {vec_normalized.max().item():.6f}")
    print(f"  Sum: {vec_normalized.sum().item():.6f}")

    print("\nNormalized graph stats:")
    print(f"  Min: {graph_normalized.min().item():.6f}")
    print(f"  Max: {graph_normalized.max().item():.6f}")

    vec_normalized = vec_normalized.cpu().numpy()
    graph_normalized = graph_normalized.cpu().numpy()

    print(vec_normalized.shape) # (64,)
    print(graph_normalized.shape) # (64, 64)

    data = {
        "vec": vec_normalized.tolist(),
        "graph": graph_normalized.tolist()
    }

    out_path = os.path.join(base_save_dir, f"layer_{layer_idx:03d}.json")
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(data, f, indent=4)