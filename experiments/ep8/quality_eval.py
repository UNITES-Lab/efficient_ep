import torch, torch.distributed as dist, pathlib, json, os, argparse, zipfile, numpy as np, time, re, hashlib
from transformers import AutoTokenizer
from model_utils import R, load_model

p = argparse.ArgumentParser()
p.add_argument("--layout", default="identity")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--step", type=int, default=500)
p.add_argument("--max-questions", type=int, default=500)
p.add_argument("--max-new-tokens", type=int, default=2048)
p.add_argument("--eval-batch", type=int, default=4)
p.add_argument("--phase", default="main")
a = p.parse_args()
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
dist.init_process_group("nccl", device_id=dev)
model = load_model(a.layout, backend="native_train" if a.layout == "identity" else "hexa")
if a.step:
    folder = R / "raw/sft/main" / f"{a.layout}_s{a.seed}" / f"checkpoint_{a.step:04d}"
    params = dict(model.named_parameters())
    for source_rank in [rank] if rank == 0 else [0, rank]:
        meta = json.loads((folder / f"rank{source_rank}_manifest.json").read_text())
        with zipfile.ZipFile(folder / f"rank{source_rank}_weights_xor.zip") as z:
            for file, info in meta["parameters"].items():
                if source_rank != rank and ".mlp.experts." in info["name"]:
                    continue
                delta = np.load(z.open(file), allow_pickle=False)
                if info.get("encoding") == "uint16_xor_byte_planes":
                    delta = (
                        delta[0].astype(np.uint16) | (delta[1].astype(np.uint16) << 8)
                    ).reshape(info["shape"])
                param = params[info["name"]]
                base = param.detach().cpu().view(torch.int16).numpy().view(np.uint16)
                new = np.bitwise_xor(base, delta).view(np.int16)
                if info.get("reconstructed_sha256"):
                    assert hashlib.sha256(new.tobytes()).hexdigest() == info["reconstructed_sha256"]
                with torch.no_grad():
                    param.copy_(torch.from_numpy(new).view(torch.bfloat16).to(dev))
    model.eval()
    print("Reconstructed checkpoint", rank, a.step, flush=True)
mp = pathlib.Path(os.environ.get("HEXA_MODEL_PATH", str(R.parent / "models/Qwen3.5-35B-A3B")))
tok = AutoTokenizer.from_pretrained(str(mp))
eos_ids = set(json.loads((mp / "generation_config.json").read_text())["eos_token_id"])
data = [json.loads(s) for s in (R / "data/MATH-500/test.jsonl").read_text().splitlines()][
    : a.max_questions
]
dest = (
    R
    / "raw/quality"
    / a.phase
    / f"{a.layout}_s{a.seed}_step{a.step}_n{a.max_questions}_max{a.max_new_tokens}"
)
dest.mkdir(parents=True, exist_ok=True)
config = {
    **vars(a),
    "dataset": "HuggingFaceH4/MATH-500",
    "dataset_revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    "model_revision": "59d61f3ce65a6d9863b86d2e96597125219dc754",
    "decoding": "greedy, temperature disabled, use_cache=True, EOS token stop, all ranks synchronized until all finish",
    "thinking": False,
    "template": "official apply_chat_template add_generation_prompt=True enable_thinking=False",
    "prompt": "Solve the following math problem. Give your final answer in \\boxed{...}.\n\n{problem}",
    "answer_parser": "last balanced \\boxed{...}, fallback last Final answer:/Answer: line; normalize whitespace and common LaTeX delimiters; exact string match only, no symbolic equivalence claim",
    "padding": "left padding; explicit cumulative position_ids; finished ranks stay in collectives with masked filler tokens",
    "eos_token_ids": sorted(eos_ids),
    "template_sha256": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
}
(dest / f"config_rank{rank}.json").write_text(json.dumps(config, indent=2))


def answer(text):
    start = text.rfind("\\boxed{")
    if start >= 0:
        i = start + 7
        depth = 1
        j = i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[i:j]
            j += 1
    match = re.findall(r"(?:Final answer|Answer)\s*:\s*([^\n]+)", text, re.I)
    return match[-1] if match else ""


def norm(text):
    return (
        re.sub(r"\s+", "", str(text))
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\dfrac", "\\frac")
        .strip("$")
    )


results = []
t = time.perf_counter()
B = a.eval_batch
for batch in range((len(data) + 8 * B - 1) // (8 * B)):
    items = [
        data[batch * 8 * B + rank * B + j] if batch * 8 * B + rank * B + j < len(data) else None
        for j in range(B)
    ]
    prompts = []
    for item in items:
        if item:
            prompt = config["prompt"].replace("{problem}", item["problem"])
            ids = tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
        else:
            ids = [tok.pad_token_id]
        prompts.append(ids)
    length = torch.tensor(max(map(len, prompts)), device=dev)
    dist.all_reduce(length, op=dist.ReduceOp.MAX)
    N = int(length)
    x = torch.full((B, N), tok.pad_token_id, device=dev, dtype=torch.long)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for j, ids in enumerate(prompts):
        x[j, -len(ids) :] = torch.tensor(ids, device=dev)
        mask[j, -len(ids) :] = True
    positions = (mask.long().cumsum(-1) - 1).clamp(min=0)
    generated = [[] for _ in items]
    finished = [item is None for item in items]
    cache = None
    with torch.no_grad():
        for step in range(a.max_new_tokens):
            out = model.model(
                input_ids=x,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
            )
            cache = out.past_key_values
            next_ids = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1).cpu().tolist()
            for j, tid in enumerate(next_ids):
                if not finished[j]:
                    generated[j].append(tid)
                    finished[j] = tid in eos_ids
            alive = torch.tensor(int(not all(finished)), device=dev)
            dist.all_reduce(alive, op=dist.ReduceOp.MAX)
            if rank == 0 and (step + 1) % 128 == 0:
                print(
                    "quality_decode",
                    {
                        "batch": batch,
                        "generated_steps": step + 1,
                        "rank0_finished": sum(finished),
                        "rank0_batch_slots": len(items),
                        "elapsed_seconds": time.perf_counter() - t,
                    },
                    flush=True,
                )
            if not int(alive):
                break
            x = torch.tensor(
                [[tid if not finished[j] else tok.pad_token_id] for j, tid in enumerate(next_ids)],
                device=dev,
            )
            mask = torch.cat([mask, torch.tensor([[not done] for done in finished], device=dev)], 1)
            positions = (mask.long().cumsum(-1) - 1).clamp(min=0)[:, -1:]
    for j, item in enumerate(items):
        if item:
            qi = batch * 8 * B + rank * B + j
            output = tok.decode(generated[j], skip_special_tokens=True)
            parsed = answer(output)
            row = {
                "question_index": qi,
                "unique_id": item.get("unique_id", str(qi)),
                "problem": item["problem"],
                "gold": item["answer"],
                "output": output,
                "parsed_answer": parsed,
                "normalized_parsed": norm(parsed),
                "normalized_gold": norm(item["answer"]),
                "exact_match": bool(parsed) and norm(parsed) == norm(item["answer"]),
                "generated_tokens": len(generated[j]),
                "truncated": len(generated[j]) == a.max_new_tokens and not finished[j],
                "eos_stop": finished[j],
                "seed": a.seed,
                "layout": a.layout,
                "step": a.step,
            }
            results.append(row)
    (dest / f"predictions_rank{rank}.json").write_text(json.dumps(results, indent=2))
    if rank == 0:
        print("quality_batch", batch, "elapsed", time.perf_counter() - t, flush=True)
(D := dest / f"complete_rank{rank}.json").write_text(
    json.dumps({"status": "passed", "questions": len(results), "seconds": time.perf_counter() - t})
)
dist.destroy_process_group()
