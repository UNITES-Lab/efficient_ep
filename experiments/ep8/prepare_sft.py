import os
import pathlib, json, hashlib, pyarrow.parquet as pq, sys
from transformers import AutoTokenizer

R = pathlib.Path(__file__).resolve().parent
tok = AutoTokenizer.from_pretrained(os.environ["HEXA_MODEL_PATH"])
sys.path.insert(0, str(R.parent / "physical/training_runner_hexa/qwen3.5_dist_trainer"))
from math_trainer import _encode_sft_ids

normalize = lambda s: " ".join(str(s).split())
math500 = {
    normalize(json.loads(s)["problem"])
    for s in (R / "data/MATH-500/test.jsonl").read_text().splitlines()
}
out = []
excluded = 0
p = R / "data/AI-MO__NuminaMath-1.5/data/train-00000-of-00003.parquet"
for batch in pq.ParquetFile(p).iter_batches(batch_size=128):
    for i, item in enumerate(batch.to_pylist()):
        if normalize(item["problem"]) in math500:
            excluded += 1
            continue
        if not item["problem_is_valid"] or not item["solution_is_valid"]:
            continue
        prompt = "### Problem\n" + str(item["problem"]).strip() + "\n\n### Solution\n"
        ids, plen = _encode_sft_ids(
            tok, prompt, str(item["solution"]).strip(), max_length=2048, add_special_tokens=True
        )
        if len(ids) <= plen + 1:
            continue
        sid = hashlib.sha256(normalize(item["problem"]).encode()).hexdigest()
        if any(x["id"] == sid for x in out):
            continue
        out.append(
            {
                "id": sid,
                "input_ids": ids,
                "prompt_length": plen,
                "source": item["source"],
                "split": "probe" if int(sid[:8], 16) % 11 == 0 else "train",
            }
        )
        if (
            sum(x["split"] == "train" for x in out) >= 5000
            and sum(x["split"] == "probe" for x in out) >= 512
        ):
            break
    if (
        sum(x["split"] == "train" for x in out) >= 5000
        and sum(x["split"] == "probe" for x in out) >= 512
    ):
        break
p = R / "data/numina_sft.jsonl"
p.write_text("".join(json.dumps(x) + "\n" for x in out))
m = {
    "dataset": "AI-MO/NuminaMath-1.5",
    "revision": "1b05109f9e5c1ad06c0663519502416c30b300f8",
    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    "records": len(out),
    "train_records": sum(x["split"] == "train" for x in out),
    "probe_records": sum(x["split"] == "probe" for x in out),
    "max_length": 2048,
    "recipe": "repository math_trainer prompt and answer-only labels, special-token handling; frozen router only; full remaining text parameters",
    "math500_exact_problem_matches_excluded": excluded,
    "leakage_limit": "Exact normalized problem matches removed; broader semantic/pretraining contamination not assessed",
    "pad_id": tok.pad_token_id,
    "eos_id": tok.eos_token_id,
    "seed_order": "precommitted permutations of training pool seeds 0,1,2, take 4000 documents; no repetition within 500 steps",
}
(R / "data/numina_sft_manifest.json").write_text(json.dumps(m, indent=2))
print(m, flush=True)
