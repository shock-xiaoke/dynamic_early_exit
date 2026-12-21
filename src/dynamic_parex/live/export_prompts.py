"""Export live-serving JSONL prompts from existing server cell `plan.json` files (read-only).

Supports:
  1. Single-cell export (`--plan /path/to/cell/plan.json`) for MMLU-Pro, MATH-500, or GSM8K;
  2. Multi-stage cross-domain shift export (`--plans plan_gsm8k plan_math plan_mmlu --stage-limit 60`)
     for live non-stationary domain-shift serving on a single RTX 4090.

When `<cell>/store/private/gold_block<block>.jsonl.gz` exists, writes a SEPARATE offline private gold
sidecar (`<out_stem>_private_gold.json`) consumed ONLY by `dynamic_parex.live.grade_live` after serving
completes. The live runner (`vllm_runner.py`) never loads or sees gold labels.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ..store_adapter import deterministic_question_order, rotate_budgets

_OPT_LINE_RE = re.compile(r"^\s*([A-J])\s*[\)\.\:]", re.M)


def _infer_option_letters(messages: List[dict], answer_format: str) -> List[str]:
    if (answer_format or "").lower() != "mc":
        return []
    text = "\n".join(str(m.get("content", "")) for m in messages)
    found = sorted(set(_OPT_LINE_RE.findall(text)))
    return found if found else list("ABCDEFGHIJ")


def _load_private_gold_map(cell_dir: Path, block: int) -> Dict[str, Dict[str, int]]:
    gf = cell_dir / "store" / "private" / f"gold_block{int(block)}.jsonl.gz"
    if not gf.is_file():
        return {}
    out: Dict[str, Dict[str, int]] = {}
    with gzip.open(gf, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[str(rec["qid"])] = {str(k): int(v) for k, v in rec.get("gold", {}).items()}
    return out


def _render_job_records(
    plan_path: Path,
    tok,
    model_id: str,
    block: int,
    limit: int,
    order_seed: int = 0,
    rotation: int = 0,
    max_budget: Optional[int] = None,
    enable_thinking: bool = True,
    regime_label: Optional[str] = None,
) -> Tuple[List[dict], Dict[str, dict]]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    cell_meta = plan["cell"]
    budgets = [int(b) for b in cell_meta["budgets"]]
    if max_budget is not None:
        budgets = [min(b, int(max_budget)) for b in budgets]
    dataset = str(cell_meta.get("dataset", plan_path.parent.name))
    answer_format = str(cell_meta.get("answer_format", "math"))
    base_close = str(plan.get("cfg", {}).get("decoding", {}).get("forced_answer_suffix", "\n</think>\n\n"))
    inducer = str(plan.get("cfg", {}).get("atp_validation", {}).get("answer_inducer", "**Final Answer**\n\\boxed{"))
    # Combine think-close suffix with the ACL paper's boxed answer inducer so live readouts emit
    # compact boxed answers (~2-25 tokens) instead of multi-paragraph summaries.
    forced_suffix = base_close.rstrip("\n") + "\n\n" + inducer.lstrip("\n")

    block_jobs = [j for j in sorted(plan["jobs"], key=lambda x: x["order"]) if int(j["block"]) == int(block)]
    job_by_id = {str(j["task_id"]): j for j in block_jobs}
    ordered_qids = deterministic_question_order([str(j["task_id"]) for j in block_jobs], int(order_seed))
    pairs = rotate_budgets(ordered_qids, budgets, int(rotation))[: int(limit)]

    gold_raw = _load_private_gold_map(plan_path.parent, block=block)
    records: List[dict] = []
    private_gold: Dict[str, dict] = {}

    for qid, budget in pairs:
        job = job_by_id[qid]
        msgs = job["messages"]
        kw = dict(tokenize=False, add_generation_prompt=True)
        if "qwen3" in model_id.lower():
            kw["enable_thinking"] = enable_thinking
        rendered = tok.apply_chat_template(msgs, **kw)
        n_tok = len(tok.encode(rendered, add_special_tokens=False))
        opt_letters = _infer_option_letters(msgs, answer_format)
        rec = dict(
            task_id=qid,
            dataset=dataset,
            regime=regime_label or dataset,
            answer_format=answer_format,
            rendered_prompt=rendered,
            budget=int(budget),
            prompt_tokens=int(n_tok),
            seed=int(job.get("seed", 1)),
            forced_suffix=forced_suffix,
            options_letters=opt_letters,
        )
        records.append(rec)

        gmap = gold_raw.get(qid, {})
        private_gold[qid] = dict(
            dataset=dataset,
            answer_format=answer_format,
            options_letters=opt_letters,
            gold_map=gmap,
            known_correct=[a for a, v in gmap.items() if int(v) == 1],
        )

    return records, private_gold


def export_prompts(
    plan_path: Path,
    model_id: str,
    out_jsonl: Path,
    block: int = 1,
    limit: int = 200,
    enable_thinking: bool = True,
    order_seed: int = 0,
    rotation: int = 0,
    max_budget: Optional[int] = None,
    write_private_gold: bool = True,
) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    records, private_gold = _render_job_records(
        plan_path=plan_path,
        tok=tok,
        model_id=model_id,
        block=block,
        limit=limit,
        order_seed=order_seed,
        rotation=rotation,
        max_budget=max_budget,
        enable_thinking=enable_thinking,
    )
    _write_export_bundle(out_jsonl, records, private_gold if write_private_gold else None, [str(plan_path)])
    return len(records)


def export_cross_domain_prompts(
    plan_paths: Sequence[Path],
    model_id: str,
    out_jsonl: Path,
    stage_limit: int = 60,
    block: int = 1,
    enable_thinking: bool = True,
    order_seed: int = 0,
    rotation: int = 0,
    max_budget: Optional[int] = None,
    write_private_gold: bool = True,
) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    all_records: List[dict] = []
    all_gold: Dict[str, dict] = {}
    for stage_idx, pp in enumerate(plan_paths, start=1):
        plan_obj = json.loads(pp.read_text(encoding="utf-8"))
        ds = str(plan_obj["cell"].get("dataset", pp.parent.name))
        recs, gmap = _render_job_records(
            plan_path=pp,
            tok=tok,
            model_id=model_id,
            block=block,
            limit=stage_limit,
            order_seed=order_seed + stage_idx - 1,
            rotation=rotation,
            max_budget=max_budget,
            enable_thinking=enable_thinking,
            regime_label=f"stage{stage_idx}_{ds}",
        )
        # Ensure globally unique task_id if a domain repeats across stages (e.g. return stage)
        for r in recs:
            orig_id = r["task_id"]
            if orig_id in all_gold:
                new_id = f"s{stage_idx}::{orig_id}"
                r["task_id"] = new_id
                all_gold[new_id] = gmap[orig_id]
            else:
                all_gold[orig_id] = gmap[orig_id]
        all_records.extend(recs)

    _write_export_bundle(out_jsonl, all_records, all_gold if write_private_gold else None, [str(p) for p in plan_paths])
    return len(all_records)


def _write_export_bundle(
    out_jsonl: Path,
    records: List[dict],
    private_gold: Optional[Dict[str, dict]],
    source_plans: List[str],
) -> None:
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    max_len = max((int(r["prompt_tokens"]) + int(r["budget"]) + 256 for r in records), default=0)
    meta = dict(
        n_prompts=len(records),
        source_plans=source_plans,
        datasets=sorted(set(str(r["dataset"]) for r in records)),
        answer_formats=sorted(set(str(r["answer_format"]) for r in records)),
        budgets=sorted(set(int(r["budget"]) for r in records)),
        max_prompt_tokens=max((int(r["prompt_tokens"]) for r in records), default=0),
        max_required_model_len=int(max_len),
    )
    meta_path = out_jsonl.with_name(out_jsonl.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if private_gold is not None:
        gold_path = out_jsonl.with_name(out_jsonl.stem + "_private_gold.json")
        gold_path.write_text(json.dumps(private_gold, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export live vLLM prompt JSONL from existing cell plan.json file(s)")
    ap.add_argument("--plan", default=None, help="Path to single cell plan.json")
    ap.add_argument("--plans", nargs="+", default=None, help="Multiple cell plan.json files for cross-domain shift stream")
    ap.add_argument("--model", required=True, help="HuggingFace model id or local path for tokenizer")
    ap.add_argument("--out", required=True, help="Output prompts JSONL")
    ap.add_argument("--block", type=int, default=1, help="Block to export (1 = test)")
    ap.add_argument("--limit", type=int, default=180, help="Prompts to export (single-cell mode)")
    ap.add_argument("--stage-limit", type=int, default=60, help="Prompts per stage (multi-plan cross-domain mode)")
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--rotation", type=int, default=0)
    ap.add_argument("--max-budget", type=int, default=None, help="Optional hard cap on assigned reasoning budget")
    ap.add_argument("--no-private-gold", action="store_true", help="Skip writing offline private gold sidecar")
    a = ap.parse_args(argv)

    out_p = Path(a.out)
    if a.plans:
        n = export_cross_domain_prompts(
            [Path(p) for p in a.plans],
            model_id=a.model,
            out_jsonl=out_p,
            stage_limit=a.stage_limit,
            block=a.block,
            order_seed=a.order_seed,
            rotation=a.rotation,
            max_budget=a.max_budget,
            write_private_gold=not a.no_private_gold,
        )
    elif a.plan:
        n = export_prompts(
            Path(a.plan),
            model_id=a.model,
            out_jsonl=out_p,
            block=a.block,
            limit=a.limit,
            order_seed=a.order_seed,
            rotation=a.rotation,
            max_budget=a.max_budget,
            write_private_gold=not a.no_private_gold,
        )
    else:
        ap.error("Provide either --plan or --plans")
        return 2

    meta = json.loads(out_p.with_name(out_p.stem + "_meta.json").read_text(encoding="utf-8"))
    print(f"Exported {n} live prompts to {out_p} (max_required_model_len={meta['max_required_model_len']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
