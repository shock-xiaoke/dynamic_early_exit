"""Export live-serving JSONL prompts from an existing server cell `plan.json` (read-only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def export_prompts(
    plan_path: Path,
    model_id: str,
    out_jsonl: Path,
    block: int = 1,
    limit: int = 200,
    enable_thinking: bool = True,
) -> int:
    from transformers import AutoTokenizer

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    budgets = list(plan["cell"]["budgets"])
    jobs = [j for j in sorted(plan["jobs"], key=lambda x: x["order"]) if int(j["block"]) == int(block)]
    jobs = jobs[: int(limit)]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for idx, job in enumerate(jobs):
            msgs = job["messages"]
            kw = dict(tokenize=False, add_generation_prompt=True)
            if "qwen3" in model_id.lower():
                kw["enable_thinking"] = enable_thinking
            rendered = tok.apply_chat_template(msgs, **kw)
            n_tok = len(tok.encode(rendered, add_special_tokens=False))
            rec = dict(
                task_id=str(job["task_id"]),
                rendered_prompt=rendered,
                budget=int(budgets[idx % len(budgets)]),
                prompt_tokens=int(n_tok),
                seed=int(job.get("seed", 1)),
            )
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(jobs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export live vLLM prompt JSONL from an existing cell plan.json")
    ap.add_argument("--plan", required=True, help="Path to cell plan.json")
    ap.add_argument("--model", required=True, help="HuggingFace model id or local path for tokenizer")
    ap.add_argument("--out", required=True, help="Output prompts JSONL")
    ap.add_argument("--block", type=int, default=1, help="Block to export (1 = test)")
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args(argv)
    n = export_prompts(Path(a.plan), a.model, Path(a.out), block=a.block, limit=a.limit)
    print(f"Exported {n} live prompts to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
