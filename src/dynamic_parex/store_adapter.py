"""Read-only trace-store adapter for existing cs-paper-v0.3 server cells + synthetic generator.

Directly reads `/mnt/primary/early-exit/main-experiments/cells/<cell_dir>/` (containing `plan.json`
and `store/{manifest.json, public/traces_block*.jsonl.gz, private/gold_block*.jsonl.gz}`) without
modifying any source artifact or requiring `apee` on PYTHONPATH.

Also provides a realistic synthetic trace generator calibrated to reasoning LLM checkpoint dynamics
(confidence progression, answer stability, difficulty heterogeneity, variable budgets) so unit tests
and local smoke experiments run in seconds without GPU recordings.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .types import Trajectory


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl_gz(path: Path) -> List[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class CellDataset:
    """In-memory view of one recorded (model, dataset) cell at a chosen checkpoint grid."""
    cell_name: str
    model: str
    dataset: str
    budgets: Tuple[int, ...]
    grid_every: int
    dev_qids: List[str]
    test_qids: List[str]
    trajectories: Dict[str, Trajectory]
    store_sha256: str = ""
    source_dir: str = ""


def _parse_trajectory(rec: dict, gold_map: Optional[Dict[str, int]], domain: str) -> Trajectory:
    c = rec["checks"]
    L = len(c["n"])
    E = np.zeros((L, L), dtype=bool)
    for i, row in enumerate(rec["E"]):
        E[i, :] = np.asarray(row, dtype=bool)
    answers = list(c["answer"])
    gold_arr = None
    if gold_map is not None:
        gold_arr = np.array(
            [int(gold_map.get(a, 0)) if a is not None else 0 for a in answers],
            dtype=int,
        )
    return Trajectory(
        qid=str(rec["qid"]),
        block=int(rec["block"]),
        level=int(rec.get("level", 0)),
        prompt_tokens=int(rec["prompt_tokens"]),
        prefill_s=float(rec["prefill_s"]),
        n=np.asarray(c["n"], dtype=int),
        thinking=np.asarray(c["thinking"], dtype=bool),
        valid=np.asarray(c["valid"], dtype=bool),
        C=np.asarray([np.nan if v is None else float(v) for v in c["C"]], dtype=float),
        answers=answers,
        greedy_s=np.asarray(c["greedy_s"], dtype=float),
        greedy_tok=np.asarray(c["greedy_tok"], dtype=int),
        keep_s=np.asarray(c["keep_s"], dtype=float),
        reasoning_s=np.asarray(c["reasoning_s"], dtype=float),
        E=E,
        domain=domain,
        gold_correct=gold_arr,
    )


def subgrid_trajectory(t: Trajectory, every: int) -> Trajectory:
    """Slice a recorded trajectory onto a coarser checkpoint grid (exact match to apee.cells.study.subgrid)."""
    keep = [
        i
        for i in range(len(t.n))
        if int(t.n[i]) % every == 0 or (not bool(t.thinking[i])) or i == len(t.n) - 1
    ]
    k = np.asarray(sorted(set(keep)), dtype=int)
    return Trajectory(
        qid=t.qid,
        block=t.block,
        level=t.level,
        prompt_tokens=t.prompt_tokens,
        prefill_s=t.prefill_s,
        n=t.n[k],
        thinking=t.thinking[k],
        valid=t.valid[k],
        C=t.C[k],
        answers=[t.answers[i] for i in k],
        greedy_s=t.greedy_s[k],
        greedy_tok=t.greedy_tok[k],
        keep_s=t.keep_s[k],
        reasoning_s=t.reasoning_s[k],
        E=t.E[np.ix_(k, k)],
        domain=t.domain,
        gold_correct=t.gold_correct[k] if t.gold_correct is not None else None,
    )


def deterministic_question_order(qids: Sequence[str], seed: int) -> List[str]:
    """P0-compatible deterministic SHA-256 request ordering (seed=0 preserves archived order)."""
    if seed == 0:
        return list(qids)
    return sorted(
        qids,
        key=lambda q: hashlib.sha256(f"{seed}:{q}".encode("utf-8")).hexdigest(),
    )


def rotate_budgets(qids: Sequence[str], budgets: Sequence[int], rotation: int = 0) -> List[Tuple[str, int]]:
    """Position-based budget assignment matching apee.cells.study.stream."""
    nb = len(budgets)
    return [(q, int(budgets[(i + rotation) % nb])) for i, q in enumerate(qids)]


def discover_server_cells(
    cells_root: Path | str,
    models: Optional[Sequence[str]] = None,
    datasets: Optional[Sequence[str]] = None,
) -> List[Tuple[Path, dict]]:
    """Discover completed server cells under `/mnt/primary/early-exit/main-experiments/cells`."""
    root = Path(cells_root).resolve()
    found: List[Tuple[Path, dict]] = []
    if not root.is_dir():
        return found
    for run in sorted(root.iterdir()):
        if not run.is_dir():
            continue
        plan_file = run / "plan.json"
        man_file = run / "store" / "manifest.json"
        if not (plan_file.is_file() and man_file.is_file()):
            continue
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        cell_meta = plan.get("cell", {})
        m = cell_meta.get("model", "")
        d = cell_meta.get("dataset", "")
        if models and m not in models:
            continue
        if datasets and d not in datasets:
            continue
        found.append((run, plan))
    return found


def load_server_cell(
    cell_dir: Path | str,
    grid_every: int = 512,
    verify_hashes: bool = True,
    blocks: Sequence[int] = (0, 1),
) -> CellDataset:
    """Load one server cell store cleanly in read-only mode with integrity checks."""
    run = Path(cell_dir).resolve()
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    store = run / "store"
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    cell_meta = plan["cell"]
    model = str(cell_meta["model"])
    dataset = str(cell_meta["dataset"])
    budgets = tuple(int(b) for b in cell_meta["budgets"])
    record_every = int(manifest["readout"]["anchor_every"])
    if grid_every < record_every or grid_every % record_every != 0:
        raise ValueError(f"{run.name}: grid_every={grid_every} is not a multiple of record_every={record_every}")

    avail_blocks = set(manifest["blocks"])
    use_blocks = [int(b) for b in blocks if int(b) in avail_blocks]
    if not use_blocks:
        raise FileNotFoundError(f"{run.name}: none of blocks {blocks} exist in manifest {sorted(avail_blocks)}")

    # Load private gold labels (evaluator only)
    gold_by_qid: Dict[str, Dict[str, int]] = {}
    for b in use_blocks:
        gf = store / "private" / f"gold_block{b}.jsonl.gz"
        rel = f"private/gold_block{b}.jsonl.gz"
        if gf.is_file():
            if verify_hashes and rel in manifest.get("files", {}):
                if sha256_file(gf) != manifest["files"][rel]:
                    raise RuntimeError(f"{run.name}: hash mismatch on {rel}")
            for rec in read_jsonl_gz(gf):
                gold_by_qid[str(rec["qid"])] = {a: int(v) for a, v in rec["gold"].items()}

    trajs: Dict[str, Trajectory] = {}
    for b in use_blocks:
        tf = store / "public" / f"traces_block{b}.jsonl.gz"
        rel = f"public/traces_block{b}.jsonl.gz"
        if verify_hashes and rel in manifest.get("files", {}):
            if sha256_file(tf) != manifest["files"][rel]:
                raise RuntimeError(f"{run.name}: hash mismatch on {rel}")
        for rec in read_jsonl_gz(tf):
            qid = str(rec["qid"])
            tr = _parse_trajectory(rec, gold_by_qid.get(qid), domain=dataset)
            trajs[qid] = subgrid_trajectory(tr, grid_every) if grid_every != record_every else tr

    jobs = sorted(plan["jobs"], key=lambda j: j["order"])
    dev_qids = [str(j["task_id"]) for j in jobs if int(j["block"]) == 0 and str(j["task_id"]) in trajs]
    test_qids = [str(j["task_id"]) for j in jobs if int(j["block"]) == 1 and str(j["task_id"]) in trajs]
    return CellDataset(
        cell_name=run.name,
        model=model,
        dataset=dataset,
        budgets=budgets,
        grid_every=grid_every,
        dev_qids=dev_qids,
        test_qids=test_qids,
        trajectories=trajs,
        store_sha256=sha256_file(store / "manifest.json"),
        source_dir=str(run),
    )


def load_standalone_store(
    store_dir: Path | str,
    grid_every: int = 512,
    budgets: Tuple[int, ...] = (2048, 4096, 8192),
    verify_hashes: bool = True,
    blocks: Optional[Sequence[int]] = None,
    dataset: str = "standalone",
    model: str = "unknown",
) -> CellDataset:
    """Load a standalone `apee-trace-store` directory (manifest.json + public/ + private/) without plan.json."""
    store = Path(store_dir).resolve()
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    avail_blocks = list(manifest["blocks"])
    use_blocks = [int(b) for b in (avail_blocks if blocks is None else blocks) if int(b) in avail_blocks]
    if not use_blocks:
        raise FileNotFoundError(f"{store}: no requested blocks in {avail_blocks}")

    record_every = int(manifest.get("readout", {}).get("anchor_every", grid_every))
    gold_by_qid: Dict[str, Dict[str, int]] = {}
    for b in use_blocks:
        gf = store / "private" / f"gold_block{b}.jsonl.gz"
        rel = f"private/gold_block{b}.jsonl.gz"
        if gf.is_file():
            if verify_hashes and rel in manifest.get("files", {}):
                if sha256_file(gf) != manifest["files"][rel]:
                    raise RuntimeError(f"{store.name}: hash mismatch on {rel}")
            for rec in read_jsonl_gz(gf):
                gold_by_qid[str(rec["qid"])] = {a: int(v) for a, v in rec["gold"].items()}

    trajs: Dict[str, Trajectory] = {}
    qids_ordered: List[str] = []
    for b in use_blocks:
        tf = store / "public" / f"traces_block{b}.jsonl.gz"
        rel = f"public/traces_block{b}.jsonl.gz"
        if verify_hashes and rel in manifest.get("files", {}):
            if sha256_file(tf) != manifest["files"][rel]:
                raise RuntimeError(f"{store.name}: hash mismatch on {rel}")
        for rec in read_jsonl_gz(tf):
            qid = str(rec["qid"])
            tr = _parse_trajectory(rec, gold_by_qid.get(qid), domain=dataset)
            trajs[qid] = subgrid_trajectory(tr, grid_every) if grid_every != record_every else tr
            qids_ordered.append(qid)

    return CellDataset(
        cell_name=store.name,
        model=str(manifest.get("model", {}).get("name", model)),
        dataset=dataset,
        budgets=tuple(int(b) for b in budgets),
        grid_every=int(grid_every),
        dev_qids=[],
        test_qids=qids_ordered,
        trajectories=trajs,
        store_sha256=sha256_file(store / "manifest.json"),
        source_dir=str(store),
    )


def generate_synthetic_cell(
    n_questions: int = 300,
    domain: str = "synthetic_math",
    seed: int = 42,
    budgets: Tuple[int, ...] = (2048, 4096, 8192),
    grid_every: int = 512,
    difficulty_shift: float = 0.0,
    base_tpot_s: float = 0.020,
    mean_prompt_tokens: int = 220,
    mean_natural_tokens: float = 3400.0,
) -> CellDataset:
    """Generate realistic synthetic reasoning trajectories for local testing and unit verification.

    Strictly labelled as synthetic (`domain="synthetic_*"`) so it is never confused with real GPU stores.
    Models:
      * Latent question difficulty -> determines answer convergence time & confidence calibration;
      * Calibrated positive correlation between (confidence z, progress u, persistence r) and answer agreement;
      * Variable natural stopping lengths and cap endpoints across budgets;
      * Realistic per-checkpoint reasoning_s, greedy readout_s, and pairwise equivalence matrix E.
    """
    rng = np.random.default_rng(seed)
    max_b = max(budgets)
    trajs: Dict[str, Trajectory] = {}
    qids: List[str] = []

    for idx in range(n_questions):
        qid = f"{domain}__q{idx:05d}"
        qids.append(qid)
        diff = float(np.clip(rng.normal(0.0 + difficulty_shift, 0.85), -2.0, 2.5))
        prompt_tok = int(max(40, rng.normal(mean_prompt_tokens, 60)))
        prefill_s = float(prompt_tok / 4500.0 + rng.uniform(0.01, 0.04))

        # Natural thinking length (may exceed max_b -> cap endpoint)
        nat_len = int(
            np.clip(
                rng.lognormal(mean=np.log(max(512.0, mean_natural_tokens * np.exp(0.35 * diff))), sigma=0.55),
                grid_every,
                max_b * 1.4,
            )
        )
        n_list = [0]
        cur = grid_every
        while cur < min(nat_len, max_b):
            n_list.append(cur)
            cur += grid_every
        if nat_len < max_b:
            n_list.append(nat_len)
            ended_naturally = True
        else:
            n_list.append(max_b)
            ended_naturally = False

        n_arr = np.asarray(n_list, dtype=int)
        L = len(n_arr)
        thinking = np.ones(L, dtype=bool)
        if ended_naturally:
            thinking[-1] = False

        # True endpoint answer and gold correctness
        ref_correct = int(rng.random() < (1.0 / (1.0 + np.exp(0.75 * diff - 0.85))))
        final_ans = f"ANS_TRUE_{idx}" if ref_correct else f"ANS_WRONG_{idx}"
        # Each distinct alternative answer string has one consistent gold correctness
        alt_gold = [int((not ref_correct) and (rng.random() < 0.12)) for _ in range(3)]

        # Convergence point (where model locks onto its final answer)
        lock_frac = float(np.clip(rng.beta(1.8 + max(0.0, diff), 2.8 + max(0.0, -diff)), 0.08, 0.98))
        lock_tok = lock_frac * float(n_arr[-1])

        valid = np.ones(L, dtype=bool)
        C = np.zeros(L, dtype=float)
        answers: List[Optional[str]] = []
        gold = np.zeros(L, dtype=int)

        # Possibly invalid at n=0 for harder problems
        for i in range(L):
            is_end = (i == L - 1)
            tok = float(n_arr[i])
            if i == 0 and rng.random() < 0.35:
                valid[i] = False
                C[i] = np.nan
                answers.append(None)
                gold[i] = 0
                continue
            if is_end:
                valid[i] = True
                answers.append(final_ans)
                C[i] = float(np.clip(0.92 - 0.08 * diff + rng.normal(0.0, 0.04), 0.55, 0.9999))
                gold[i] = ref_correct
                continue

            # Probability of matching final answer grows cleanly past lock_tok
            rel = (tok - lock_tok) / max(float(grid_every), 0.25 * float(n_arr[-1]))
            p_agree = float(1.0 / (1.0 + np.exp(-(2.2 * rel - 0.35 * diff))))
            agrees = rng.random() < p_agree
            if agrees:
                answers.append(final_ans)
                gold[i] = ref_correct
                # Higher confidence when truly locked on final answer
                z_val = float(np.clip(1.6 + 0.9 * max(0.0, rel) - 0.35 * diff + rng.normal(0.0, 0.45), 0.2, 5.5))
            else:
                alt_k = int(rng.integers(0, 3))
                answers.append(f"ANS_ALT_{idx}_{alt_k}")
                gold[i] = alt_gold[alt_k]
                z_val = float(np.clip(0.75 - 0.2 * diff + rng.normal(0.0, 0.42), 0.05, 3.2))
            C[i] = float(1.0 - 10.0 ** (-z_val))

        E = np.zeros((L, L), dtype=bool)
        for i in range(L):
            E[i, i] = True
            for j in range(L):
                if i != j and valid[i] and valid[j] and answers[i] == answers[j]:
                    E[i, j] = True

        tpot = base_tpot_s * float(rng.uniform(0.92, 1.08))
        reasoning_s = n_arr.astype(float) * tpot
        greedy_tok = rng.integers(14, 42, size=L).astype(int)
        greedy_s = greedy_tok.astype(float) * (tpot * 1.05) + 0.02
        keep_s = np.zeros(L, dtype=float)

        trajs[qid] = Trajectory(
            qid=qid,
            block=1,
            level=int(np.clip(round(diff + 3.0), 1, 5)),
            prompt_tokens=prompt_tok,
            prefill_s=prefill_s,
            n=n_arr,
            thinking=thinking,
            valid=valid,
            C=C,
            answers=answers,
            greedy_s=greedy_s,
            greedy_tok=greedy_tok,
            keep_s=keep_s,
            reasoning_s=reasoning_s,
            E=E,
            domain=domain,
            gold_correct=gold,
        )

    return CellDataset(
        cell_name=f"synthetic__{domain}",
        model="synthetic-8b",
        dataset=domain,
        budgets=budgets,
        grid_every=grid_every,
        dev_qids=[],
        test_qids=qids,
        trajectories=trajs,
        store_sha256="synthetic",
        source_dir="in-memory",
    )
