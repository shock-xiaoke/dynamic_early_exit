"""Command-line entrypoint for Lyapunov-PAREX Phase-0 experiments, auditing, and plotting."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

from .experiments import (
    load_hardware_profile,
    run_e1_capacity_sweep,
    run_e2_bursty_dynamics,
    run_e3_domain_shift,
    run_e4_lyapunov_tradeoff,
    run_e5_kv_shedding,
    run_e6_theorem_audit,
    run_synthetic_smoke_suite,
    write_audit_manifest,
)
from .plotting import plot_all_from_directory
from .recheck import run_cell_recheck, write_recheck_audit
from .store_adapter import CellDataset, discover_server_cells, load_server_cell
from .types import HardwareProfile


def _parse_int_list(raw: str) -> List[int]:
    out: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def _parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _load_hw(hw_path: str | None) -> HardwareProfile:
    if hw_path:
        return load_hardware_profile(hw_path)
    return HardwareProfile()


def _cmd_smoke(args: argparse.Namespace) -> int:
    hw = _load_hw(args.hw)
    out = Path(args.out).resolve()
    manifest = run_synthetic_smoke_suite(out, hw=hw)
    figs = plot_all_from_directory(out)
    print(json.dumps(dict(manifest=manifest, figures=[str(f) for f in figs]), indent=2))
    if not manifest["theorem1_all_passed"]:
        print("ERROR: Theorem 1 audit failed!", file=sys.stderr)
        return 2
    return 0


def _cmd_run_server(args: argparse.Namespace) -> int:
    cells_root = Path(args.cells_root).resolve()
    out_root = Path(args.out).resolve()
    hw = _load_hw(args.hw)
    seeds = _parse_int_list(args.seeds)
    exps = set(e.strip().upper() for e in args.experiments.split(",") if e.strip())

    discovered = discover_server_cells(
        cells_root,
        models=args.models or None,
        datasets=args.datasets or None,
    )
    if not discovered:
        raise FileNotFoundError(
            f"No completed cell stores found under {cells_root} matching models={args.models}, datasets={args.datasets}"
        )

    print(f"Discovered {len(discovered)} server cell(s):", flush=True)
    loaded_by_model: Dict[str, Dict[str, CellDataset]] = {}
    for run_dir, plan in discovered:
        print(f"  LOAD {run_dir.name} (grid={args.every}) ...", flush=True)
        cell = load_server_cell(run_dir, grid_every=args.every, verify_hashes=not args.no_verify_hashes)
        loaded_by_model.setdefault(cell.model, {})[cell.dataset] = cell

    all_audits: List[dict] = []
    for model_name, ds_map in loaded_by_model.items():
        model_out = out_root / model_name
        for ds_name, cell in ds_map.items():
            cell_out = model_out / cell.cell_name
            if "E1" in exps:
                print(f"[E1] {cell.cell_name} ({hw.name}) ...", flush=True)
                _, a1 = run_e1_capacity_sweep(
                    cell, hw, cell_out / "E1", order_seeds=seeds, max_requests=args.max_requests, V=args.V
                )
                all_audits.extend(a1)
            if "E2" in exps:
                print(f"[E2] {cell.cell_name} ({hw.name}) ...", flush=True)
                _, _, a2 = run_e2_bursty_dynamics(
                    cell, hw, cell_out / "E2", order_seeds=seeds, max_requests=args.max_requests, V=args.V
                )
                all_audits.extend(a2)
            if "E4" in exps:
                print(f"[E4] {cell.cell_name} ({hw.name}) ...", flush=True)
                _, a4 = run_e4_lyapunov_tradeoff(
                    cell, hw, cell_out / "E4", order_seeds=seeds, max_requests=args.max_requests
                )
                all_audits.extend(a4)
            if "E5" in exps:
                print(f"[E5] {cell.cell_name} ({hw.name}) ...", flush=True)
                _, a5 = run_e5_kv_shedding(
                    cell, hw, cell_out / "E5", order_seeds=seeds, max_requests=args.max_requests, V=args.V
                )
                all_audits.extend(a5)
            if "E6" in exps:
                print(f"[E6] {cell.cell_name} ({hw.name}) ...", flush=True)
                _, a6 = run_e6_theorem_audit(
                    cell, hw, cell_out / "E6", order_seeds=seeds, rotations=(0, 1, 2), max_requests=args.max_requests, V=args.V
                )
                all_audits.extend(a6)
            if not args.no_plot:
                plot_all_from_directory(cell_out)

        if "E3" in exps and len(ds_map) >= 2:
            # Prefer canonical domain order gsm8k -> math500_clean -> mmlu_pro if available
            pref_order = ["gsm8k", "math500_clean", "math500", "mmlu_pro"]
            ordered: Dict[str, CellDataset] = {}
            for k in pref_order:
                if k in ds_map:
                    ordered[k] = ds_map[k]
            for k, v in ds_map.items():
                if k not in ordered:
                    ordered[k] = v
            print(f"[E3] {model_name} cross-domain shift: {list(ordered.keys())} ...", flush=True)
            _, _, a3 = run_e3_domain_shift(
                ordered,
                hw,
                model_out / "cross_domain" / "E3",
                stage_requests=args.e3_stage_requests,
                order_seeds=seeds,
                V=args.V,
            )
            all_audits.extend(a3)
            if not args.no_plot:
                plot_all_from_directory(model_out / "cross_domain")

    manifest = write_audit_manifest(
        out_root,
        all_audits,
        extra_meta=dict(
            data_kind="real_server_stores",
            cells_root=str(cells_root),
            hardware=hw.name,
            experiments=sorted(exps),
            seeds=seeds,
        ),
    )
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["theorem1_all_passed"]:
        print("ERROR: One or more runs failed Theorem 1 verification!", file=sys.stderr)
        return 2
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    figs = plot_all_from_directory(Path(args.dir), Path(args.out) if args.out else None)
    print(f"Generated {len(figs)} figure(s):")
    for f in figs:
        print(f"  {f}")
    return 0


def _cmd_recheck(args: argparse.Namespace) -> int:
    cells_root = Path(args.cells_root).resolve()
    out_root = Path(args.out).resolve()
    hw = _load_hw(args.hw)
    seeds = _parse_int_list(args.seeds)
    load_scales = _parse_float_list(args.load_scales)
    kv_caps = _parse_int_list(args.kv_capacities)

    discovered = discover_server_cells(
        cells_root,
        models=args.models or None,
        datasets=args.datasets or None,
    )
    if not discovered:
        raise FileNotFoundError(
            f"No completed cell stores found under {cells_root} matching models={args.models}, datasets={args.datasets}"
        )

    print(f"=== Targeted Go/No-Go Recheck ({len(discovered)} cell(s), seeds={seeds}, load_scales={load_scales}) ===", flush=True)
    all_r1, all_r2, all_audits = [], [], []
    for run_dir, _ in discovered:
        print(f"  LOAD {run_dir.name} (grid={args.every}) ...", flush=True)
        cell = load_server_cell(run_dir, grid_every=args.every, verify_hashes=not args.no_verify_hashes)
        cell_out = out_root / cell.model / cell.cell_name
        print(f"  RUN recheck R1+R2 on {cell.cell_name} ({hw.name}) ...", flush=True)
        df_r1, df_r2, aud = run_cell_recheck(
            cell=cell,
            hw=hw,
            out_dir=cell_out,
            order_seeds=seeds,
            load_scales=load_scales,
            kv_capacities=kv_caps,
            max_requests=args.max_requests,
            V=args.V,
        )
        all_r1.append(df_r1)
        all_r2.append(df_r2)
        all_audits.extend(aud)

    manifest = write_recheck_audit(
        out_root=out_root,
        audits=all_audits,
        all_r1=all_r1,
        all_r2=all_r2,
        extra_meta=dict(
            data_kind="real_server_stores",
            cells_root=str(cells_root),
            hardware=hw.name,
            seeds=seeds,
            load_scales=load_scales,
            kv_capacities=kv_caps,
        ),
    )
    print(json.dumps(manifest, indent=2), flush=True)
    if not manifest["theorem1_all_passed"]:
        print("ERROR: Theorem 1 audit failed!", file=sys.stderr)
        return 2
    if not manifest["resource_conservation_passed"]:
        print("ERROR: Simulator resource/timing conservation audit failed!", file=sys.stderr)
        return 3
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="dynamic-parex", description="Lyapunov-PAREX Edge Serving Experiments CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke", help="Run fast synthetic end-to-end verification of E1-E6 + plots")
    p_smoke.add_argument("--out", default="outputs/synthetic_smoke")
    p_smoke.add_argument("--hw", default=None, help="Optional hardware profile JSON")
    p_smoke.set_defaults(func=_cmd_smoke)

    p_srv = sub.add_parser("run-server", help="Run Phase-0 E1-E6 experiments on real server cell stores")
    p_srv.add_argument("--cells-root", required=True, help="Path to /mnt/primary/early-exit/main-experiments/cells")
    p_srv.add_argument("--out", required=True, help="Fresh output directory outside cells-root")
    p_srv.add_argument("--hw", default=None, help="Hardware profile JSON (e.g. configs/hardware_rtx4090_24gb.json)")
    p_srv.add_argument("--models", nargs="*", default=[], help="Filter models (e.g. r1-distill-llama-8b qwen3.5-9b)")
    p_srv.add_argument("--datasets", nargs="*", default=[], help="Filter datasets (e.g. gsm8k math500_clean mmlu_pro)")
    p_srv.add_argument("--experiments", default="E1,E2,E3,E4,E5,E6", help="Comma-separated experiments to run")
    p_srv.add_argument("--seeds", default="0-4", help="Order seeds (e.g. 0-9 or 0,1,2)")
    p_srv.add_argument("--every", type=int, default=512, help="Checkpoint interval (default 512)")
    p_srv.add_argument("--max-requests", type=int, default=None, help="Optional cap per stream (for quick pilots)")
    p_srv.add_argument("--e3-stage-requests", type=int, default=400, help="Requests per domain stage in E3")
    p_srv.add_argument("--V", type=float, default=5.0, help="Default Lyapunov V weight")
    p_srv.add_argument("--no-verify-hashes", action="store_true", help="Skip SHA-256 verification of store files")
    p_srv.add_argument("--no-plot", action="store_true", help="Skip automatic figure generation")
    p_srv.set_defaults(func=_cmd_run_server)

    p_plot = sub.add_parser("plot", help="Generate plots from an existing experiment output directory")
    p_plot.add_argument("--dir", required=True)
    p_plot.add_argument("--out", default=None)
    p_plot.set_defaults(func=_cmd_plot)

    p_rec = sub.add_parser("recheck", help="Run targeted Go/No-Go recheck (Static-EWMA sweep, SimpleLoadRule, 2x3 KV shedding)")
    p_rec.add_argument("--cells-root", required=True)
    p_rec.add_argument("--out", required=True)
    p_rec.add_argument("--hw", default=None, help="Hardware profile JSON")
    p_rec.add_argument("--models", nargs="*", default=[])
    p_rec.add_argument("--datasets", nargs="*", default=[])
    p_rec.add_argument("--seeds", default="0-4")
    p_rec.add_argument("--load-scales", default="1.0", help="Comma-separated multipliers of Full capacity (e.g. 1.0,2.5 for Qwen)")
    p_rec.add_argument("--kv-capacities", default="16384,32768,46080", help="Comma-separated KV capacities for R2 factorial")
    p_rec.add_argument("--every", type=int, default=512)
    p_rec.add_argument("--max-requests", type=int, default=None)
    p_rec.add_argument("--V", type=float, default=5.0)
    p_rec.add_argument("--no-verify-hashes", action="store_true")
    p_rec.set_defaults(func=_cmd_recheck)

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
