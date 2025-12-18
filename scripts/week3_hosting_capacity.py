from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ee_graduate.distribution_grid import PowerFlowConfig, PowerFlowLimits
from ee_graduate.hosting_capacity import HostingCapacityConfig, find_hosting_capacity
from ee_graduate.trip_chain import ChargingPolicy, TripChainSimConfig


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Week3: IEEE-33 pandapower model + constraint check + binary-search hosting capacity."
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-step-min", type=int, default=60)
    p.add_argument("--n-mc", type=int, default=20)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--n-min", type=int, default=0)
    p.add_argument("--n-max", type=int, default=2000)
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--cols", type=int, default=5)
    p.add_argument("--ext-grid-vm-pu", type=float, default=1.04)
    p.add_argument("--v-min", type=float, default=0.95)
    p.add_argument("--v-max", type=float, default=1.05)
    p.add_argument("--max-line-loading", type=float, default=100.0)
    p.add_argument(
        "--policy",
        choices=[p.value for p in ChargingPolicy],
        default=ChargingPolicy.BASELINE.value,
    )
    p.add_argument("--compare", action="store_true", help="Run both baseline and dispatchable")
    p.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    return p.parse_args()


def _run_one(
    rng: np.random.Generator,
    *,
    policy: ChargingPolicy,
    sim_cfg: TripChainSimConfig,
    hc_cfg: HostingCapacityConfig,
    limits: PowerFlowLimits,
    pf_cfg: PowerFlowConfig,
    mc_seeds: list[int] | None,
) -> dict[str, object]:
    res = find_hosting_capacity(
        rng,
        policy=policy,
        sim_cfg=sim_cfg,
        hc_cfg=hc_cfg,
        limits=limits,
        pf_cfg=pf_cfg,
        mc_seeds=mc_seeds,
    )
    payload: dict[str, object] = {
        "policy": res.policy.value,
        "capacity_evs": res.capacity_evs,
        "last_check": asdict(res.last_check),
        "sim_cfg": asdict(sim_cfg),
        "hc_cfg": asdict(hc_cfg),
        "limits": asdict(limits),
    }
    print(f"{res.policy.value}: capacity={res.capacity_evs} EVs "
          f"(success={res.last_check.n_success}/{res.last_check.n_mc}, "
          f"rate={res.last_check.success_rate:.3f})")
    return payload


def main() -> None:
    args = _parse_args()
    rng = np.random.default_rng(args.seed)
    mc_seeds = [int(s) for s in rng.integers(low=0, high=2**31 - 1, size=int(args.n_mc), dtype=np.int64)]

    sim_cfg = TripChainSimConfig(time_step_min=int(args.time_step_min), n_buses=33)
    hc_cfg = HostingCapacityConfig(
        n_mc=int(args.n_mc),
        confidence=float(args.confidence),
        n_min=int(args.n_min),
        n_max=int(args.n_max),
        traffic_rows=int(args.rows),
        traffic_cols=int(args.cols),
        ext_grid_vm_pu=float(args.ext_grid_vm_pu),
    )
    limits = PowerFlowLimits(
        v_min_pu=float(args.v_min),
        v_max_pu=float(args.v_max),
        max_line_loading_percent=float(args.max_line_loading),
    )
    pf_cfg = PowerFlowConfig()

    results: list[dict[str, object]] = []
    if args.compare:
        baseline_payload = _run_one(
            rng,
            policy=ChargingPolicy.BASELINE,
            sim_cfg=sim_cfg,
            hc_cfg=hc_cfg,
            limits=limits,
            pf_cfg=pf_cfg,
            mc_seeds=mc_seeds,
        )
        dispatch_payload = _run_one(
            rng,
            policy=ChargingPolicy.DISPATCHABLE,
            sim_cfg=sim_cfg,
            hc_cfg=hc_cfg,
            limits=limits,
            pf_cfg=pf_cfg,
            mc_seeds=mc_seeds,
        )
        results.append(baseline_payload)
        results.append(dispatch_payload)

        base_cap = int(baseline_payload["capacity_evs"])
        disp_cap = int(dispatch_payload["capacity_evs"])
        delta = disp_cap - base_cap
        pct = float(delta / base_cap) if base_cap > 0 else float("inf")
        print(f"delta(dispatchable-baseline)={delta} EVs (x{pct + 1.0:.3f})")
    else:
        results.append(
            _run_one(
                rng,
                policy=ChargingPolicy(args.policy),
                sim_cfg=sim_cfg,
                hc_cfg=hc_cfg,
                limits=limits,
                pf_cfg=pf_cfg,
                mc_seeds=mc_seeds,
            )
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()
