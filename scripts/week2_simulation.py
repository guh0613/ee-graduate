from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ee_graduate.traffic_network import build_road_power_mapping, build_virtual_traffic_network
from ee_graduate.trip_chain import ChargingPolicy, TripChainSimConfig, simulate_fleet_charging_load


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Week2: simulate EV trip-chain + charging selection, output P_EV(bus, time) matrix."
    )
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--cols", type=int, default=5)
    p.add_argument("--n-buses", type=int, default=33)
    p.add_argument("--n-evs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--policy",
        choices=[p.value for p in ChargingPolicy],
        default=ChargingPolicy.BASELINE.value,
    )
    p.add_argument("--time-step-min", type=int, default=60)
    p.add_argument("--soc-threshold", type=float, default=0.20)
    p.add_argument("--dispatch-radius-km", type=float, default=5.0)
    p.add_argument("--initial-soc-low", type=float, default=0.10)
    p.add_argument("--initial-soc-high", type=float, default=0.90)
    p.add_argument("--out", type=Path, default=None, help="Optional output directory (writes .npy and .csv)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    rng = np.random.default_rng(args.seed)

    network = build_virtual_traffic_network(rows=args.rows, cols=args.cols)
    mapping = build_road_power_mapping(network, n_buses=args.n_buses)

    cfg = TripChainSimConfig(
        n_buses=args.n_buses,
        time_step_min=args.time_step_min,
        soc_threshold=args.soc_threshold,
        dispatch_radius_km=args.dispatch_radius_km,
    )
    policy = ChargingPolicy(args.policy)

    result = simulate_fleet_charging_load(
        rng,
        network=network,
        mapping=mapping,
        n_evs=args.n_evs,
        policy=policy,
        cfg=cfg,
        initial_soc_range=(float(args.initial_soc_low), float(args.initial_soc_high)),
    )

    dt_h = cfg.time_step_min / 60.0
    total_energy_kwh = float(np.sum(result.p_ev_kw) * dt_h)
    peak_kw = float(np.max(result.p_ev_kw)) if result.p_ev_kw.size else 0.0
    print("Week2 simulation result")
    print(f"- policy: {policy.value}")
    print(f"- fleet: {args.n_evs} EVs")
    print(f"- matrix: {result.p_ev_kw.shape} (buses × time_steps)")
    print(f"- total charging energy: {total_energy_kwh:.2f} kWh")
    print(f"- peak bus-step power: {peak_kw:.2f} kW")

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        npy_path = args.out / f"week2_p_ev_{policy.value}.npy"
        csv_path = args.out / f"week2_p_ev_{policy.value}.csv"
        np.save(npy_path, result.p_ev_kw)
        np.savetxt(csv_path, result.p_ev_kw, delimiter=",", fmt="%.6f")
        print(f"- wrote: {npy_path}")
        print(f"- wrote: {csv_path}")


if __name__ == "__main__":
    main()
