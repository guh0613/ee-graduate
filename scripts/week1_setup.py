from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ee_graduate.ev import ElectricVehicle
from ee_graduate.monte_carlo import sample_departure_time_min, sample_trip_distance_km
from ee_graduate.traffic_network import build_road_power_mapping, build_virtual_traffic_network


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Week1: build virtual traffic network + road→grid mapping, and sample basic EV trip stats."
    )
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--cols", type=int, default=5)
    p.add_argument("--n-buses", type=int, default=33)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--samples", type=int, default=5, help="Number of Monte Carlo trip samples to print")
    p.add_argument("--out", type=Path, default=None, help="Optional output directory for mapping JSON")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    rng = np.random.default_rng(args.seed)

    network = build_virtual_traffic_network(rows=args.rows, cols=args.cols)
    mapping = build_road_power_mapping(network, n_buses=args.n_buses)

    print("Traffic network")
    print(f"- nodes: {network.n_nodes}")
    print(f"- edges: {network.n_edges}")
    print("")

    matrix = mapping.as_matrix()
    used_buses = sorted({mapping.bus_for_traffic_node(n) for n in network.graph.nodes})
    print("Road → grid mapping")
    print(f"- matrix shape: {matrix.shape} (traffic_nodes × buses)")
    print(f"- used buses: {len(used_buses)} / {args.n_buses} (min={min(used_buses)}, max={max(used_buses)})")
    print("")

    print("Monte Carlo samples (departure_min, distance_km)")
    for _ in range(max(0, args.samples)):
        dep = sample_departure_time_min(rng)
        dist = sample_trip_distance_km(rng)
        print(f"- {dep:4d} min, {dist:6.2f} km")
    print("")

    ev = ElectricVehicle(ev_id=1, soc=0.6, traffic_node=0)
    dep = sample_departure_time_min(rng)
    dist = sample_trip_distance_km(rng)
    ev.drive(dist)
    print("ElectricVehicle demo")
    print(f"- depart at: {dep} min")
    print(f"- drive: {dist:.2f} km")
    print(f"- SOC after drive: {ev.soc:.3f}")

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        mapping_path = args.out / "week1_road_power_mapping.json"
        mapping.save(mapping_path)
        print("")
        print(f"Wrote: {mapping_path}")


if __name__ == "__main__":
    main()
