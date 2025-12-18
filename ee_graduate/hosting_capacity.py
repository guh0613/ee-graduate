from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .distribution_grid import (
    IEEE33BWNet,
    PowerFlowConfig,
    PowerFlowLimits,
    build_ieee33bw_net,
    run_time_series_power_flow,
)
from .traffic_network import build_road_power_mapping, build_virtual_traffic_network
from .trip_chain import ChargingPolicy, TripChainSimConfig, simulate_fleet_charging_load


@dataclass(frozen=True, slots=True)
class HostingCapacityConfig:
    n_mc: int = 20
    confidence: float = 0.95
    n_min: int = 0
    n_max: int = 2000

    traffic_rows: int = 5
    traffic_cols: int = 5
    ext_grid_vm_pu: float = 1.04

    initial_soc_range: tuple[float, float] = (0.10, 0.90)

    def __post_init__(self) -> None:
        if self.n_mc <= 0:
            raise ValueError("n_mc must be positive")
        if not (0.0 < self.confidence <= 1.0):
            raise ValueError("confidence must be within (0, 1]")
        if self.n_min < 0:
            raise ValueError("n_min must be non-negative")
        if self.n_max < self.n_min:
            raise ValueError("n_max must be >= n_min")
        if self.traffic_rows <= 0 or self.traffic_cols <= 0:
            raise ValueError("traffic_rows/traffic_cols must be positive")
        if self.initial_soc_range[1] < self.initial_soc_range[0]:
            raise ValueError("initial_soc_range must be (low, high) with low<=high")


@dataclass(frozen=True, slots=True)
class FeasibilityResult:
    feasible: bool
    success_rate: float
    n_success: int
    n_mc: int
    worst_min_vm_pu: float
    worst_max_line_loading_percent: float


def _mc_seed_stream(rng: np.random.Generator, *, n: int) -> list[int]:
    return [int(s) for s in rng.integers(low=0, high=2**31 - 1, size=int(n), dtype=np.int64)]


def _simulate_ev_profile_kw(
    rng: np.random.Generator,
    *,
    n_evs: int,
    policy: ChargingPolicy,
    sim_cfg: TripChainSimConfig,
    traffic_rows: int,
    traffic_cols: int,
    initial_soc_range: tuple[float, float],
) -> np.ndarray:
    network = build_virtual_traffic_network(rows=traffic_rows, cols=traffic_cols)
    mapping = build_road_power_mapping(network, n_buses=sim_cfg.n_buses)
    result = simulate_fleet_charging_load(
        rng,
        network=network,
        mapping=mapping,
        n_evs=int(n_evs),
        policy=policy,
        cfg=sim_cfg,
        initial_soc_range=initial_soc_range,
    )
    return result.p_ev_kw


def evaluate_ev_count(
    rng: np.random.Generator,
    *,
    n_evs: int,
    policy: ChargingPolicy,
    sim_cfg: TripChainSimConfig = TripChainSimConfig(),
    hc_cfg: HostingCapacityConfig = HostingCapacityConfig(),
    limits: PowerFlowLimits = PowerFlowLimits(),
    pf_cfg: PowerFlowConfig = PowerFlowConfig(),
    mc_seeds: list[int] | None = None,
) -> FeasibilityResult:
    """Evaluate feasibility for a fixed EV fleet size using Monte Carlo + time-series power flow."""
    seeds = mc_seeds if mc_seeds is not None else _mc_seed_stream(rng, n=hc_cfg.n_mc)
    if len(seeds) != hc_cfg.n_mc:
        raise ValueError("mc_seeds length must match hc_cfg.n_mc")
    n_success = 0
    worst_min_vm = float("inf")
    worst_max_loading = float("-inf")

    for seed in seeds:
        scen_rng = np.random.default_rng(int(seed))
        p_ev_kw = _simulate_ev_profile_kw(
            scen_rng,
            n_evs=int(n_evs),
            policy=policy,
            sim_cfg=sim_cfg,
            traffic_rows=hc_cfg.traffic_rows,
            traffic_cols=hc_cfg.traffic_cols,
            initial_soc_range=hc_cfg.initial_soc_range,
        )

        ieee33: IEEE33BWNet = build_ieee33bw_net(ext_grid_vm_pu=hc_cfg.ext_grid_vm_pu)
        ts = run_time_series_power_flow(ieee33, p_ev_kw=p_ev_kw, limits=limits, pf_cfg=pf_cfg)
        if ts.feasible:
            n_success += 1

        if ts.worst_min_vm_pu == ts.worst_min_vm_pu:
            worst_min_vm = min(worst_min_vm, ts.worst_min_vm_pu)
        if ts.worst_max_line_loading_percent == ts.worst_max_line_loading_percent:
            worst_max_loading = max(worst_max_loading, ts.worst_max_line_loading_percent)

    success_rate = float(n_success / hc_cfg.n_mc)
    feasible = success_rate >= hc_cfg.confidence
    return FeasibilityResult(
        feasible=feasible,
        success_rate=success_rate,
        n_success=int(n_success),
        n_mc=int(hc_cfg.n_mc),
        worst_min_vm_pu=float(worst_min_vm if worst_min_vm != float("inf") else float("nan")),
        worst_max_line_loading_percent=float(
            worst_max_loading if worst_max_loading != float("-inf") else float("nan")
        ),
    )


@dataclass(frozen=True, slots=True)
class HostingCapacityResult:
    policy: ChargingPolicy
    capacity_evs: int
    last_check: FeasibilityResult


def find_hosting_capacity(
    rng: np.random.Generator,
    *,
    policy: ChargingPolicy,
    sim_cfg: TripChainSimConfig = TripChainSimConfig(),
    hc_cfg: HostingCapacityConfig = HostingCapacityConfig(),
    limits: PowerFlowLimits = PowerFlowLimits(),
    pf_cfg: PowerFlowConfig = PowerFlowConfig(),
    mc_seeds: list[int] | None = None,
) -> HostingCapacityResult:
    """Binary search the maximum EV count meeting the confidence threshold."""
    mc_seeds = mc_seeds if mc_seeds is not None else _mc_seed_stream(rng, n=hc_cfg.n_mc)
    if len(mc_seeds) != hc_cfg.n_mc:
        raise ValueError("mc_seeds length must match hc_cfg.n_mc")
    lo = int(hc_cfg.n_min)
    hi = int(hc_cfg.n_max)
    last = evaluate_ev_count(
        rng,
        n_evs=lo,
        policy=policy,
        sim_cfg=sim_cfg,
        hc_cfg=hc_cfg,
        limits=limits,
        pf_cfg=pf_cfg,
        mc_seeds=mc_seeds,
    )
    if not last.feasible:
        return HostingCapacityResult(policy=policy, capacity_evs=int(lo), last_check=last)

    best = last
    while lo < hi:
        mid = (lo + hi + 1) // 2
        check = evaluate_ev_count(
            rng,
            n_evs=mid,
            policy=policy,
            sim_cfg=sim_cfg,
            hc_cfg=hc_cfg,
            limits=limits,
            pf_cfg=pf_cfg,
            mc_seeds=mc_seeds,
        )
        if check.feasible:
            best = check
            lo = mid
        else:
            hi = mid - 1

    return HostingCapacityResult(policy=policy, capacity_evs=int(lo), last_check=best)
