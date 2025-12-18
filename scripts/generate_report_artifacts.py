from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from ee_graduate.distribution_grid import PowerFlowConfig, PowerFlowLimits, build_ieee33bw_net, run_power_flow
from ee_graduate.hosting_capacity import HostingCapacityConfig, find_hosting_capacity
from ee_graduate.traffic_network import build_road_power_mapping, build_virtual_traffic_network
from ee_graduate.trip_chain import ChargingPolicy, TripChainSimConfig, simulate_fleet_charging_load


@dataclass(frozen=True, slots=True)
class Week2Summary:
    policy: str
    n_evs: int
    total_energy_kwh: float
    peak_bus_step_kw: float
    total_load_curve_kw: list[float]


@dataclass(frozen=True, slots=True)
class Week3Summary:
    policy: str
    capacity_evs: int
    success_rate_at_capacity: float
    worst_min_vm_pu: float
    worst_max_line_loading_percent: float


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate figures + JSON used by report.md.")
    p.add_argument("--out", type=Path, default=Path("report_assets"))
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--cols", type=int, default=5)
    p.add_argument("--n-buses", type=int, default=33)

    p.add_argument("--time-step-min", type=int, default=60)
    p.add_argument("--week2-n-evs", type=int, default=200)

    p.add_argument("--n-mc", type=int, default=10)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--n-min", type=int, default=0)
    p.add_argument("--n-max", type=int, default=800)
    p.add_argument("--v-min", type=float, default=0.95)
    p.add_argument("--v-max", type=float, default=1.05)
    p.add_argument("--max-line-loading", type=float, default=100.0)
    return p.parse_args()


def _hour_axis(n_steps: int, *, time_step_min: int) -> np.ndarray:
    return np.arange(n_steps, dtype=float) * (time_step_min / 60.0)


def _plot_traffic_network_with_mapping(out_dir: Path, *, rows: int, cols: int, n_buses: int) -> dict[str, object]:
    network = build_virtual_traffic_network(rows=rows, cols=cols)
    mapping = build_road_power_mapping(network, n_buses=n_buses)

    pos = {n: network.positions_km[n] for n in network.graph.nodes}
    labels = {n: str(mapping.bus_for_traffic_node(n)) for n in network.graph.nodes}

    fig = plt.figure(figsize=(7.2, 6.2), dpi=160)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(f"Virtual traffic network ({rows}×{cols}) with road→grid bus id labels")
    ax.set_aspect("equal")
    ax.axis("off")

    import networkx as nx

    nx.draw_networkx_edges(network.graph, pos=pos, ax=ax, width=1.0, alpha=0.8)
    nx.draw_networkx_nodes(network.graph, pos=pos, ax=ax, node_size=320, node_color="#d9e8ff")
    nx.draw_networkx_labels(network.graph, pos=pos, labels=labels, ax=ax, font_size=7)

    fig.tight_layout()
    fig_path = out_dir / "week1_traffic_network_mapping.png"
    fig.savefig(fig_path)
    plt.close(fig)

    matrix = mapping.as_matrix(traffic_nodes=sorted(network.graph.nodes))
    fig = plt.figure(figsize=(8.0, 5.0), dpi=160)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title("Road→grid one-hot mapping matrix (traffic_node × bus)")
    im = ax.imshow(matrix, aspect="auto", interpolation="nearest", cmap="Greys")
    ax.set_xlabel("bus index (1..n)")
    ax.set_ylabel("traffic node index (sorted)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="mapping")
    fig.tight_layout()
    fig_path2 = out_dir / "week1_road_power_mapping_matrix.png"
    fig.savefig(fig_path2)
    plt.close(fig)

    return {
        "traffic_nodes": int(network.n_nodes),
        "traffic_edges": int(network.n_edges),
        "mapping_matrix_shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "figures": [str(fig_path), str(fig_path2)],
    }


def _simulate_week2(
    out_dir: Path,
    *,
    rows: int,
    cols: int,
    n_buses: int,
    time_step_min: int,
    n_evs: int,
    seed: int,
) -> tuple[Week2Summary, Week2Summary]:
    network = build_virtual_traffic_network(rows=rows, cols=cols)
    mapping = build_road_power_mapping(network, n_buses=n_buses)
    cfg = TripChainSimConfig(n_buses=n_buses, time_step_min=time_step_min)

    def run_one(policy: ChargingPolicy) -> Week2Summary:
        rng = np.random.default_rng(seed)
        result = simulate_fleet_charging_load(
            rng,
            network=network,
            mapping=mapping,
            n_evs=n_evs,
            policy=policy,
            cfg=cfg,
        )
        dt_h = time_step_min / 60.0
        total_energy_kwh = float(np.sum(result.p_ev_kw) * dt_h)
        peak_bus_step_kw = float(np.max(result.p_ev_kw)) if result.p_ev_kw.size else 0.0
        total_curve = result.p_ev_kw.sum(axis=0)
        np.save(out_dir / f"week2_p_ev_{policy.value}.npy", result.p_ev_kw)
        return Week2Summary(
            policy=policy.value,
            n_evs=int(n_evs),
            total_energy_kwh=total_energy_kwh,
            peak_bus_step_kw=peak_bus_step_kw,
            total_load_curve_kw=[float(x) for x in total_curve],
        )

    baseline = run_one(ChargingPolicy.BASELINE)
    dispatchable = run_one(ChargingPolicy.DISPATCHABLE)

    # Heatmaps
    for policy in (ChargingPolicy.BASELINE, ChargingPolicy.DISPATCHABLE):
        p_ev_kw = np.load(out_dir / f"week2_p_ev_{policy.value}.npy")
        fig = plt.figure(figsize=(10.2, 5.0), dpi=160)
        ax = fig.add_subplot(1, 1, 1)
        ax.set_title(f"Week2 P_EV heatmap (policy={policy.value}, n={n_evs})")
        im = ax.imshow(p_ev_kw, aspect="auto", origin="lower", interpolation="nearest", cmap="viridis")
        ax.set_xlabel("time step (hour)")
        ax.set_ylabel("bus index (1..33)")
        ax.set_xticks(np.arange(p_ev_kw.shape[1]))
        ax.set_xticklabels([str(int(i)) for i in _hour_axis(p_ev_kw.shape[1], time_step_min=time_step_min)])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="kW")
        fig.tight_layout()
        fig.savefig(out_dir / f"week2_heatmap_{policy.value}.png")
        plt.close(fig)

    # Total load curve
    hours = _hour_axis(len(baseline.total_load_curve_kw), time_step_min=time_step_min)
    fig = plt.figure(figsize=(9.5, 4.8), dpi=160)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(f"Week2 total EV charging load (n={n_evs})")
    ax.plot(hours, baseline.total_load_curve_kw, label="baseline", linewidth=2.0)
    ax.plot(hours, dispatchable.total_load_curve_kw, label="dispatchable", linewidth=2.0)
    ax.set_xlabel("hour")
    ax.set_ylabel("total EV load (kW)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "week2_total_load_curve.png")
    plt.close(fig)

    return baseline, dispatchable


def _run_voltage_history(
    *,
    p_ev_kw: np.ndarray,
    limits: PowerFlowLimits,
    pf_cfg: PowerFlowConfig,
) -> dict[str, object]:
    ieee33 = build_ieee33bw_net()
    min_vm: list[float] = []
    max_line_loading: list[float] = []
    converged_all = True
    violation_step: int | None = None

    for t in range(int(p_ev_kw.shape[1])):
        ieee33.net.load.loc[ieee33.ev_load_indices, "p_mw"] = p_ev_kw[:, t] / 1000.0
        ieee33.net.load.loc[ieee33.ev_load_indices, "q_mvar"] = 0.0

        converged = run_power_flow(ieee33.net, cfg=pf_cfg)
        if not converged:
            converged_all = False
            violation_step = int(t)
            break

        vm = ieee33.net.res_bus.vm_pu.to_numpy(dtype=float, copy=False)
        loading = ieee33.net.res_line.loading_percent.to_numpy(dtype=float, copy=False)
        min_vm_t = float(np.nanmin(vm)) if vm.size else float("nan")
        max_loading_t = float(np.nanmax(loading)) if loading.size else float("nan")
        min_vm.append(min_vm_t)
        max_line_loading.append(max_loading_t)

        if min_vm_t < limits.v_min_pu or min_vm_t > limits.v_max_pu or max_loading_t > limits.max_line_loading_percent:
            violation_step = int(t)
            break

    feasible = converged_all and violation_step is None
    return {
        "feasible": bool(feasible),
        "violation_step": violation_step,
        "min_vm_pu": min_vm,
        "max_line_loading_percent": max_line_loading,
    }


def _simulate_week3(
    out_dir: Path,
    *,
    time_step_min: int,
    n_mc: int,
    confidence: float,
    n_min: int,
    n_max: int,
    v_min: float,
    v_max: float,
    max_line_loading: float,
    seed: int,
) -> tuple[Week3Summary, Week3Summary, dict[str, object]]:
    rng = np.random.default_rng(seed)
    mc_seeds = [int(s) for s in rng.integers(low=0, high=2**31 - 1, size=int(n_mc), dtype=np.int64)]

    sim_cfg = TripChainSimConfig(time_step_min=int(time_step_min), n_buses=33)
    hc_cfg = HostingCapacityConfig(n_mc=int(n_mc), confidence=float(confidence), n_min=int(n_min), n_max=int(n_max))
    limits = PowerFlowLimits(
        v_min_pu=float(v_min),
        v_max_pu=float(v_max),
        max_line_loading_percent=float(max_line_loading),
    )
    pf_cfg = PowerFlowConfig()

    base = find_hosting_capacity(
        rng,
        policy=ChargingPolicy.BASELINE,
        sim_cfg=sim_cfg,
        hc_cfg=hc_cfg,
        limits=limits,
        pf_cfg=pf_cfg,
        mc_seeds=mc_seeds,
    )
    disp = find_hosting_capacity(
        rng,
        policy=ChargingPolicy.DISPATCHABLE,
        sim_cfg=sim_cfg,
        hc_cfg=hc_cfg,
        limits=limits,
        pf_cfg=pf_cfg,
        mc_seeds=mc_seeds,
    )

    base_summary = Week3Summary(
        policy=base.policy.value,
        capacity_evs=int(base.capacity_evs),
        success_rate_at_capacity=float(base.last_check.success_rate),
        worst_min_vm_pu=float(base.last_check.worst_min_vm_pu),
        worst_max_line_loading_percent=float(base.last_check.worst_max_line_loading_percent),
    )
    disp_summary = Week3Summary(
        policy=disp.policy.value,
        capacity_evs=int(disp.capacity_evs),
        success_rate_at_capacity=float(disp.last_check.success_rate),
        worst_min_vm_pu=float(disp.last_check.worst_min_vm_pu),
        worst_max_line_loading_percent=float(disp.last_check.worst_max_line_loading_percent),
    )

    payload: dict[str, object] = {
        "sim_cfg": asdict(sim_cfg),
        "hc_cfg": asdict(hc_cfg),
        "limits": asdict(limits),
        "baseline": asdict(base_summary),
        "dispatchable": asdict(disp_summary),
    }
    (out_dir / "week3_hosting_capacity_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Compare bar chart
    fig = plt.figure(figsize=(7.2, 4.6), dpi=160)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title("Week3 hosting capacity comparison (IEEE-33)")
    policies = ["baseline", "dispatchable"]
    caps = [base_summary.capacity_evs, disp_summary.capacity_evs]
    ax.bar(policies, caps, color=["#4c78a8", "#f58518"])
    for i, c in enumerate(caps):
        ax.text(i, c, str(c), ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("max feasible EV count")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "week3_capacity_compare.png")
    plt.close(fig)

    # One-scenario voltage history near baseline capacity (illustration)
    scen_seed = int(mc_seeds[0])

    # Build explicit scenario P_EV for plotting.
    network = build_virtual_traffic_network(rows=5, cols=5)
    mapping = build_road_power_mapping(network, n_buses=33)
    p_ev_base = simulate_fleet_charging_load(
        np.random.default_rng(scen_seed),
        network=network,
        mapping=mapping,
        n_evs=base_summary.capacity_evs,
        policy=ChargingPolicy.BASELINE,
        cfg=sim_cfg,
    ).p_ev_kw
    p_ev_disp = simulate_fleet_charging_load(
        np.random.default_rng(scen_seed),
        network=network,
        mapping=mapping,
        n_evs=disp_summary.capacity_evs,
        policy=ChargingPolicy.DISPATCHABLE,
        cfg=sim_cfg,
    ).p_ev_kw

    hist_base = _run_voltage_history(p_ev_kw=p_ev_base, limits=limits, pf_cfg=pf_cfg)
    hist_disp = _run_voltage_history(p_ev_kw=p_ev_disp, limits=limits, pf_cfg=pf_cfg)

    hours = _hour_axis(len(hist_base["min_vm_pu"]), time_step_min=time_step_min)
    fig = plt.figure(figsize=(9.5, 4.8), dpi=160)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title("Illustration: minimum bus voltage over time (one scenario)")
    ax.plot(hours, hist_base["min_vm_pu"], label=f"baseline (N={base_summary.capacity_evs})", linewidth=2.0)
    ax.plot(hours, hist_disp["min_vm_pu"], label=f"dispatchable (N={disp_summary.capacity_evs})", linewidth=2.0)
    ax.axhline(limits.v_min_pu, color="red", linestyle="--", linewidth=1.3, label="Vmin limit")
    ax.set_xlabel("hour")
    ax.set_ylabel("min voltage (pu)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "week3_min_voltage_curve.png")
    plt.close(fig)

    payload["illustration"] = {
        "mc_seed": scen_seed,
        "baseline_voltage_history": hist_base,
        "dispatchable_voltage_history": hist_disp,
    }
    (out_dir / "week3_voltage_history.json").write_text(
        json.dumps(payload["illustration"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return base_summary, disp_summary, payload


def main() -> None:
    args = _parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    week1 = _plot_traffic_network_with_mapping(out_dir, rows=args.rows, cols=args.cols, n_buses=args.n_buses)
    w2_base, w2_disp = _simulate_week2(
        out_dir,
        rows=args.rows,
        cols=args.cols,
        n_buses=args.n_buses,
        time_step_min=args.time_step_min,
        n_evs=args.week2_n_evs,
        seed=args.seed,
    )
    w3_base, w3_disp, w3_payload = _simulate_week3(
        out_dir,
        time_step_min=args.time_step_min,
        n_mc=args.n_mc,
        confidence=args.confidence,
        n_min=args.n_min,
        n_max=args.n_max,
        v_min=args.v_min,
        v_max=args.v_max,
        max_line_loading=args.max_line_loading,
        seed=args.seed,
    )

    summary = {
        "week1": week1,
        "week2": {"baseline": asdict(w2_base), "dispatchable": asdict(w2_disp)},
        "week3": {"baseline": asdict(w3_base), "dispatchable": asdict(w3_disp)},
        "figures": sorted([str(p) for p in out_dir.glob("*.png")]),
        "data_files": sorted([str(p) for p in out_dir.glob("*.json")] + [str(p) for p in out_dir.glob("*.npy")]),
        "meta": {"seed": int(args.seed), "time_step_min": int(args.time_step_min)},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
