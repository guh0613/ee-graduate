from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandapower as pp
import pandapower.networks as pn


@dataclass(frozen=True, slots=True)
class PowerFlowLimits:
    v_min_pu: float = 0.95
    v_max_pu: float = 1.05
    max_line_loading_percent: float = 100.0

    def __post_init__(self) -> None:
        if self.v_min_pu <= 0 or self.v_max_pu <= 0:
            raise ValueError("v_min_pu/v_max_pu must be positive")
        if self.v_max_pu < self.v_min_pu:
            raise ValueError("v_max_pu must be >= v_min_pu")
        if self.max_line_loading_percent <= 0:
            raise ValueError("max_line_loading_percent must be positive")


@dataclass(frozen=True, slots=True)
class PowerFlowConfig:
    algorithm: str = "bfsw"
    numba: bool = False


@dataclass(frozen=True, slots=True)
class ConstraintStats:
    converged: bool
    min_vm_pu: float
    max_vm_pu: float
    max_line_loading_percent: float


@dataclass(frozen=True, slots=True)
class IEEE33BWNet:
    net: pp.pandapowerNet
    ev_load_indices: np.ndarray

    @property
    def n_buses(self) -> int:
        return int(len(self.net.bus))


def build_ieee33bw_net(
    *,
    ext_grid_vm_pu: float = 1.04,
    add_ev_loads: bool = True,
) -> IEEE33BWNet:
    """Build an IEEE-33 distribution network model in pandapower."""
    net = pn.case33bw()
    net.ext_grid.loc[:, "vm_pu"] = float(ext_grid_vm_pu)

    ev_load_indices: list[int] = []
    if add_ev_loads:
        for bus_idx in range(int(len(net.bus))):
            ev_load_indices.append(
                pp.create_load(
                    net,
                    bus=int(bus_idx),
                    p_mw=0.0,
                    q_mvar=0.0,
                    name=f"ev_bus_{bus_idx + 1}",
                    in_service=True,
                )
            )

    return IEEE33BWNet(net=net, ev_load_indices=np.asarray(ev_load_indices, dtype=int))


def run_power_flow(net: pp.pandapowerNet, *, cfg: PowerFlowConfig = PowerFlowConfig()) -> bool:
    try:
        pp.runpp(net, algorithm=cfg.algorithm, numba=cfg.numba)
        return bool(getattr(net, "converged", False))
    except pp.LoadflowNotConverged:
        return False


def check_constraints(
    net: pp.pandapowerNet, *, limits: PowerFlowLimits = PowerFlowLimits()
) -> tuple[bool, ConstraintStats]:
    """Check voltage and line loading constraints."""
    converged = bool(getattr(net, "converged", False))
    if not converged:
        stats = ConstraintStats(
            converged=False,
            min_vm_pu=float("nan"),
            max_vm_pu=float("nan"),
            max_line_loading_percent=float("nan"),
        )
        return False, stats

    vm = net.res_bus.vm_pu.to_numpy(dtype=float, copy=False)
    min_vm = float(np.nanmin(vm)) if vm.size else float("nan")
    max_vm = float(np.nanmax(vm)) if vm.size else float("nan")

    loading = net.res_line.loading_percent.to_numpy(dtype=float, copy=False)
    max_loading = float(np.nanmax(loading)) if loading.size else 0.0

    ok = (
        (min_vm >= limits.v_min_pu)
        and (max_vm <= limits.v_max_pu)
        and (max_loading <= limits.max_line_loading_percent)
    )
    return ok, ConstraintStats(
        converged=True,
        min_vm_pu=min_vm,
        max_vm_pu=max_vm,
        max_line_loading_percent=max_loading,
    )


@dataclass(frozen=True, slots=True)
class TimeSeriesResult:
    feasible: bool
    first_violation_step: int | None
    worst_min_vm_pu: float
    worst_max_vm_pu: float
    worst_max_line_loading_percent: float


def run_time_series_power_flow(
    ieee33: IEEE33BWNet,
    *,
    p_ev_kw: np.ndarray,
    limits: PowerFlowLimits = PowerFlowLimits(),
    pf_cfg: PowerFlowConfig = PowerFlowConfig(),
) -> TimeSeriesResult:
    """Run time-series power flow for a given P_EV(bus, time) kW matrix."""
    if p_ev_kw.ndim != 2:
        raise ValueError("p_ev_kw must be a 2D array (buses × time_steps)")
    if p_ev_kw.shape[0] != ieee33.n_buses:
        raise ValueError(
            f"p_ev_kw buses mismatch: got {p_ev_kw.shape[0]}, expected {ieee33.n_buses}"
        )
    if ieee33.ev_load_indices.size != ieee33.n_buses:
        raise ValueError("ieee33.ev_load_indices must have exactly one EV load per bus")

    worst_min_vm = float("inf")
    worst_max_vm = float("-inf")
    worst_max_loading = float("-inf")

    for t in range(int(p_ev_kw.shape[1])):
        p_mw = p_ev_kw[:, t] / 1000.0
        ieee33.net.load.loc[ieee33.ev_load_indices, "p_mw"] = p_mw
        ieee33.net.load.loc[ieee33.ev_load_indices, "q_mvar"] = 0.0

        converged = run_power_flow(ieee33.net, cfg=pf_cfg)
        if not converged:
            return TimeSeriesResult(
                feasible=False,
                first_violation_step=int(t),
                worst_min_vm_pu=float("nan"),
                worst_max_vm_pu=float("nan"),
                worst_max_line_loading_percent=float("nan"),
            )

        ok, stats = check_constraints(ieee33.net, limits=limits)
        worst_min_vm = min(worst_min_vm, stats.min_vm_pu)
        worst_max_vm = max(worst_max_vm, stats.max_vm_pu)
        worst_max_loading = max(worst_max_loading, stats.max_line_loading_percent)
        if not ok:
            return TimeSeriesResult(
                feasible=False,
                first_violation_step=int(t),
                worst_min_vm_pu=float(worst_min_vm),
                worst_max_vm_pu=float(worst_max_vm),
                worst_max_line_loading_percent=float(worst_max_loading),
            )

    return TimeSeriesResult(
        feasible=True,
        first_violation_step=None,
        worst_min_vm_pu=float(worst_min_vm if worst_min_vm != float("inf") else float("nan")),
        worst_max_vm_pu=float(worst_max_vm if worst_max_vm != float("-inf") else float("nan")),
        worst_max_line_loading_percent=float(
            worst_max_loading if worst_max_loading != float("-inf") else float("nan")
        ),
    )

