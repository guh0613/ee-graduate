from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import networkx as nx
import numpy as np

from .ev import ElectricVehicle
from .traffic_network import RoadPowerMapping, TrafficNetwork


class ChargingPolicy(str, Enum):
    """EV charging decision logic."""

    BASELINE = "baseline"
    DISPATCHABLE = "dispatchable"


@dataclass(frozen=True, slots=True)
class TripChainSimConfig:
    """Trip-chain simulation + spatiotemporal charging load configuration."""

    day_minutes: int = 24 * 60
    time_step_min: int = 60
    n_buses: int = 33

    soc_threshold: float = 0.20
    dispatch_radius_km: float = 5.0

    target_soc: float = 0.80
    reserve_soc: float = 0.05

    work_stay_mean_h: float = 8.0
    work_stay_std_h: float = 1.0
    other_stay_mean_h: float = 1.0
    other_stay_std_h: float = 0.5

    def __post_init__(self) -> None:
        if self.day_minutes <= 0:
            raise ValueError("day_minutes must be positive")
        if self.time_step_min <= 0 or self.time_step_min > self.day_minutes:
            raise ValueError("time_step_min must be within (0, day_minutes]")
        if self.n_buses <= 0:
            raise ValueError("n_buses must be positive")
        if not (0.0 <= self.soc_threshold <= 1.0):
            raise ValueError("soc_threshold must be within [0, 1]")
        if self.dispatch_radius_km <= 0:
            raise ValueError("dispatch_radius_km must be positive")
        if not (0.0 <= self.target_soc <= 1.0):
            raise ValueError("target_soc must be within [0, 1]")
        if not (0.0 <= self.reserve_soc <= 1.0):
            raise ValueError("reserve_soc must be within [0, 1]")


class FunctionalZone(str, Enum):
    HOME = "H"
    WORK = "W"
    OTHER = "O"


@dataclass(frozen=True, slots=True)
class TripChain:
    start_node: int
    first_departure_min: int
    stops: tuple[int, ...]
    stop_zones: tuple[FunctionalZone, ...]

    def __post_init__(self) -> None:
        if len(self.stops) != len(self.stop_zones):
            raise ValueError("stops and stop_zones must have the same length")


def _clamp(x: float, low: float, high: float) -> float:
    return low if x < low else high if x > high else x


def shortest_path_by_time(
    network: TrafficNetwork, origin: int, destination: int
) -> tuple[list[int], float]:
    """Return (path_nodes, total_travel_time_min) using Dijkstra on travel_time_min."""
    path = nx.shortest_path(
        network.graph, source=int(origin), target=int(destination), weight="travel_time_min"
    )
    travel_time_min = float(
        nx.shortest_path_length(
            network.graph, source=int(origin), target=int(destination), weight="travel_time_min"
        )
    )
    return [int(n) for n in path], travel_time_min


def shortest_distance_km(network: TrafficNetwork, origin: int, destination: int) -> float:
    """Shortest road distance (km) using Dijkstra on distance_km."""
    return float(
        nx.shortest_path_length(
            network.graph, source=int(origin), target=int(destination), weight="distance_km"
        )
    )


def nodes_within_distance_km(
    network: TrafficNetwork, origin: int, *, radius_km: float
) -> dict[int, float]:
    """All traffic nodes within road distance radius_km of origin, with their distances."""
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    lengths = nx.single_source_dijkstra_path_length(
        network.graph, source=int(origin), cutoff=float(radius_km), weight="distance_km"
    )
    return {int(k): float(v) for k, v in lengths.items()}


def _time_index(t_min: float, *, time_step_min: int, n_steps: int) -> int:
    idx = int(t_min // time_step_min)
    if idx < 0:
        return 0
    if idx >= n_steps:
        return n_steps - 1
    return idx


def _add_charging_load_kw(
    p_ev_kw: np.ndarray,
    *,
    bus_id: int,
    start_min: float,
    duration_min: float,
    power_kw: float,
    time_step_min: int,
    day_minutes: int,
) -> None:
    """Add a constant charging load into a (buses × time_steps) matrix."""
    if duration_min <= 0:
        return
    if power_kw <= 0:
        return

    start = float(_clamp(start_min, 0.0, float(day_minutes)))
    end = float(_clamp(start + float(duration_min), 0.0, float(day_minutes)))
    if end <= start:
        return

    n_steps = p_ev_kw.shape[1]
    bus_idx = int(bus_id) - 1
    if bus_idx < 0 or bus_idx >= p_ev_kw.shape[0]:
        raise ValueError(f"bus_id out of range: {bus_id}")

    start_idx = _time_index(start, time_step_min=time_step_min, n_steps=n_steps)
    end_idx = _time_index(end - 1e-9, time_step_min=time_step_min, n_steps=n_steps)
    for idx in range(start_idx, end_idx + 1):
        slot_start = idx * time_step_min
        slot_end = slot_start + time_step_min
        overlap = max(0.0, min(end, slot_end) - max(start, slot_start))
        if overlap <= 0:
            continue
        p_ev_kw[bus_idx, idx] += float(power_kw) * (overlap / time_step_min)


def _soc_needed_for_distance(ev: ElectricVehicle, distance_km: float) -> float:
    if distance_km <= 0:
        return 0.0
    energy_kwh = ev.consumption_kwh_per_km * float(distance_km)
    return float(energy_kwh / ev.battery_capacity_kwh)


def _charge_duration_min_to_reach_soc(ev: ElectricVehicle, desired_soc: float) -> float:
    desired_soc = float(_clamp(desired_soc, 0.0, 1.0))
    if desired_soc <= ev.soc:
        return 0.0
    delta_soc = desired_soc - ev.soc
    energy_needed_kwh = delta_soc * ev.battery_capacity_kwh
    denom = ev.charging_power_kw * max(1e-9, ev.charging_efficiency)
    return float(60.0 * energy_needed_kwh / denom)


def _choose_dispatchable_charge_node(
    *,
    network: TrafficNetwork,
    mapping: RoadPowerMapping,
    p_ev_kw: np.ndarray,
    current_traffic_node: int,
    now_min: float,
    radius_km: float,
    time_step_min: int,
) -> int:
    lengths = nodes_within_distance_km(network, current_traffic_node, radius_km=radius_km)
    if not lengths:
        return int(current_traffic_node)

    n_steps = p_ev_kw.shape[1]
    idx = _time_index(now_min, time_step_min=time_step_min, n_steps=n_steps)

    best_node = int(current_traffic_node)
    best_key: tuple[float, float, int] | None = None
    for node, dist_km in lengths.items():
        bus = mapping.bus_for_traffic_node(node)
        load_kw = float(p_ev_kw[bus - 1, idx])
        key = (load_kw, dist_km, int(node))
        if best_key is None or key < best_key:
            best_key = key
            best_node = int(node)
    return best_node


def _partition_zones(network: TrafficNetwork) -> dict[FunctionalZone, list[int]]:
    """Deterministic zone partitioning from node x-position (toy setup)."""
    xs = [network.positions_km[n][0] for n in network.positions_km]
    if not xs:
        raise ValueError("network has no positions")
    x_min, x_max = float(min(xs)), float(max(xs))
    if x_max <= x_min:
        x_max = x_min + 1.0

    zones: dict[FunctionalZone, list[int]] = {z: [] for z in FunctionalZone}
    for node, (x, _y) in network.positions_km.items():
        alpha = (float(x) - x_min) / (x_max - x_min)
        if alpha <= 1 / 3:
            zones[FunctionalZone.HOME].append(int(node))
        elif alpha <= 2 / 3:
            zones[FunctionalZone.WORK].append(int(node))
        else:
            zones[FunctionalZone.OTHER].append(int(node))

    for z, nodes in zones.items():
        if not nodes:
            zones[z] = sorted(network.positions_km.keys())
    return {z: sorted(v) for z, v in zones.items()}


def sample_daily_trip_chain(
    rng: np.random.Generator,
    network: TrafficNetwork,
    *,
    mean_depart_hour: float = 8.0,
    std_depart_hour: float = 1.0,
    day_minutes: int = 24 * 60,
) -> TripChain:
    """Sample a simple Home→Work→Other→Home trip chain for one EV."""
    zones = _partition_zones(network)
    start = int(rng.choice(zones[FunctionalZone.HOME]))
    work = int(rng.choice(zones[FunctionalZone.WORK]))
    other = int(rng.choice(zones[FunctionalZone.OTHER]))
    end = int(rng.choice(zones[FunctionalZone.HOME]))

    depart_hour = float(rng.normal(loc=mean_depart_hour, scale=std_depart_hour))
    depart_hour = _clamp(depart_hour, 0.0, 24.0)
    first_departure_min = int(round(depart_hour * 60.0)) % int(day_minutes)

    return TripChain(
        start_node=start,
        first_departure_min=first_departure_min,
        stops=(work, other, end),
        stop_zones=(FunctionalZone.WORK, FunctionalZone.OTHER, FunctionalZone.HOME),
    )


def _sample_stay_minutes(rng: np.random.Generator, zone: FunctionalZone, cfg: TripChainSimConfig) -> int:
    if zone == FunctionalZone.WORK:
        h = float(rng.normal(loc=cfg.work_stay_mean_h, scale=cfg.work_stay_std_h))
        h = _clamp(h, 0.5, 12.0)
        return int(round(h * 60.0))
    if zone == FunctionalZone.OTHER:
        h = float(rng.normal(loc=cfg.other_stay_mean_h, scale=cfg.other_stay_std_h))
        h = _clamp(h, 0.25, 6.0)
        return int(round(h * 60.0))
    return 0


def _drive_edge(ev: ElectricVehicle, *, distance_km: float, next_node: int) -> None:
    ev.drive(distance_km)
    ev.traffic_node = int(next_node)


def _charge_to_soc(
    ev: ElectricVehicle,
    *,
    p_ev_kw: np.ndarray,
    bus_id: int,
    start_min: float,
    desired_soc: float,
    cfg: TripChainSimConfig,
) -> float:
    duration_min = _charge_duration_min_to_reach_soc(ev, desired_soc)
    if duration_min <= 0:
        return 0.0
    _add_charging_load_kw(
        p_ev_kw,
        bus_id=bus_id,
        start_min=start_min,
        duration_min=duration_min,
        power_kw=ev.charging_power_kw,
        time_step_min=cfg.time_step_min,
        day_minutes=cfg.day_minutes,
    )
    ev.start_charging()
    ev.charge(duration_min / 60.0)
    ev.park()
    return duration_min


def _ensure_soc_for_next_hop(
    ev: ElectricVehicle,
    *,
    network: TrafficNetwork,
    mapping: RoadPowerMapping,
    p_ev_kw: np.ndarray,
    now_min: float,
    next_destination: int | None,
    policy: ChargingPolicy,
    cfg: TripChainSimConfig,
) -> float:
    """Detour + charge if SOC is too low.

    Returns extra time spent (detour travel time + charging duration), minutes.
    """
    if next_destination is None:
        return 0.0

    dist_km = shortest_distance_km(network, ev.traffic_node, int(next_destination))
    required_soc = _soc_needed_for_distance(ev, dist_km) + cfg.reserve_soc
    should_charge = ev.soc < cfg.soc_threshold or ev.soc < required_soc
    if not should_charge:
        return 0.0

    if policy == ChargingPolicy.BASELINE:
        station_node = int(ev.traffic_node)
    else:
        station_node = _choose_dispatchable_charge_node(
            network=network,
            mapping=mapping,
            p_ev_kw=p_ev_kw,
            current_traffic_node=ev.traffic_node,
            now_min=now_min,
            radius_km=cfg.dispatch_radius_km,
            time_step_min=cfg.time_step_min,
        )

    detour_time_min = 0.0
    if station_node != ev.traffic_node:
        detour_km = shortest_distance_km(network, ev.traffic_node, station_node)
        if ev.soc < _soc_needed_for_distance(ev, detour_km):
            station_node = int(ev.traffic_node)
        else:
            detour_path = nx.shortest_path(
                network.graph,
                source=int(ev.traffic_node),
                target=int(station_node),
                weight="distance_km",
            )
            for u, v in zip(detour_path, detour_path[1:], strict=False):
                edge = network.graph[int(u)][int(v)]
                detour_time_min += float(edge["travel_time_min"])
                _drive_edge(ev, distance_km=float(edge["distance_km"]), next_node=int(v))

    station_dist_km = shortest_distance_km(network, station_node, int(next_destination))
    station_required_soc = _soc_needed_for_distance(ev, station_dist_km) + cfg.reserve_soc
    desired_soc = min(1.0, max(cfg.target_soc, station_required_soc))
    bus = mapping.bus_for_traffic_node(station_node)
    charge_duration_min = _charge_to_soc(
        ev,
        p_ev_kw=p_ev_kw,
        bus_id=bus,
        start_min=now_min + detour_time_min,
        desired_soc=desired_soc,
        cfg=cfg,
    )
    return detour_time_min + charge_duration_min


def drive_to_destination(
    ev: ElectricVehicle,
    network: TrafficNetwork,
    mapping: RoadPowerMapping,
    p_ev_kw: np.ndarray,
    *,
    destination: int,
    start_min: float,
    policy: ChargingPolicy,
    cfg: TripChainSimConfig,
) -> float:
    """Drive to destination, charging opportunistically if SOC is low.

    Returns the arrival time in minutes.
    """
    now = float(start_min)
    destination = int(destination)

    while ev.traffic_node != destination and now < cfg.day_minutes:
        path, _travel_time = shortest_path_by_time(network, ev.traffic_node, destination)
        if len(path) < 2:
            break

        detoured = False
        for u, v in zip(path, path[1:], strict=False):
            edge = network.graph[int(u)][int(v)]
            now += float(edge["travel_time_min"])
            _drive_edge(ev, distance_km=float(edge["distance_km"]), next_node=int(v))
            if now >= cfg.day_minutes:
                break

            remaining_km = shortest_distance_km(network, ev.traffic_node, destination)
            required_soc = _soc_needed_for_distance(ev, remaining_km) + cfg.reserve_soc
            if ev.soc < cfg.soc_threshold or ev.soc < required_soc:
                extra_time = _ensure_soc_for_next_hop(
                    ev,
                    network=network,
                    mapping=mapping,
                    p_ev_kw=p_ev_kw,
                    now_min=now,
                    next_destination=destination,
                    policy=policy,
                    cfg=cfg,
                )
                now += float(extra_time)
                detoured = True
                break

        if not detoured:
            break

    return min(now, float(cfg.day_minutes))


@dataclass(frozen=True, slots=True)
class FleetSimResult:
    p_ev_kw: np.ndarray
    time_step_min: int
    day_minutes: int

    @property
    def n_steps(self) -> int:
        return int(self.p_ev_kw.shape[1])


def simulate_fleet_charging_load(
    rng: np.random.Generator,
    *,
    network: TrafficNetwork,
    mapping: RoadPowerMapping,
    n_evs: int,
    policy: ChargingPolicy = ChargingPolicy.BASELINE,
    cfg: TripChainSimConfig = TripChainSimConfig(),
    initial_soc_range: tuple[float, float] = (0.1, 0.9),
) -> FleetSimResult:
    """Generate P_EV(bus, time) matrix (kW) from a fleet trip-chain simulation."""
    if n_evs < 0:
        raise ValueError("n_evs must be non-negative")
    if mapping.n_buses != cfg.n_buses:
        raise ValueError("mapping.n_buses must match cfg.n_buses")
    if initial_soc_range[1] < initial_soc_range[0]:
        raise ValueError("initial_soc_range must be (low, high) with low<=high")

    n_steps = int(np.ceil(cfg.day_minutes / cfg.time_step_min))
    p_ev_kw = np.zeros((cfg.n_buses, n_steps), dtype=np.float64)

    for ev_id in range(int(n_evs)):
        chain = sample_daily_trip_chain(rng, network, day_minutes=cfg.day_minutes)
        initial_soc = float(rng.uniform(low=initial_soc_range[0], high=initial_soc_range[1]))
        ev = ElectricVehicle(ev_id=ev_id, soc=initial_soc, traffic_node=chain.start_node)

        now = float(chain.first_departure_min) if chain.first_departure_min > 0 else 0.0
        ev.traffic_node = int(chain.start_node)
        ev.park()

        for i, (stop_node, stop_zone) in enumerate(
            zip(chain.stops, chain.stop_zones, strict=False)
        ):
            now = drive_to_destination(
                ev,
                network,
                mapping,
                p_ev_kw,
                destination=int(stop_node),
                start_min=now,
                policy=policy,
                cfg=cfg,
            )
            if now >= cfg.day_minutes:
                break

            ev.park(int(stop_node))
            next_dest: int | None = int(chain.stops[i + 1]) if i + 1 < len(chain.stops) else None

            stay_min = _sample_stay_minutes(rng, stop_zone, cfg)
            extra_time_min = _ensure_soc_for_next_hop(
                ev,
                network=network,
                mapping=mapping,
                p_ev_kw=p_ev_kw,
                now_min=now,
                next_destination=next_dest,
                policy=policy,
                cfg=cfg,
            )
            now = min(float(cfg.day_minutes), now + max(float(stay_min), float(extra_time_min)))

    return FleetSimResult(p_ev_kw=p_ev_kw, time_step_min=cfg.time_step_min, day_minutes=cfg.day_minutes)

