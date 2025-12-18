from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import networkx as nx
import numpy as np


@dataclass(frozen=True, slots=True)
class TrafficNetwork:
    graph: nx.Graph
    positions_km: dict[int, tuple[float, float]]

    @property
    def n_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def n_edges(self) -> int:
        return self.graph.number_of_edges()


def build_virtual_traffic_network(
    *,
    rows: int = 5,
    cols: int = 5,
    spacing_km: float = 1.0,
    speed_kmph: float = 30.0,
) -> TrafficNetwork:
    """Build a small virtual traffic network (20–30 nodes by default).

    Week1 requirement: build a 20–30 node graph as a toy traffic road network.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("rows/cols must be positive")
    if spacing_km <= 0:
        raise ValueError("spacing_km must be positive")
    if speed_kmph <= 0:
        raise ValueError("speed_kmph must be positive")

    graph = nx.Graph()
    positions_km: dict[int, tuple[float, float]] = {}

    def node_id(r: int, c: int) -> int:
        return r * cols + c

    for r in range(rows):
        for c in range(cols):
            nid = node_id(r, c)
            x = c * spacing_km
            y = r * spacing_km
            graph.add_node(nid)
            positions_km[nid] = (x, y)
            graph.nodes[nid]["pos_km"] = (x, y)

    def add_edge(a: int, b: int) -> None:
        xa, ya = positions_km[a]
        xb, yb = positions_km[b]
        distance_km = float(((xa - xb) ** 2 + (ya - yb) ** 2) ** 0.5)
        travel_time_min = 60.0 * distance_km / speed_kmph
        graph.add_edge(a, b, distance_km=distance_km, travel_time_min=travel_time_min)

    for r in range(rows):
        for c in range(cols):
            nid = node_id(r, c)
            if r + 1 < rows:
                add_edge(nid, node_id(r + 1, c))
            if c + 1 < cols:
                add_edge(nid, node_id(r, c + 1))

    return TrafficNetwork(graph=graph, positions_km=positions_km)


@dataclass(frozen=True, slots=True)
class RoadPowerMapping:
    """Map each traffic node to exactly one distribution-grid node (bus)."""

    traffic_to_bus: dict[int, int]
    n_buses: int = 33

    def __post_init__(self) -> None:
        if self.n_buses <= 0:
            raise ValueError("n_buses must be positive")
        for traffic_node, bus in self.traffic_to_bus.items():
            if bus < 1 or bus > self.n_buses:
                raise ValueError(
                    f"bus id out of range: traffic_node={traffic_node} bus={bus} n_buses={self.n_buses}"
                )

    def bus_for_traffic_node(self, traffic_node: int) -> int:
        return self.traffic_to_bus[int(traffic_node)]

    def as_matrix(self, *, traffic_nodes: list[int] | None = None) -> np.ndarray:
        """One-hot matrix M where M[i, j] = 1 means traffic_node_i maps to bus (j+1)."""
        if traffic_nodes is None:
            traffic_nodes = sorted(self.traffic_to_bus.keys())
        matrix = np.zeros((len(traffic_nodes), self.n_buses), dtype=np.int8)
        for i, traffic_node in enumerate(traffic_nodes):
            bus = self.bus_for_traffic_node(traffic_node)
            matrix[i, bus - 1] = 1
        return matrix

    def to_json(self) -> str:
        payload = {
            "n_buses": self.n_buses,
            "traffic_to_bus": {str(k): int(v) for k, v in sorted(self.traffic_to_bus.items())},
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @staticmethod
    def from_json(text: str) -> "RoadPowerMapping":
        payload = json.loads(text)
        n_buses = int(payload["n_buses"])
        traffic_to_bus = {int(k): int(v) for k, v in payload["traffic_to_bus"].items()}
        return RoadPowerMapping(traffic_to_bus=traffic_to_bus, n_buses=n_buses)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "RoadPowerMapping":
        return RoadPowerMapping.from_json(Path(path).read_text(encoding="utf-8"))


def build_road_power_mapping(
    network: TrafficNetwork,
    *,
    n_buses: int = 33,
) -> RoadPowerMapping:
    """Build a simple, deterministic road→grid mapping matrix.

    define which grid node serves each traffic node.
    For the prototype, each traffic node is mapped to a unique (or wrapped) bus id.
    """
    if n_buses <= 0:
        raise ValueError("n_buses must be positive")

    traffic_nodes = sorted(network.graph.nodes)
    traffic_to_bus = {int(tn): (i % n_buses) + 1 for i, tn in enumerate(traffic_nodes)}
    return RoadPowerMapping(traffic_to_bus=traffic_to_bus, n_buses=n_buses)

