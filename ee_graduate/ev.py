from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EVState(str, Enum):
    DRIVING = "driving"
    PARKED = "parked"
    CHARGING = "charging"


@dataclass(slots=True)
class ElectricVehicle:
    ev_id: int
    soc: float
    traffic_node: int
    state: EVState = EVState.PARKED
    battery_capacity_kwh: float = 50.0
    consumption_kwh_per_km: float = 0.18
    charging_power_kw: float = 7.0
    charging_efficiency: float = 0.92
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.battery_capacity_kwh <= 0:
            raise ValueError("battery_capacity_kwh must be positive")
        if self.consumption_kwh_per_km <= 0:
            raise ValueError("consumption_kwh_per_km must be positive")
        if self.charging_power_kw <= 0:
            raise ValueError("charging_power_kw must be positive")
        if not (0.0 <= self.charging_efficiency <= 1.0):
            raise ValueError("charging_efficiency must be within [0, 1]")
        self.soc = float(self.soc)
        self.set_soc(self.soc)

    def set_soc(self, soc: float) -> None:
        if not (0.0 <= soc <= 1.0):
            raise ValueError("soc must be within [0, 1]")
        self.soc = float(soc)

    def drive(self, distance_km: float) -> None:
        if distance_km < 0:
            raise ValueError("distance_km must be non-negative")
        energy_used_kwh = self.consumption_kwh_per_km * distance_km
        delta_soc = energy_used_kwh / self.battery_capacity_kwh
        self.soc = max(0.0, self.soc - delta_soc)
        self.state = EVState.DRIVING

    def park(self, traffic_node: int | None = None) -> None:
        if traffic_node is not None:
            self.traffic_node = int(traffic_node)
        self.state = EVState.PARKED

    def start_charging(self) -> None:
        self.state = EVState.CHARGING

    def charge(self, duration_h: float) -> float:
        if duration_h < 0:
            raise ValueError("duration_h must be non-negative")
        if self.state != EVState.CHARGING:
            raise RuntimeError("vehicle must be in CHARGING state to charge()")
        energy_added_kwh = self.charging_power_kw * duration_h * self.charging_efficiency
        delta_soc = energy_added_kwh / self.battery_capacity_kwh
        old_soc = self.soc
        self.soc = min(1.0, self.soc + delta_soc)
        return self.soc - old_soc

