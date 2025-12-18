## ee-graduate

Prototype for EV trip-chain simulation (traffic side) and distribution-grid hosting-capacity evaluation.

Core modules:

- `ee_graduate/trip_chain.py`: trip-chain + charging-load generation
- `ee_graduate/distribution_grid.py`: IEEE-33 modeling + time-series power flow
- `ee_graduate/hosting_capacity.py`: Monte Carlo + binary-search hosting capacity

Week-named modules under `ee_graduate/week*.py` remain as compatibility wrappers.

### Environment

- Install deps: `uv sync`

### Week1 (virtual road network + mapping + sampling)

- Run: `uv run python scripts/week1_setup.py`

### Week2 (trip-chain + charging load spatiotemporal matrix)

- Baseline (charge at current node): `uv run python scripts/week2_simulation.py --policy baseline --n-evs 200`
- Dispatchable (within radius, pick lowest current bus load): `uv run python scripts/week2_simulation.py --policy dispatchable --n-evs 200`

Outputs a `P_EV` matrix with shape `(n_buses, 24*60/time_step_min)` in kW.

### Week3 (IEEE-33 grid + constraints + hosting capacity)

- Single policy (binary search): `uv run python scripts/week3_hosting_capacity.py --policy baseline --n-mc 20 --n-max 2000`
- Compare baseline vs dispatchable: `uv run python scripts/week3_hosting_capacity.py --compare --n-mc 20 --n-max 2000`
