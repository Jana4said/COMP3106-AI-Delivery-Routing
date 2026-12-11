"""Builds the 300 trips and keeps the same ones for every planner."""

import json

import numpy as np

from delivery_agent.config import (
    CLOSURE_TYPES,
    DATA_VERSION,
    MIN_TRIP_S,
    N_ZONES,
    RADII_M,
    SLACKS,
)
from delivery_agent.search import astar


SPLITS = ("development", "validation", "test")


def experiment_cells():
    """Every mix of closure type, slack, and sensor radius."""
    return [
        (closure_type, float(slack), float(radius))
        for closure_type in CLOSURE_TYPES
        for slack in SLACKS
        for radius in RADII_M
    ]


def assign_splits(episodes, n_per_cell, seed):
    """Dev, validation, and test. Balanced inside each cell."""
    if len(episodes) % n_per_cell != 0:
        raise ValueError("episode count is not a whole number of cells")

    rng = np.random.default_rng(seed + 1)
    n_cells = len(episodes) // n_per_cell

    for cell in range(n_cells):
        # Keep the splits as even as possible.
        base, remainder = divmod(n_per_cell, 3)
        counts = [base, base, base]

        for offset in range(remainder):
            counts[(cell + offset) % 3] += 1

        labels = []
        for split, count in zip(SPLITS, counts):
            labels.extend([split] * count)

        rng.shuffle(labels)

        start = cell * n_per_cell
        for offset, label in enumerate(labels):
            episodes[start + offset]["split"] = label


def _sample_zones(rng, closure_type, zone_model):
    """Draw the closed zones from the prior for this closure type."""
    if closure_type == "nothing":
        return []

    if closure_type == "single":
        return [int(rng.integers(0, N_ZONES))]

    # Choose a pair using the prior probabilities.
    pair_prior = zone_model.prior[1 + N_ZONES:]
    pair_prior = pair_prior / pair_prior.sum()

    index = int(rng.choice(len(pair_prior), p=pair_prior))
    zones = zone_model.hypotheses[1 + N_ZONES + index]

    return sorted(int(zone) for zone in zones)


def _as_id(node):
    """NumPy ints don't match the graph keys, so cast them."""
    if isinstance(node, np.integer):
        return int(node)
    return node


def _sample_trip(rng, street, min_time, max_tries=2500):
    """Keep sampling until the normal drive is at least 4 minutes."""
    nodes = street.nodes
    longest = 0.0

    for attempt in range(1, max_tries + 1):
        start, goal = rng.choice(nodes, size=2, replace=False)
        start, goal = _as_id(start), _as_id(goal)

        heuristic = street.heuristic(goal)

        # Find the normal travel time with A*.
        _path, _expanded, cost = astar(
            street.adj,
            start,
            goal,
            heuristic,
            lambda u, v, travel_time, zone: travel_time,
        )

        if cost is not None:
            longest = max(longest, float(cost))

            if cost >= min_time:
                return start, goal, float(cost)

        if attempt % 400 == 0:
            print(
                f"    still sampling a trip of at least {min_time:.0f}s "
                f"(best so far {longest:.0f}s, try {attempt})",
                flush=True,
            )

    raise RuntimeError(
        f"no start-goal pair reached {min_time:.0f}s in {max_tries} draws; "
        f"longest path found was {longest:.0f}s"
    )


def generate_episodes(
    street, zone_model, n_per_cell, seed, min_time=MIN_TRIP_S
):
    """One fixed list. Every planner gets these same trips."""
    rng = np.random.default_rng(seed)
    episodes = []

    for closure_type, slack, radius in experiment_cells():
        print(
            f"  sampling {closure_type}, slack {slack}, "
            f"radius {radius:.0f} m",
            flush=True,
        )

        for _ in range(n_per_cell):
            start, goal, normal_time = _sample_trip(
                rng, street, min_time
            )
            zones = _sample_zones(rng, closure_type, zone_model)

            episodes.append({
                "id": len(episodes),
                "split": None,
                "cell": f"{closure_type}|{slack}|{int(radius)}",
                "closure_type": closure_type,
                "slack": slack,
                "radius_m": radius,
                "start": start,
                "goal": goal,
                "normal_time_s": normal_time,
                "deadline_s": normal_time * slack,
                "closed_zones": zones,
            })

    assign_splits(episodes, n_per_cell, seed)
    return episodes


def save_episodes(path, episodes, seed, n_per_cell):
    """Save the trips so the next run doesn't resample them."""
    payload = {
        "data_version": DATA_VERSION,
        "seed": seed,
        "n_per_cell": n_per_cell,
        "min_trip_s": MIN_TRIP_S,
        "episodes": episodes,
    }

    path.write_text(json.dumps(payload), encoding="utf-8")


def load_episodes(path, seed, n_per_cell):
    """Load the saved trips if the seed and version still match."""
    if not path.exists():
        return None

    payload = json.loads(path.read_text(encoding="utf-8"))

    if int(payload.get("data_version", -1)) != DATA_VERSION:
        return None

    if int(payload.get("seed", -1)) != int(seed):
        return None

    if int(payload.get("n_per_cell", -1)) != int(n_per_cell):
        return None

    return payload["episodes"]