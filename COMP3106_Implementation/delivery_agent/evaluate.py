"""Run the episodes and add up on-time rate, regret, and search effort."""

import numpy as np

from delivery_agent.belief import CorrelatedBelief, IndependentBelief
from delivery_agent.config import LAMBDAS, THETAS
from delivery_agent.planners import charged_time, reference_time, run_policy


def _belief_for(policy, zone_model, pi0):
    """Correlated or independent. The other policies don't need a belief."""
    if policy == "correlated":
        return CorrelatedBelief(zone_model)

    if policy == "independent":
        return IndependentBelief(pi0)

    return None


def run_episodes(
    street, episodes, policy, zone_model, pi0,
    lam=0.0, theta=1.0, label=""
):
    """Same episodes for whoever we pass in."""
    belief = _belief_for(policy, zone_model, pi0)
    results = []
    total = len(episodes)

    for index, episode in enumerate(episodes, start=1):
        heuristic = street.heuristic(episode["goal"])
        closed = street.closed_edges(episode["closed_zones"])
        visible = street.visibility.get(episode["radius_m"], {})

        result = run_policy(
            policy,
            street.adj,
            heuristic,
            street.edge_tt,
            street.edge_zone,
            episode["start"],
            episode["goal"],
            closed,
            episode["deadline_s"],
            visible,
            belief=belief,
            lam=lam,
            theta=theta,
        )

        results.append(result)

        if label and (index % 25 == 0 or index == total):
            print(f"    {label} {index}/{total}", flush=True)

    return results


def summarize(results, episodes, references):
    """On-time rate, mean regret, and how hard the search worked."""
    on_time = []
    regrets = []

    for result, episode, reference in zip(results, episodes, references):
        on_time.append(1.0 if result.success else 0.0)

        regret = charged_time(result, episode["deadline_s"]) - reference
        regrets.append(regret)

    return {
        "n": len(results),
        "on_time_rate": float(np.mean(on_time) if on_time else 0.0),
        "mean_regret_s": float(np.mean(regrets) if regrets else 0.0),
        "mean_nodes_expanded": float(
            np.mean([r.nodes_expanded for r in results]) if results else 0.0
        ),
        "mean_replans": float(
            np.mean([r.replans for r in results]) if results else 0.0
        ),
    }


def omniscient_references(street, episodes, zone_model, pi0):
    """The all-knowing route. Regret is measured against this."""
    results = run_episodes(
        street, episodes, "omniscient", zone_model, pi0, label="omniscient"
    )

    references = [
        reference_time(result, episode["deadline_s"])
        for result, episode in zip(results, episodes)
    ]

    return results, references


def select_parameters(street, episodes, policy, zone_model, pi0, references):
    """Best on-time rate wins. Tie goes to lower regret."""
    best = None
    grid = []

    for lam in LAMBDAS:
        for theta in THETAS:
            label = f"{policy} λ={lam:g} θ={theta:g}"
            print(f"  validation {label}", flush=True)

            results = run_episodes(
                street,
                episodes,
                policy,
                zone_model,
                pi0,
                lam=lam,
                theta=theta,
                label=label,
            )

            summary = summarize(results, episodes, references)
            row = {
                "policy": policy,
                "lambda": lam,
                "theta": theta,
                **summary,
            }
            grid.append(row)

            # Higher on-time rate is better. If tied, lower regret wins.
            rank = (
                -row["on_time_rate"],
                row["mean_regret_s"],
                lam,
                theta,
            )

            if best is None or rank < best[0]:
                best = (rank, row)

            print(
                f"    on-time {row['on_time_rate']:.3f}  "
                f"regret {row['mean_regret_s']:.1f}s",
                flush=True,
            )

    return best[1], grid


def breakdown(episodes, results, references):
    """Break the results down by closure type, slack, and sensor radius."""
    buckets = {
        "closure_type": {},
        "slack": {},
        "radius_m": {},
    }

    for episode, result, reference in zip(episodes, results, references):
        regret = charged_time(result, episode["deadline_s"]) - reference

        keys = {
            "closure_type": episode["closure_type"],
            "slack": episode["slack"],
            "radius_m": episode["radius_m"],
        }

        for name, key in keys.items():
            bucket = buckets[name].setdefault(
                key, {"on_time": [], "regret": []}
            )

            bucket["on_time"].append(1.0 if result.success else 0.0)
            bucket["regret"].append(regret)

    report = {}

    for name, grouped in buckets.items():
        report[name] = {}

        for key, values in grouped.items():
            report[name][str(key)] = {
                "n": len(values["on_time"]),
                "on_time_rate": float(np.mean(values["on_time"])),
                "mean_regret_s": float(np.mean(values["regret"])),
            }

    return report


def sanity_check_reactive_limit(
    street, episodes, zone_model, pi0, limit=5
):
    """lambda = 0 and theta = 1 on the independent belief should match reactive."""
    sample = episodes[:limit]

    if not sample:
        return

    reactive = run_episodes(
        street, sample, "reactive", zone_model, pi0
    )

    independent = run_episodes(
        street,
        sample,
        "independent",
        zone_model,
        pi0,
        lam=0.0,
        theta=1.0,
    )

    for index, (left, right) in enumerate(zip(reactive, independent)):
        if (
            left.trajectory != right.trajectory
            or abs(left.raw_time - right.raw_time) > 1e-4
        ):
            raise RuntimeError(
                "independent belief with λ=0 and θ=1 diverged from "
                f"reactive A* on development episode index {index}"
            )

    print(
        f"  sanity check passed on {len(sample)} development episodes",
        flush=True,
    )