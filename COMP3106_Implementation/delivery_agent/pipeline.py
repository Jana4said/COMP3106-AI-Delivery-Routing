"""Runs the whole thing. Tune on validation, then score the test set once."""

import argparse
import csv
import json
from pathlib import Path

from delivery_agent.belief import build_zone_model, independent_prior
from delivery_agent.config import (
    DATA_VERSION,
    LAMBDAS,
    N_PER_CELL,
    N_ZONES,
    RADII_M,
    RESULTS_DIR_NAME,
    SEED,
    THETAS,
)
from delivery_agent.episodes import generate_episodes, load_episodes, save_episodes
from delivery_agent.evaluate import (
    breakdown,
    omniscient_references,
    run_episodes,
    sanity_check_reactive_limit,
    select_parameters,
    summarize,
)
from delivery_agent.graph_build import (
    StreetData,
    build_visibility,
    cache_is_current,
    download_drive_graph,
    graph_paths,
    load_graph,
    prepare_graph,
    save_graph,
)
from delivery_agent.planners import charged_time
from delivery_agent.plots import plot_comparison, plot_episode, plot_validation, plot_zones
from delivery_agent.zones import assign_zones

ROOT = Path(__file__).resolve().parents[1]
RISK_POLICIES = ("independent", "correlated")
POLICIES = ("static", "reactive", *RISK_POLICIES)


def parse_args():
    parser = argparse.ArgumentParser(description="Run the Ottawa routing study.")
    parser.add_argument("--quick", action="store_true", help="Run one episode per cell.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the map and episodes.")
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def get_map(paths, seed, rebuild):
    if not rebuild and cache_is_current(paths):
        print("Loading the saved Ottawa map.", flush=True)
        return load_graph(paths)

    print("Preparing the Ottawa map with OSMnx.", flush=True)
    graph = prepare_graph(download_drive_graph(paths["cache"]))
    centroids = assign_zones(graph, seed)
    meta = save_graph(graph, paths, centroids)
    return graph, centroids, meta


def get_episodes(path, street, model, count, seed, rebuild):
    if not rebuild:
        episodes = load_episodes(path, seed, count)
        if episodes is not None:
            return episodes

    episodes = generate_episodes(street, model, count, seed)
    save_episodes(path, episodes, seed, count)
    return episodes


def tune_policies(street, validation, model, pi0):
    """Pick lambda and theta here. Test episodes stay untouched."""
    _, references = omniscient_references(street, validation, model, pi0)
    settings, grids = {}, {}

    for name in RISK_POLICIES:
        best, grids[name] = select_parameters(
            street, validation, name, model, pi0, references
        )
        settings[name] = {"lambda": best["lambda"], "theta": best["theta"]}
        print(f"Frozen {name} settings: {settings[name]}", flush=True)

    return settings, grids


def summarize_policies(runs, episodes, references, settings):
    return [
        {
            "name": name,
            **summarize(runs[name], episodes, references),
            **settings.get(name, {}),
        }
        for name in POLICIES
    ]


def compare_to_correlated(summaries):
    by_name = {row["name"]: row for row in summaries}
    correlated = by_name["correlated"]
    gaps = {}

    for name in ("reactive", "independent"):
        prefix = f"correlated_minus_{name}"
        gaps[f"{prefix}_on_time"] = (
            correlated["on_time_rate"] - by_name[name]["on_time_rate"]
        )
        gaps[f"{prefix}_regret_s"] = (
            correlated["mean_regret_s"] - by_name[name]["mean_regret_s"]
        )

    return gaps


def print_results(title, summaries, gaps):
    print(f"\n{title}")
    for row in summaries:
        print(
            f"{row['name']}: {row['on_time_rate']:.1%} on time, "
            f"{row['mean_regret_s']:.1f} s regret, "
            f"{row['mean_nodes_expanded']:.1f} nodes, "
            f"{row['mean_replans']:.2f} replans"
        )

    for name in ("reactive", "independent"):
        prefix = f"correlated_minus_{name}"
        on_time = 100 * gaps[f"{prefix}_on_time"]
        regret = gaps[f"{prefix}_regret_s"]
        print(f"Correlated vs. {name}: {on_time:+.1f} points, {regret:+.1f} s regret.")


def write_episode_csv(path, episodes, runs, references):
    episode_fields = (
        "id", "closure_type", "slack", "radius_m", "deadline_s", "normal_time_s"
    )
    metrics = ("success", "charged_s", "regret_s", "expanded", "replans")
    fields = [*episode_fields, "closed_zones", "omniscient_time_s"]
    fields += [f"{name}_{metric}" for name in POLICIES for metric in metrics]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for i, (episode, reference) in enumerate(zip(episodes, references)):
            row = {field: episode[field] for field in episode_fields}
            row["closed_zones"] = " ".join(map(str, episode["closed_zones"]))
            row["omniscient_time_s"] = reference

            for name in POLICIES:
                result = runs[name][i]
                charged = charged_time(result, episode["deadline_s"])
                values = (
                    int(result.success), charged, charged - reference,
                    result.nodes_expanded, result.replans,
                )
                for metric, value in zip(metrics, values):
                    row[f"{name}_{metric}"] = value

            writer.writerow(row)


def save_demos(figures, street, episodes, runs):
    """One trip where the detour helps, and one where the routes match."""
    picks = {"diverts": None, "same_route": None}
    best_gain = 0

    for i, episode in enumerate(episodes):
        if not episode["closed_zones"]:
            continue

        reactive = runs["reactive"][i]
        correlated = runs["correlated"][i]

        if reactive.trajectory == correlated.trajectory:
            if reactive.success and correlated.success and picks["same_route"] is None:
                picks["same_route"] = i
        elif correlated.success:
            # Same deadline for both, so this is just who wasted less time.
            deadline = episode["deadline_s"]
            gain = charged_time(reactive, deadline) - charged_time(correlated, deadline)
            if gain > best_gain:
                best_gain = gain
                picks["diverts"] = i

    titles = {
        "diverts": "The correlated planner takes a different route",
        "same_route": "Both planners take the same route",
    }
    demos = {}

    for key, i in picks.items():
        if i is None:
            demos[key] = None
            continue

        episode = episodes[i]
        plot_episode(
            street.graph,
            episode,
            {name: runs[name][i].trajectory for name in ("reactive", "correlated")},
            street.closed_edges(episode["closed_zones"]),
            figures / f"demo_{key}.png",
            titles[key],
        )
        demos[key] = {
            "test_index": i,
            "episode_id": episode["id"],
            "closed_zones": episode["closed_zones"],
            "reactive_time_s": runs["reactive"][i].raw_time,
            "correlated_time_s": runs["correlated"][i].raw_time,
        }

    return demos


def main():
    args = parse_args()
    suffix = "_quick" if args.quick else ""
    count = 1 if args.quick else N_PER_CELL
    paths = graph_paths(ROOT)
    results_dir = ROOT / RESULTS_DIR_NAME
    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    graph, centroids, meta = get_map(paths, args.seed, args.rebuild)
    model = build_zone_model(centroids)
    expected = 1 + N_ZONES + N_ZONES * (N_ZONES - 1) // 2
    if model.n_hypotheses != expected or abs(model.prior.sum() - 1) > 1e-8:
        raise RuntimeError("The zone prior is invalid.")

    visibility = {radius: build_visibility(graph, radius) for radius in RADII_M}
    street = StreetData(graph, visibility)
    pi0 = independent_prior(model, street.edge_zone.values())
    if pi0 >= min(THETAS):
        raise RuntimeError("The shared prior is too high for the threshold grid.")

    episode_path = paths["episodes"].with_name(f"episodes{suffix}.json")
    episodes = get_episodes(episode_path, street, model, count, args.seed, args.rebuild)
    splits = {"development": [], "validation": [], "test": []}
    for episode in episodes:
        splits[episode["split"]].append(episode)

    sanity_check_reactive_limit(
        street, splits["development"], model, pi0, limit=5
    )
    settings, grids = tune_policies(street, splits["validation"], model, pi0)

    # Settings are frozen now. Test set gets one pass.
    test = splits["test"]
    omniscient, references = omniscient_references(street, test, model, pi0)
    runs = {}

    for name in POLICIES:
        params = settings.get(name, {})
        runs[name] = run_episodes(
            street, test, name, model, pi0,
            lam=params.get("lambda", 0.0),
            theta=params.get("theta", 1.0),
            label=name,
        )

    summaries = summarize_policies(runs, test, references, settings)
    omni_summary = summarize(omniscient, test, references)
    gaps = compare_to_correlated(summaries)
    print_results("All test episodes", [{"name": "omniscient", **omni_summary}, *summaries], gaps)

    # Some closures block the goal completely. Pull those out.
    reachable = [i for i, result in enumerate(omniscient) if result.path_exists]
    reachable_summaries = summarize_policies(
        {name: [runs[name][i] for i in reachable] for name in POLICIES},
        [test[i] for i in reachable],
        [references[i] for i in reachable],
        settings,
    )
    reachable_gaps = compare_to_correlated(reachable_summaries)
    if reachable:
        print_results(
            f"Test episodes with an open route ({len(reachable)}/{len(test)})",
            reachable_summaries,
            reachable_gaps,
        )

    write_episode_csv(results_dir / f"test_episodes{suffix}.csv", test, runs, references)
    plot_zones(graph, figures / "zones.png")
    plot_comparison(summaries, figures / "test_comparison.png")
    plot_validation(grids, figures / "validation_grid.png")
    demos = save_demos(figures, street, test, runs)

    summary = {
        "data_version": DATA_VERSION,
        "seed": args.seed,
        "quick": args.quick,
        "n_test": len(test),
        "pi0": pi0,
        "map": meta,
        "frozen_parameters": settings,
        "validation_grid": grids,
        "omniscient": omni_summary,
        "policies": summaries,
        "gaps": gaps,
        "reachable_n": len(reachable),
        "reachable_policies": reachable_summaries,
        "reachable_gaps": reachable_gaps,
        "breakdown": {
            name: breakdown(test, runs[name], references)
            for name in ("reactive", *RISK_POLICIES)
        },
        "parameter_grid": {"lambda": list(LAMBDAS), "theta": list(THETAS)},
        "demos": demos,
    }
    path = results_dir / f"test_summary{suffix}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()