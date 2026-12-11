"""Plots for the report. Nothing fancy."""

import matplotlib

matplotlib.use("Agg")  # just save the png, no popup window

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from delivery_agent.geo import to_xy


def _point(graph, node):
    """Where this corner is, in meters."""
    data = graph.nodes[node]
    x, y = to_xy(data["x"], data["y"])
    return float(x), float(y)


def _street_segments(graph):
    return [(_point(graph, u), _point(graph, v)) for u, v in graph.edges]


def _format_map(axis, title):
    axis.autoscale()
    axis.set(title=title, xlabel="east (m)", ylabel="north (m)", aspect="equal")


def _save(figure, path):
    figure.savefig(path, dpi=140)
    plt.close(figure)


def plot_zones(graph, path):
    figure, axis = plt.subplots(figsize=(8, 8), layout="tight")
    zones = [int(data.get("zone", 0)) for _, _, data in graph.edges(data=True)]
    streets = LineCollection(_street_segments(graph), cmap="tab20", linewidths=0.6)
    streets.set_array(np.asarray(zones))

    axis.add_collection(streets)
    _format_map(axis, "16 zones from k-means on street midpoints")
    figure.colorbar(streets, ax=axis, label="zone")
    _save(figure, path)


def plot_comparison(summaries, path):
    figure, (on_time, regret) = plt.subplots(1, 2, figsize=(10, 4.2), layout="tight")
    names = [row["name"] for row in summaries]

    on_time.bar(names, [row["on_time_rate"] for row in summaries], color="#2c7fb8")
    on_time.set(title="Test episodes", ylabel="on-time rate", ylim=(0, 1))

    regret.bar(names, [row["mean_regret_s"] for row in summaries], color="#d95f0e")
    regret.set(title="Against omniscient A*", ylabel="mean regret (s)")

    for axis in (on_time, regret):
        axis.tick_params(axis="x", rotation=20)

    _save(figure, path)


def plot_validation(grids, path):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")

    for axis, (policy, rows) in zip(axes, grids.items()):
        lambdas = sorted({row["lambda"] for row in rows})
        thetas = sorted({row["theta"] for row in rows})
        scores = {(row["lambda"], row["theta"]): row["on_time_rate"] for row in rows}
        grid = [[scores.get((lam, theta), 0) for theta in thetas] for lam in lambdas]

        image = axis.imshow(grid, vmin=0, vmax=1, cmap="viridis")
        axis.set(title=policy, xlabel="θ", ylabel="λ")
        axis.set_xticks(range(len(thetas)), [f"{theta:g}" for theta in thetas])
        axis.set_yticks(range(len(lambdas)), [f"{lam:g}" for lam in lambdas])

        for i, row in enumerate(grid):
            for j, score in enumerate(row):
                axis.text(j, i, f"{score:.2f}", ha="center", va="center", color="white")

    figure.colorbar(image, ax=axes, fraction=0.046, label="validation on-time rate")
    _save(figure, path)


def plot_episode(graph, episode, trajectories, closed_edges, path, title):
    figure, axis = plt.subplots(figsize=(8, 8), layout="tight")

    # closed streets in red
    colors = [
        "#c0392b" if edge in closed_edges else "#d5d8dc"
        for edge in graph.edges
    ]
    streets = LineCollection(_street_segments(graph), colors=colors, linewidths=0.7)
    axis.add_collection(streets)

    for name, color in (("reactive", "#2471a3"), ("correlated", "#e67e22")):
        points = [_point(graph, node) for node in trajectories[name]]
        xs, ys = zip(*points) if points else ([], [])
        axis.plot(xs, ys, color=color, linewidth=2.2, label=name, zorder=3)

    for label, marker in (("start", "o"), ("goal", "*")):
        x, y = _point(graph, episode[label])
        axis.scatter(x, y, marker=marker, s=80, color="black", label=label, zorder=4)

    _format_map(axis, title)
    axis.legend(loc="best")
    _save(figure, path)