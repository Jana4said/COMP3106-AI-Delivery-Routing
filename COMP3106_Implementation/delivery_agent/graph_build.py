"""Gets the Ottawa map ready. Downloads it if we don't already have a copy."""

import json
from datetime import date
from pathlib import Path

import networkx as nx
import numpy as np

from delivery_agent.config import (
    DATA_VERSION,
    EAST,
    GRAPH_DIR_NAME,
    NORTH,
    SOUTH,
    SPEED_MPS,
    WEST,
)
from delivery_agent.geo import haversine_m, to_xy, travel_seconds


def graph_paths(root):
    folder = Path(root) / GRAPH_DIR_NAME
    folder.mkdir(parents=True, exist_ok=True)

    return {
        "graph": folder / "ottawa_drive.graphml",
        "meta": folder / "graph_meta.json",
        "centroids": folder / "zone_centroids.npy",
        "episodes": folder / "episodes.json",
        "cache": folder / "osmnx_cache",
    }


def _node_id(node):
    text = str(node)
    return int(text) if text.lstrip("-").isdigit() else node


def _largest_scc(graph):
    # Keep the biggest piece where you can still drive between every corner.
    nodes = max(nx.strongly_connected_components(graph), key=len)
    return graph.subgraph(nodes).copy()


def to_digraph(graph):
    """If two streets go the same way, keep the shorter one."""
    simple = nx.DiGraph()

    for node, data in graph.nodes(data=True):
        simple.add_node(_node_id(node), x=float(data["x"]), y=float(data["y"]))

    for u, v, data in graph.edges(data=True):
        u, v = _node_id(u), _node_id(v)
        if u == v:
            continue

        length = data.get("length")
        if length is None:
            start, end = simple.nodes[u], simple.nodes[v]
            length = haversine_m(start["x"], start["y"], end["x"], end["y"])

        length = float(length)
        if length < 0.5:
            continue

        old = simple.get_edge_data(u, v)
        if old is None or length < old["length"]:
            simple.add_edge(u, v, length=length)

    return simple


def contract_degree2(graph):
    """Squash corners that are just a bend, not a real intersection."""
    graph = graph.copy()
    removed = 0

    changed = True
    while changed:
        changed = False

        for node in list(graph.nodes):
            if graph.in_degree(node) != 1 or graph.out_degree(node) != 1:
                continue

            before = next(graph.predecessors(node))
            after = next(graph.successors(node))

            # Leave dead ends alone. Those still matter.
            if before == after or node in (before, after):
                continue

            length = graph[before][node]["length"] + graph[node][after]["length"]
            old = graph.get_edge_data(before, after)
            if old is None or length < old["length"]:
                graph.add_edge(before, after, length=length)

            graph.remove_node(node)
            removed += 1
            changed = True

    return graph, removed


def add_travel_times(graph):
    for _, _, data in graph.edges(data=True):
        data["length"] = float(data["length"])
        data["travel_time"] = travel_seconds(data["length"])
    return graph


def prepare_graph(raw):
    graph = _largest_scc(to_digraph(raw))
    graph, removed = contract_degree2(graph)
    graph = _largest_scc(graph)
    add_travel_times(graph)

    graph.graph.update(
        degree2_removed=removed,
        data_version=DATA_VERSION,
        license="ODbL",
        source="OpenStreetMap",
        download_date=date.today().isoformat(),
        bbox=f"{SOUTH},{WEST},{NORTH},{EAST}",
    )
    return graph


def download_drive_graph(cache_dir):
    import osmnx as ox

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ox.settings.use_cache = True
    ox.settings.cache_folder = str(cache_dir)
    ox.settings.log_console = False

    return ox.graph_from_bbox(
        (WEST, SOUTH, EAST, NORTH),
        network_type="drive",
        simplify=True,
        retain_all=True,
    )


def _cast_loaded_graph(graph):
    # GraphML saves the ids as text, so turn them back into ints.
    graph = nx.relabel_nodes(graph, {node: _node_id(node) for node in graph})

    for _, data in graph.nodes(data=True):
        data["x"] = float(data["x"])
        data["y"] = float(data["y"])

    for _, _, data in graph.edges(data=True):
        data["length"] = float(data["length"])
        data["travel_time"] = float(data["travel_time"])
        if data.get("zone") not in (None, ""):
            data["zone"] = int(float(data["zone"]))

    return graph


def save_graph(graph, paths, centroids):
    nx.write_graphml(graph, paths["graph"])
    np.save(paths["centroids"], np.asarray(centroids, dtype=float))

    meta = {
        "data_version": DATA_VERSION,
        "download_date": graph.graph.get("download_date"),
        "license": "ODbL",
        "source": "OpenStreetMap via OSMnx",
        "bbox": [SOUTH, WEST, NORTH, EAST],
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "degree2_removed": int(graph.graph.get("degree2_removed", 0)),
        "attribution": "© OpenStreetMap contributors, Open Database License.",
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_graph(paths):
    graph = _cast_loaded_graph(nx.read_graphml(paths["graph"]))
    centroids = np.load(paths["centroids"])
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    return graph, centroids, meta


def cache_is_current(paths):
    if not all(paths[key].exists() for key in ("graph", "centroids", "meta")):
        return False

    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    return int(meta.get("data_version", -1)) == DATA_VERSION


def build_visibility(graph, radius_m):
    """Streets with at least one end close enough to see."""
    nodes = list(graph.nodes)
    lon = [graph.nodes[node]["x"] for node in nodes]
    lat = [graph.nodes[node]["y"] for node in nodes]
    xy = np.column_stack(to_xy(lon, lat))

    edges = list(graph.edges)
    index = {node: i for i, node in enumerate(nodes)}
    starts = np.array([index[u] for u, _ in edges], dtype=int)
    ends = np.array([index[v] for _, v in edges], dtype=int)

    visible = {}
    for node, position in zip(nodes, xy):
        distance_sq = np.sum((xy - position) ** 2, axis=1)
        nearby = distance_sq <= float(radius_m) ** 2
        visible_edges = nearby[starts] | nearby[ends]
        visible[node] = [edges[i] for i in np.flatnonzero(visible_edges)]

    return visible


class StreetData:
    """The street info the planners actually look at."""

    def __init__(self, graph, visibility):
        self.graph = graph
        self.visibility = visibility
        self.nodes = sorted(graph.nodes)
        self.adj = {node: [] for node in self.nodes}
        self.edge_zone = {}
        self.edge_tt = {}
        self.lon = {node: float(graph.nodes[node]["x"]) for node in self.nodes}
        self.lat = {node: float(graph.nodes[node]["y"]) for node in self.nodes}

        for u, v, data in graph.edges(data=True):
            zone = int(data["zone"])
            travel = float(data["travel_time"])
            self.adj[u].append((v, travel, zone))
            self.edge_zone[u, v] = zone
            self.edge_tt[u, v] = travel

        # Same neighbor order every time, so ties don't flip around.
        for neighbors in self.adj.values():
            neighbors.sort(key=lambda edge: edge[0])

    def heuristic(self, goal):
        """Straight-line time to the goal. Doesn't overestimate."""
        distances = haversine_m(
            [self.lon[node] for node in self.nodes],
            [self.lat[node] for node in self.nodes],
            self.lon[goal],
            self.lat[goal],
        )
        return {
            node: float(distance / SPEED_MPS)
            for node, distance in zip(self.nodes, distances)
        }

    def closed_edges(self, zones):
        closed = set(zones)
        return {edge for edge, zone in self.edge_zone.items() if zone in closed}