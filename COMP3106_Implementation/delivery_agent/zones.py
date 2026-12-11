"""k-means on the middle of each street. Ends up with 16 zones."""

from sklearn.cluster import KMeans

from delivery_agent.config import N_ZONES, SEED
from delivery_agent.geo import to_xy


def assign_zones(graph, seed=SEED):
    """Label each street with a zone. Centers come back in meters."""
    edges = list(graph.edges)
    if len(edges) < N_ZONES:
        raise ValueError(f"Need at least {N_ZONES} streets, found {len(edges)}.")

    # Cluster on the middle of the street, not the corners.
    midpoints = []
    for u, v in edges:
        start, end = graph.nodes[u], graph.nodes[v]
        lon = (start["x"] + end["x"]) / 2
        lat = (start["y"] + end["y"]) / 2
        x, y = to_xy(lon, lat)
        midpoints.append((float(x), float(y)))

    model = KMeans(n_clusters=N_ZONES, random_state=seed, n_init=10)
    labels = model.fit_predict(midpoints)
    if len(set(labels)) != N_ZONES:
        raise RuntimeError("K-means left a zone empty.")

    for edge, zone, (x, y) in zip(edges, labels, midpoints):
        graph.edges[edge].update(zone=int(zone), mid_x=x, mid_y=y)

    return model.cluster_centers_