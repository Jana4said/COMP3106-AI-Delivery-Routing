"""Different ways to drive. They all use the same A*."""

from collections import deque
from dataclasses import dataclass
from itertools import pairwise

from delivery_agent.config import UTURN_S
from delivery_agent.search import astar

EPS = 1e-6


@dataclass
class RunResult:
    success: bool
    raw_time: float
    nodes_expanded: int
    replans: int
    trajectory: list
    reached: bool
    path_exists: bool = True


def charged_time(result, deadline):
    """Miss the deadline and we just charge the deadline."""
    return float(result.raw_time if result.success else deadline)


def reference_time(omniscient, deadline):
    """No route left? Use the deadline so regret doesn't explode."""
    return float(omniscient.raw_time if omniscient.path_exists else deadline)


def _finish(node, goal, time, deadline, expanded, replans, trajectory, path_exists=True):
    reached = path_exists and node == goal
    return RunResult(
        success=bool(reached and time <= deadline + EPS),
        raw_time=float(time),
        nodes_expanded=int(expanded),
        replans=int(replans),
        trajectory=list(trajectory),
        reached=reached,
        path_exists=path_exists,
    )


def _free_cost(u, v, travel_time, zone):
    return travel_time


def run_omniscient(adj, heuristic, start, goal, closed_edges, deadline):
    """Already knows every closed street."""

    def cost(u, v, travel_time, zone):
        return None if (u, v) in closed_edges else travel_time

    path, expanded, time = astar(adj, start, goal, heuristic, cost)
    if path is None:
        return _finish(start, goal, 0, deadline, expanded, 1, [start], path_exists=False)

    return _finish(goal, goal, time, deadline, expanded, 1, path)


def run_static(adj, heuristic, edge_tt, start, goal, closed_edges, deadline):
    """Plans once. Closed street means a U-turn, then the closest open neighbor."""
    path, expanded, _ = astar(adj, start, goal, heuristic, _free_cost)
    if path is None:
        return _finish(start, goal, 0, deadline, expanded, 1, [start], path_exists=False)

    remaining = deque(path[1:])
    node, time = start, 0.0
    trajectory = [start]

    for _ in range(max(20, len(adj) * 4)):
        if node == goal or time > deadline + EPS:
            break

        if remaining and (node, remaining[0]) in closed_edges:
            time += UTURN_S
            remaining.clear()
            if time > deadline + EPS:
                break

        if remaining:
            next_node = remaining.popleft()
            travel = edge_tt[node, next_node]
        else:
            open_roads = [
                (heuristic[neighbor], str(neighbor), neighbor, travel)
                for neighbor, travel, _ in adj[node]
                if (node, neighbor) not in closed_edges
            ]
            if not open_roads:
                break
            _, _, next_node, travel = min(open_roads)

        time += travel
        node = next_node
        trajectory.append(node)

    return _finish(node, goal, time, deadline, expanded, 1, trajectory)


def run_sensing(
    policy, adj, heuristic, edge_tt, edge_zone, start, goal,
    closed_edges, deadline, visible, belief, lam, theta,
):
    """Look around, then replan if a new closure shows up."""
    if belief is not None:
        belief.reset()

    seen = {}  # edge -> closed or not
    route = deque()
    node, time = start, 0.0
    trajectory = [start]
    expanded = replans = stalls = 0

    reactive = policy == "reactive"
    penalty = 0.0 if reactive else lam
    threshold = 1.0 if reactive else theta

    def risk(edge, zone):
        if reactive:
            return float(seen.get(edge, False))
        return belief.pi(edge, zone)

    def cost(u, v, travel_time, zone):
        chance = risk((u, v), zone)
        if chance >= threshold:
            return None
        # lambda = 0 should not change the travel time at all
        if penalty == 0.0:
            return travel_time
        return travel_time * (1 + penalty * chance)

    def blocked(edge):
        zone = edge_zone.get(edge)
        return zone is None or risk(edge, zone) >= threshold

    for _ in range(max(20, len(adj) * 4)):
        if node == goal or time > deadline + EPS:
            break

        observations = []
        for edge in visible.get(node, ()):
            if edge not in seen:
                seen[edge] = edge in closed_edges
                observations.append((edge, seen[edge]))

        if belief is not None:
            if observations:
                belief.observe(observations, edge_zone)
            if belief.collapsed:
                break

        new_closure = any(is_closed for _, is_closed in observations)
        if not route or new_closure or any(blocked(edge) for edge in route):
            path, count, _ = astar(adj, node, goal, heuristic, cost)
            expanded += count
            replans += 1
            if not path or len(path) < 2:
                break
            route = deque(pairwise(path))

        edge = route.popleft()
        if edge in closed_edges:
            # Sensor missed this one, so mark it closed now.
            if not seen.get(edge, False):
                seen[edge] = True
                if belief is not None:
                    belief.observe([(edge, True)], edge_zone)
            route.clear()
            stalls += 1
            if stalls > 3:
                break
            continue

        stalls = 0
        time += edge_tt[edge]
        node = edge[1]
        trajectory.append(node)

    return _finish(node, goal, time, deadline, expanded, replans, trajectory)


def run_policy(
    policy, adj, heuristic, edge_tt, edge_zone, start, goal,
    closed_edges, deadline, visible, belief=None, lam=0.0, theta=1.0,
):
    """Just runs whichever policy we asked for."""
    if policy == "omniscient":
        return run_omniscient(adj, heuristic, start, goal, closed_edges, deadline)

    if policy == "static":
        return run_static(adj, heuristic, edge_tt, start, goal, closed_edges, deadline)

    if policy in ("reactive", "independent", "correlated"):
        return run_sensing(
            policy, adj, heuristic, edge_tt, edge_zone, start, goal,
            closed_edges, deadline, visible, belief, lam, theta,
        )

    raise ValueError(f"Unknown policy: {policy}")