"""A* for every planner. Same search, so the comparison stays fair."""

from heapq import heappop, heappush
from itertools import count
from math import inf


def astar(adj, start, goal, heuristic, cost_fn):
    """Path, nodes expanded, and cost. None if we can't get there.

    Neighbors are (node, travel time, zone).
    A cost of None means skip that street.
    """
    if start == goal:
        return [start], 0, 0.0

    order = count()
    queue = [(heuristic[start], 0.0, next(order), start)]
    best_cost = {start: 0.0}
    parent = {}
    expanded = 0

    while queue:
        _, cost_so_far, _, node = heappop(queue)

        # Old queue entry. Already found a cheaper way here.
        if cost_so_far != best_cost[node]:
            continue

        expanded += 1
        if node == goal:
            path = [node]
            while node != start:
                node = parent[node]
                path.append(node)
            return path[::-1], expanded, cost_so_far

        for neighbor, travel_time, zone in adj[node]:
            street_cost = cost_fn(node, neighbor, travel_time, zone)
            if street_cost is None:
                continue  # closed, or too risky to use

            new_cost = cost_so_far + street_cost
            if new_cost >= best_cost.get(neighbor, inf):
                continue

            best_cost[neighbor] = new_cost
            parent[neighbor] = node
            estimated_total = new_cost + heuristic[neighbor]
            heappush(queue, (estimated_total, new_cost, next(order), neighbor))

    return None, expanded, None