import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from delivery_agent.belief import CorrelatedBelief, IndependentBelief, build_zone_model
from delivery_agent.config import UTURN_S
from delivery_agent.episodes import SPLITS, assign_splits
from delivery_agent.graph_build import contract_degree2
from delivery_agent.planners import charged_time, run_policy
from delivery_agent.search import astar


def _far_centroids():
    centroids = np.zeros((16, 2))
    centroids[1] = [0.0, 0.0]
    for zone in range(2, 16):
        centroids[zone] = [zone * 20000.0, 0.0]
    return centroids


class PriorTests(unittest.TestCase):
    def test_prior_has_137_hypotheses_and_nearby_pairs_weigh_more(self):
        model = build_zone_model(_far_centroids())
        self.assertEqual(model.n_hypotheses, 137)
        self.assertAlmostEqual(float(model.prior.sum()), 1.0, places=9)
        # Pair (0, 1) is the first pair. Pair (0, 2) is far.
        self.assertGreater(model.prior[17], model.prior[18] * 10)

    def test_one_closure_sets_the_zone_and_raises_the_nearby_zone(self):
        model = build_zone_model(_far_centroids())
        belief = CorrelatedBelief(model)
        near_before = belief.pi(("n", "a"), 1)
        belief.observe([(("x", "y"), True)], {("x", "y"): 0})
        self.assertEqual(belief.pi(("a", "b"), 0), 1.0)
        self.assertGreater(belief.pi(("n", "a"), 1), near_before)
        self.assertGreater(belief.pi(("n", "a"), 1), belief.pi(("n", "b"), 2))

    def test_independent_belief_updates_only_the_seen_edge(self):
        belief = IndependentBelief(0.2)
        belief.observe([(("a", "b"), True), (("c", "d"), False)], {})
        self.assertEqual(belief.pi(("a", "b"), 0), 1.0)
        self.assertEqual(belief.pi(("c", "d"), 1), 0.0)
        self.assertEqual(belief.pi(("e", "f"), 4), 0.2)


class SearchTests(unittest.TestCase):
    def test_astar_matches_networkx_on_the_shorter_path(self):
        graph = nx.DiGraph()
        graph.add_edge("S", "A", weight=2)
        graph.add_edge("A", "G", weight=2)
        graph.add_edge("S", "G", weight=10)
        adj = {"S": [("A", 2.0, 0), ("G", 10.0, 0)], "A": [("G", 2.0, 0)], "G": []}
        heuristic = {"S": 0.0, "A": 0.0, "G": 0.0}
        path, expanded, cost = astar(adj, "S", "G", heuristic, lambda u, v, tt, z: tt)
        networkx_path = nx.astar_path(graph, "S", "G", heuristic=lambda u, v: 0, weight="weight")
        self.assertEqual(path, networkx_path)
        self.assertEqual(path, ["S", "A", "G"])
        self.assertAlmostEqual(cost, 4.0)
        self.assertGreater(expanded, 0)

    def test_risk_penalty_can_prefer_a_longer_street(self):
        adj = {"S": [("G", 10.0, 0), ("A", 8.0, 1)], "A": [("G", 8.0, 1)], "G": []}
        heuristic = {"S": 0.0, "A": 0.0, "G": 0.0}
        edge_tt = {("S", "G"): 10.0, ("S", "A"): 8.0, ("A", "G"): 8.0}
        edge_zone = {("S", "G"): 0, ("S", "A"): 1, ("A", "G"): 1}
        class OneRiskyEdge(IndependentBelief):
            def reset(self):
                self.known = {("S", "G"): 0.9}

        belief = OneRiskyEdge(0.0)
        risky = run_policy(
            "independent", adj, heuristic, edge_tt, edge_zone, "S", "G",
            set(), 100.0, {"S": [], "A": [], "G": []}, belief=belief, lam=2.0, theta=0.95,
        )
        plain = run_policy(
            "reactive", adj, heuristic, edge_tt, edge_zone, "S", "G",
            set(), 100.0, {"S": [], "A": [], "G": []},
        )
        self.assertEqual(risky.trajectory, ["S", "A", "G"])
        self.assertEqual(plain.trajectory, ["S", "G"])


class PolicyTests(unittest.TestCase):
    def _trap(self):
        nodes = ["S", "A", "P", "Q", "G", "D", "X", "Y"]
        adj = {node: [] for node in nodes}
        edges = [
            ("S", "A", 10.0, 1),
            ("A", "P", 10.0, 1),
            ("P", "A", 10.0, 1),
            ("P", "Q", 10.0, 0),
            ("Q", "G", 10.0, 0),
            ("A", "D", 50.0, 1),
            ("D", "G", 50.0, 1),
            ("X", "Y", 5.0, 0),
        ]
        edge_tt = {}
        edge_zone = {}
        for u, v, travel, zone in edges:
            adj[u].append((v, travel, zone))
            edge_tt[(u, v)] = travel
            edge_zone[(u, v)] = zone
        visible = {
            "S": [("S", "A")],
            "A": [("S", "A"), ("A", "P"), ("A", "D"), ("X", "Y")],
            "P": [("A", "P"), ("P", "A"), ("P", "Q")],
            "Q": [("P", "Q"), ("Q", "G")],
            "D": [("A", "D"), ("D", "G")],
            "G": [],
            "X": [("X", "Y")],
            "Y": [("X", "Y")],
        }
        closed = {("P", "Q"), ("Q", "G"), ("X", "Y")}
        heuristic = {node: 0.0 for node in nodes}
        return adj, heuristic, edge_tt, edge_zone, closed, visible

    def test_one_sighting_sends_the_correlated_planner_around_the_zone(self):
        adj, heuristic, edge_tt, edge_zone, closed, visible = self._trap()
        model = build_zone_model(_far_centroids())
        correlated_belief = CorrelatedBelief(model)
        independent_belief = IndependentBelief(0.05)
        common = dict(
            adj=adj, heuristic=heuristic, edge_tt=edge_tt, edge_zone=edge_zone,
            start="S", goal="G", closed_edges=closed, deadline=500.0, visible=visible,
        )
        correlated = run_policy("correlated", belief=correlated_belief, lam=0.0, theta=1.0, **common)
        reactive = run_policy("reactive", **common)
        independent = run_policy(
            "independent", belief=independent_belief, lam=0.0, theta=1.0, **common
        )
        self.assertTrue(correlated.success)
        self.assertTrue(reactive.success)
        self.assertAlmostEqual(correlated.raw_time, 110.0)
        self.assertAlmostEqual(reactive.raw_time, 130.0)
        self.assertNotIn("P", correlated.trajectory)
        self.assertIn("P", reactive.trajectory)
        self.assertEqual(independent.trajectory, reactive.trajectory)
        self.assertAlmostEqual(independent.raw_time, reactive.raw_time)

    def test_equal_unseen_probabilities_do_not_change_the_path(self):
        adj = {
            "S": [("A", 5.0, 0), ("B", 4.0, 1)],
            "A": [("G", 5.0, 0)],
            "B": [("G", 9.0, 1)],
            "G": [],
        }
        heuristic = {node: 0.0 for node in adj}
        edge_tt = {("S", "A"): 5.0, ("A", "G"): 5.0, ("S", "B"): 4.0, ("B", "G"): 9.0}
        edge_zone = {("S", "A"): 0, ("A", "G"): 0, ("S", "B"): 1, ("B", "G"): 1}
        visible = {node: [] for node in adj}
        reactive = run_policy(
            "reactive", adj, heuristic, edge_tt, edge_zone, "S", "G", set(), 100.0, visible
        )
        independent = run_policy(
            "independent", adj, heuristic, edge_tt, edge_zone, "S", "G", set(), 100.0, visible,
            belief=IndependentBelief(0.1), lam=2.0, theta=0.5,
        )
        self.assertEqual(independent.trajectory, reactive.trajectory)
        self.assertEqual(reactive.trajectory, ["S", "A", "G"])

    def test_static_pays_the_uturn_and_steps_toward_the_goal(self):
        adj = {
            "S": [("A", 5.0, 0), ("B", 8.0, 1)],
            "A": [("G", 5.0, 0)],
            "B": [("G", 8.0, 1)],
            "G": [],
        }
        heuristic = {"S": 0.0, "A": 0.0, "B": 0.0, "G": 0.0}
        edge_tt = {("S", "A"): 5.0, ("A", "G"): 5.0, ("S", "B"): 8.0, ("B", "G"): 8.0}
        edge_zone = {edge: 0 for edge in edge_tt}
        closed = {("S", "A"), ("A", "G")}
        result = run_policy(
            "static", adj, heuristic, edge_tt, edge_zone, "S", "G", closed, 100.0, {}
        )
        self.assertTrue(result.success)
        self.assertEqual(result.replans, 1)
        self.assertAlmostEqual(result.raw_time, UTURN_S + 8.0 + 8.0)
        self.assertEqual(result.trajectory, ["S", "B", "G"])

    def test_static_fails_when_every_neighbor_is_closed(self):
        adj = {"S": [("A", 5.0, 0)], "A": [("G", 5.0, 0)], "G": []}
        heuristic = {"S": 0.0, "A": 0.0, "G": 0.0}
        edge_tt = {("S", "A"): 5.0, ("A", "G"): 5.0}
        edge_zone = {("S", "A"): 0, ("A", "G"): 0}
        result = run_policy(
            "static", adj, heuristic, edge_tt, edge_zone, "S", "G",
            {("S", "A")}, 100.0, {},
        )
        self.assertFalse(result.success)
        self.assertFalse(result.reached)
        self.assertEqual(charged_time(result, 100.0), 100.0)

    def test_omniscient_plans_around_the_closure(self):
        adj = {
            "S": [("A", 5.0, 0), ("B", 8.0, 1)],
            "A": [("G", 5.0, 0)],
            "B": [("G", 8.0, 1)],
            "G": [],
        }
        heuristic = {node: 0.0 for node in adj}
        edge_tt = {("S", "A"): 5.0, ("A", "G"): 5.0, ("S", "B"): 8.0, ("B", "G"): 8.0}
        edge_zone = {edge: 0 for edge in edge_tt}
        result = run_policy(
            "omniscient", adj, heuristic, edge_tt, edge_zone, "S", "G",
            {("S", "A"), ("A", "G")}, 100.0, {},
        )
        self.assertEqual(result.trajectory, ["S", "B", "G"])
        self.assertAlmostEqual(result.raw_time, 16.0)


class DesignTests(unittest.TestCase):
    def test_full_split_is_100_each_and_balanced(self):
        episodes = [{"id": i, "cell": i // 25} for i in range(300)]
        assign_splits(episodes, 25, seed=3004)
        counts = {split: 0 for split in SPLITS}
        for episode in episodes:
            counts[episode["split"]] += 1
        self.assertEqual(counts, {split: 100 for split in SPLITS})
        for cell in range(12):
            labels = [episode["split"] for episode in episodes if episode["cell"] == cell]
            self.assertEqual(len(labels), 25)
            self.assertEqual(set(labels), set(SPLITS))

    def test_degree2_chain_becomes_one_edge_and_a_dead_end_stays(self):
        graph = nx.DiGraph()
        graph.add_edge("A", "B", length=1.0)
        graph.add_edge("B", "C", length=2.0)
        graph.add_edge("C", "D", length=3.0)
        graph.add_edge("X", "Y", length=4.0)
        graph.add_edge("Y", "X", length=5.0)
        contracted, removed = contract_degree2(graph)
        self.assertEqual(removed, 2)
        self.assertAlmostEqual(contracted.edges["A", "D"]["length"], 6.0)
        self.assertNotIn("B", contracted)
        self.assertNotIn("C", contracted)
        self.assertTrue(contracted.has_edge("X", "Y"))
        self.assertTrue(contracted.has_edge("Y", "X"))


if __name__ == "__main__":
    unittest.main()
