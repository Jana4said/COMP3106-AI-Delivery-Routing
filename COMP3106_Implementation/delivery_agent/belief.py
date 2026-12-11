"""Two beliefs about closures.

137 cases: nothing, one zone, or a pair of zones.
Correlated shares what it sees with the rest of the zone.
Independent only updates the street it actually saw.
"""

import numpy as np

from delivery_agent.config import N_ZONES, P_NOTHING, SIGMA_M


class ZoneModel:
    """The list of closure cases and how likely each one is."""

    def __init__(self, centroids, hypotheses, prior, zone_in_hyp):
        self.centroids = np.asarray(centroids, dtype=float)
        self.hypotheses = hypotheses
        self.prior = np.asarray(prior, dtype=float)
        self.zone_in_hyp = np.asarray(zone_in_hyp, dtype=bool)
        self.zone_marginal = self.zone_in_hyp @ self.prior

    @property
    def n_hypotheses(self):
        return len(self.hypotheses)


def build_zone_model(centroids):
    """Prior from the writeup. Nothing, singles, then nearby pairs."""
    centroids = np.asarray(centroids, dtype=float)

    if centroids.shape != (N_ZONES, 2):
        raise ValueError(
            f"expected {(N_ZONES, 2)} centroids, got {centroids.shape}"
        )

    # Make all possible cases: no closures, single zones, and zone pairs.
    hypotheses = [frozenset()]
    hypotheses.extend(frozenset([i]) for i in range(N_ZONES))

    pairs = [
        (i, j)
        for i in range(N_ZONES)
        for j in range(i + 1, N_ZONES)
    ]
    hypotheses.extend(frozenset(pair) for pair in pairs)

    # Closer zones are more likely to close together.
    distances = np.array([
        np.linalg.norm(centroids[i] - centroids[j])
        for i, j in pairs
    ])
    weights = np.exp(-distances / SIGMA_M)

    prior = np.zeros(len(hypotheses), dtype=float)
    prior[0] = P_NOTHING

    remaining = (1.0 - P_NOTHING) / 2.0

    # Split half the remaining probability between single zones.
    prior[1:1 + N_ZONES] = remaining / N_ZONES

    # Split the other half between zone pairs.
    prior[1 + N_ZONES:] = remaining * weights / weights.sum()

    # Record which zones are closed in each case.
    zone_in_hyp = np.zeros(
        (N_ZONES, len(hypotheses)),
        dtype=bool
    )

    for index, zones in enumerate(hypotheses):
        for zone in zones:
            zone_in_hyp[zone, index] = True

    return ZoneModel(centroids, hypotheses, prior, zone_in_hyp)


def independent_prior(zone_model, edge_zones):
    """One shared chance for every street we haven't seen yet."""
    zones = np.asarray(list(edge_zones), dtype=int)

    if zones.size == 0:
        raise ValueError("the graph has no edges")

    return float(np.mean(zone_model.zone_marginal[zones]))


class CorrelatedBelief:
    """One closed street updates the whole zone, and nearby zones too."""

    def __init__(self, zone_model):
        self.zone_model = zone_model
        self.prior = zone_model.prior
        self.zone_in_hyp = zone_model.zone_in_hyp
        self.weights = None
        self.zone_prob = None
        self.known = {}
        self.collapsed = False
        self.reset()

    def reset(self):
        """Back to the prior, before any streets have been seen."""
        self.weights = self.prior.copy()
        self.zone_prob = self.zone_model.zone_marginal.copy()
        self.known = {}
        self.collapsed = False

    def observe(self, observations, edge_zone):
        """Throw out any case that disagrees with what we just saw."""
        if self.collapsed:
            return

        changed = False

        for edge, is_closed in observations:
            zone = edge_zone[edge]
            previous = self.known.get(zone)

            # Check if the observation conflicts with what we already know.
            if previous is not None:
                if previous != is_closed:
                    self.collapsed = True
                continue

            # Remove cases that do not match the observation.
            mask = self.zone_in_hyp[zone]

            if is_closed:
                self.weights *= mask
            else:
                self.weights *= ~mask

            self.known[zone] = is_closed
            changed = True

        if not changed:
            return

        total = float(self.weights.sum())

        if total <= 0.0:
            self.collapsed = True
            return

        # Update the probabilities after removing impossible cases.
        self.weights /= total
        self.zone_prob = self.zone_in_hyp @ self.weights

    def pi(self, edge, zone):
        """Chance this street's zone is closed."""
        if self.collapsed:
            return 1.0

        if zone in self.known:
            return 1.0 if self.known[zone] else 0.0

        return float(self.zone_prob[zone])


class IndependentBelief:
    """Each street keeps its own probability. Nothing spreads."""

    def __init__(self, pi0):
        self.pi0 = float(pi0)
        self.known = {}

    def reset(self):
        """Forget what we saw. Next episode starts clean."""
        self.known = {}

    @property
    def collapsed(self):
        return False

    def observe(self, observations, edge_zone):
        """Seen closed becomes 1, seen open becomes 0. Neighbors stay put."""
        for edge, is_closed in observations:
            self.known[edge] = 1.0 if is_closed else 0.0

    def pi(self, edge, zone):
        """This street's chance of being closed."""
        return self.known.get(edge, self.pi0)