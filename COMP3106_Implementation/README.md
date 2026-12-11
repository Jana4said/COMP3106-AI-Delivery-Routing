# Ottawa delivery agent

This project looks at how a delivery driver can get to a destination on time while driving through real Ottawa streets. The driver has to deal with road closures caused by hidden incidents, and can only see streets within a certain distance.

The main goal is to see if keeping track of the chances of different roads being closed can help the driver make better decisions. The project compares an agent that uses an exact Bayesian belief about shared incidents with A* that only replans after seeing a closure. The comparison looks at how often each approach reaches the destination on time and how much extra time it takes.

## Policies

All four policies use the same A* search. The heuristic uses straight-line travel time at 40 km/h. Since every edge costs at least as much as its free-flow travel time, the heuristic stays admissible.

| Policy | What it does |
| --- | --- |
| Static | Plans a route once using free-flow travel times. If the next street is closed, it spends 30 seconds making a U-turn and then takes the open street closest to the goal. |
| Reactive | Removes streets that it has seen closed and replans from its current location. |
| Independent risk | Replans at the same times as the reactive policy. Each unseen street has the same prior chance of being closed. Once a street is seen, its probability changes to either 0 or 1. |
| Correlated risk | Replans at the same times as the reactive policy. If a street is closed, all other streets in that zone are treated as closed too. Nearby zones that often close together also get a higher closure probability. |

The risk-sensitive search removes a street if its closure probability is at least θ. Otherwise, it increases the travel time based on the chance of the street being closed, using `travel time * (1 + λ * probability)`. For the independent belief, setting λ = 0 and θ = 1 should give the same results as reactive A*. This is checked using development episodes before any tuning is done.

The correlated belief does not give the same results as reactive A* with those settings. Once a zone is identified as closed, all streets in that zone are removed from the search. This is expected because the belief uses information about shared incidents, rather than treating each street separately.

The values for λ are chosen from {0, 1, 2}, and the values for θ are chosen from {0.5, 0.9}. These are tested on the validation episodes, with separate settings chosen for each belief. Once the settings are picked, the test set is only used for the final evaluation.

## Map and episodes

TThe map uses the OpenStreetMap driving graph for part of Ottawa. The area covers 45.400°–45.430° N and 75.720°–75.680° W, from Preston Street to King Edward Avenue and from Highway 417 to the Ottawa River.

The map is saved as a GraphML file along with the download date. Map data is OpenStreetMap contributors, available under the [Open Database License](https://www.openstreetmap.org/copyright).

The street edges are grouped into 16 zones using k-means clustering on their midpoints.

Each episode has one of three possible closure situations:
- Nothing is closed.
- One zone is closed.
- Two zones are closed.

The agent's prior gives a 0.15 probability to nothing being closed. Half of the remaining probability is spread evenly across single-zone closures. The other half is spread across pairs of zones, with closer zones being more likely to close together. The pair weight is calculated using `exp(-distance / 400 m)`. 

The evaluation set has an equal number of episodes for each closure type. It also uses two deadline slack values, 1.25 and 1.60, and two sensor radii, 100 m and 200 m.

There are 25 episodes for each combination, giving 300 episodes in total. The development, validation, and test sets each contain 100 episodes, split by episode.

Only trips where the normal A* travel time is at least 4 minutes are kept.

If the driver misses the deadline, the charged time is set to the deadline. This keeps regret finite, even when the driver fails to reach the destination.

Regret is calculated as the charged time minus the travel time of an omniscient A* planner that knows about all the closures from the start.

Some zone closures can completely block the destination. These episodes are still included in the results. The summary also shows the average results for episodes where the omniscient planner can still find a path. This makes it easier to compare how well each policy handles detours when reaching the destination is actually possible.

## Run

```bash
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
```

A one-episode-per-cell smoke test:

```bash
python scripts/run_pipeline.py --quick
```

Unit tests, with no map download:

```bash
python -m unittest tests.test_core
```

The first full run downloads the map extract and saves it as `data/ottawa_drive.graphml`. data/ottawa_drive.graphml. Later runs reuse the saved graph. To download the map and generate the graph again, use `--rebuild`.

## Outputs 
All results are saved in the `results/`:

- `test_summary.json` —> the final λ and θ settings, on-time rate, regret, search effort, and differences between the correlated planner and the other policies.
- `test_episodes.csv` —> results for each individual test episode
- `figures/test_comparison.png` —> comparison of the policies on the test set.
- `figures/validation_grid.png` —> results from tuning the parameters on the validation set.
- `figures/zones.png` —> the zones created from the street graph.
- `figures/demo_diverts.png` —> an example where seeing one closure causes the correlated planner to take a different route around a zone.
- `figures/demo_same_route.png` —> an example where a closure is seen but the planned route stays the same.