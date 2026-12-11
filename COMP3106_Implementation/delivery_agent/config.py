"""Numbers from the proposal. Don't tune these on the test set."""

# Driving speed
SPEED_KMH = 40.0
SPEED_MPS = SPEED_KMH * 1000.0 / 3600.0

# Ottawa map boundaries
NORTH = 45.430
SOUTH = 45.400
WEST = -75.720
EAST = -75.680

# Number of zones and closure probabilities
N_ZONES = 16
P_NOTHING = 0.15
SIGMA_M = 400.0

# Extra time for a U-turn
UTURN_S = 30.0

# Minimum trip length and deadline settings
MIN_TRIP_S = 4 * 60.0
SLACKS = (1.25, 1.60)

# Sensor settings
RADII_M = (100.0, 200.0)

# Types of road closures
CLOSURE_TYPES = ("nothing", "single", "pair")

# Values tested for risk-sensitive search
LAMBDAS = (0.0, 1.0, 2.0)
THETAS = (0.5, 0.9)

# Episodes and random seed
N_PER_CELL = 25
SEED = 3004

# Change this if the graph or episodes are updated
DATA_VERSION = 1

# Folder names
GRAPH_DIR_NAME = "data"
RESULTS_DIR_NAME = "results"