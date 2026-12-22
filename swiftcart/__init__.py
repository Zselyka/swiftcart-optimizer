"""SwiftCart Algorithmic Engineering Toolkit: Model-S Sorting & Two-Tier Drone TSP."""

from swiftcart.drone_tsp import (
    MetricAuditReport,
    MetricInvariantError,
    MetricViolation,
    TriangleCounterexample,
    TSPSolution,
    christofides_tsp,
    held_karp_exact_tsp,
    hungarian_subtour_fallback,
    min_weight_perfect_matching,
    solve_drone_tsp,
    tour_cost,
    validate_closed_tour,
    verify_metric_invariants,
)
from swiftcart.sorting import (
    CountingSortGateError,
    CountingSortGateReport,
    GateCheck,
    ModelSCounters,
    QuickSortCounters,
    legacy_bubble_sort,
    lomuto_quicksort,
    randomized_three_way_quicksort,
    stable_counting_sort,
    validate_counting_sort_gates,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # Part A: Sorting & Model-S
    "ModelSCounters",
    "QuickSortCounters",
    "GateCheck",
    "CountingSortGateReport",
    "CountingSortGateError",
    "legacy_bubble_sort",
    "validate_counting_sort_gates",
    "stable_counting_sort",
    "lomuto_quicksort",
    "randomized_three_way_quicksort",
    # Part B: Drone Closed-Tour TSP
    "TriangleCounterexample",
    "MetricViolation",
    "MetricAuditReport",
    "MetricInvariantError",
    "TSPSolution",
    "verify_metric_invariants",
    "tour_cost",
    "validate_closed_tour",
    "held_karp_exact_tsp",
    "hungarian_subtour_fallback",
    "min_weight_perfect_matching",
    "christofides_tsp",
    "solve_drone_tsp",
]
