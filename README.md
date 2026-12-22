# `swiftcart-optimizer` — Model-S Sorting Proofs & Two-Tier Drone TSP Engine


<!-- gkh-badges -->
[![CI](https://github.com/Zselyka/swiftcart-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Zselyka/swiftcart-optimizer/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/Zselyka/swiftcart-optimizer?style=flat-square&color=1F4E79)](https://github.com/Zselyka/swiftcart-optimizer/releases) [![License: MIT](https://img.shields.io/badge/License-MIT-374151.svg?style=flat-square)](./LICENSE) ![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%20Zero--Dep-3776AB?style=flat-square) [![Writeup](https://img.shields.io/badge/Case%20Study-khgan.com-1F4E79?style=flat-square)](https://khgan.com/writing/swiftcart-asymptotic-and-tsp-complexity/)

> **Companion Technical Case Study**: [SwiftCart Sorting & NP-Hard Drone TSP Writeup](https://khgan.com/writing/swiftcart-asymptotic-and-tsp-complexity/) · **Security Policy**: [`SECURITY.md`](./SECURITY.md)

A **zero-dependency** pure-Python 3 algorithmic engineering package implementing both halves of the SwiftCart logistics complexity audit:

- **Part A (`swiftcart.sorting`)**: Exact Model-S primitive-operation instrumentation proving fixed-pass Bubble Sort's `Θ(n²)` best/worst collapse (`1,001,000×` comparison surge from `1k` to `1M`), 6-gate validated stable `Θ(n + k)` Counting Sort, and iterative Lomuto vs. Randomized 3-Way QuickSort diagnostics.
- **Part B (`swiftcart.drone_tsp`)**: Exact metric-space & Triangle Inequality auditing, Held-Karp exact DP verification (`O(n² 2^n)`), Tier-1 Kuhn-Munkres Hungarian + sub-tour cycle merging fallback (handles asymmetric/non-metric matrices with `guarantee=None`), and Tier-2 conditional Christofides `3/2`-approximation (Prim MST → exact Edmonds Blossom Minimum-Weight Perfect Matching → Hierholzer Eulerian circuit → metric shortcutting).

## Complexity & Rollout Summary

### Part A — Priority-ID Sorting (`1,000 -> 1,000,000` Records)

| Algorithm | Time (Best / Avg / Worst) | Aux Space | Stable | Rollout Policy |
| :--- | :--- | :--- | :-: | :--- |
| `legacy_bubble_sort` (Fixed-pass) | `Θ(n²)` / `Θ(n²)` / `Θ(n²)` | `O(1)` | Yes | **Retire immediately** (`C(n) = n(n-1)/2` invariant to presorting) |
| `stable_counting_sort` | `Θ(n + k)` / `Θ(n + k)` / `Θ(n + k)` | `Θ(n + k)` | Yes | **Preferred** strictly when all 6 gates in `validate_counting_sort_gates()` pass |
| `lomuto_quicksort` (Last pivot) | `Θ(n log n)` / `Θ(n log n)` / **`Θ(n²)`** | `O(log n)` / **`O(n)`** | No | **Do not auto-fallback** (quadratic + linear stack on sorted/duplicate queues) |
| `randomized_three_way_quicksort` | `Θ(n)` (dups) / `Θ(n log n)` exp. | `O(log n)` | No | **Recommended fallback** whenever `k >> n` or keys are non-integer/negative |

Exact Model-S all-unit identities verified empirically by `legacy_bubble_sort`:
- Best case (non-decreasing): `T_best,U(n) = (3n² + 5n + 6) / 2` (`3` units at `n = 0`)
- Worst case (strictly decreasing): `T_worst,U(n) = 2n² + 2n + 3` (`3` units at `n = 0`)

### Part B — Drone Closed-Tour Routing (NP-Hard Optimization)

| Solver | Tier | Complexity | Guarantee | Required Data Gate |
| :--- | :--- | :--- | :--- | :--- |
| `held_karp_exact_tsp` | Verification Baseline | `O(n² 2^n)` (`n <= 14`) | `EXACT_OPTIMUM` | Complete finite square matrix |
| `hungarian_subtour_fallback` | **Tier 1** Operational Fallback | `O(n³)` assignment + patching | `None` (empirical) | Finite square matrix (asymmetric & non-metric safe) |
| `christofides_tsp` | **Tier 2** Conditional Metric | `O(n³)` (Prim + Edmonds Blossom) | **`<= 1.5 * OPT`** | All 6 checks in `verify_metric_invariants()` (raises `MetricInvariantError` otherwise) |

## Architecture

```text
swiftcart-optimizer/
├── pyproject.toml              # Python >= 3.10, zero runtime dependencies
├── swiftcart/
│   ├── __init__.py             # Public API exports
│   ├── sorting.py              # Model-S Bubble Sort, 6-gate Counting Sort, QuickSort variants
│   └── drone_tsp.py            # Metric audit, Held-Karp, Hungarian fallback, Edmonds Christofides
└── tests/
    └── test_swiftcart.py       # Full complexity, stability, MWPM & 1.5x OPT pytest suite
```

## Quick Start

### Run the Test Suite

```bash
uv run --with pytest pytest -v tests
```

Or install cleanly in a local virtual environment (zero third-party runtime packages):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

### Python Usage Examples

```python
from swiftcart import (
    legacy_bubble_sort,
    validate_counting_sort_gates,
    stable_counting_sort,
    randomized_three_way_quicksort,
    verify_metric_invariants,
    christofides_tsp,
    hungarian_subtour_fallback,
    solve_drone_tsp,
)

# Part A: Model-S proof & 6-gate Counting Sort rollout
_, best_cnt = legacy_bubble_sort(list(range(100)))
_, worst_cnt = legacy_bubble_sort(list(range(99, -1, -1)))
assert best_cnt.comparisons == worst_cnt.comparisons == 4950

records = [(3, "express-1"), (1, "standard-1"), (3, "express-2")]
gate = validate_counting_sort_gates(records, max_k_ratio=10.0, max_memory_mb=64.0)
sorted_records = stable_counting_sort(records) if gate.passed else randomized_three_way_quicksort(records)[0]

# Part B: Metric audit & two-tier Drone TSP dispatch
metric_cost = [
    [0.0, 4.0, 5.0],
    [4.0, 0.0, 3.0],
    [5.0, 3.0, 0.0],
]
assert verify_metric_invariants(metric_cost).is_metric is True
sol = solve_drone_tsp(metric_cost)  # Routes to Tier-2 Christofides (guarantee="<= 1.5 * OPT")
print(sol.tier, sol.guarantee, sol.tour, sol.cost)
```
