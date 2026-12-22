"""Comprehensive unit and property tests for swiftcart-optimizer."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from swiftcart import (
    CountingSortGateError,
    MetricInvariantError,
    christofides_tsp,
    held_karp_exact_tsp,
    hungarian_subtour_fallback,
    legacy_bubble_sort,
    lomuto_quicksort,
    min_weight_perfect_matching,
    randomized_three_way_quicksort,
    solve_drone_tsp,
    stable_counting_sort,
    tour_cost,
    validate_closed_tour,
    validate_counting_sort_gates,
    verify_metric_invariants,
)
from swiftcart.drone_tsp import _bitmask_dp_mwpm


def _euclidean_matrix(n: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    pts = [(rng.uniform(0.0, 100.0), rng.uniform(0.0, 100.0)) for _ in range(n)]
    return [
        [math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) for j in range(n)]
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Part A: Model-S Sorting Proofs, 6-Gate Counting Sort & QuickSort
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 5, 17, 50])
def test_model_s_bubble_sort_exact_formulas_best_and_worst_case(n: int) -> None:
    """Prove exact n*(n-1)//2 comparisons and exact Model-S unit costs in best & worst cases."""
    sorted_input = list(range(n))
    reverse_input = list(range(n - 1, -1, -1))

    out_best, c_best = legacy_bubble_sort(sorted_input)
    out_worst, c_worst = legacy_bubble_sort(reverse_input)

    assert out_best == sorted_input
    assert out_worst == sorted_input

    expected_comparisons = n * (n - 1) // 2
    expected_inner_tests = n * (n + 1) // 2

    # Comparisons, outer loops, and inner tests are IDENTICAL for sorted and reverse inputs
    assert c_best.comparisons == expected_comparisons
    assert c_worst.comparisons == expected_comparisons
    assert c_best.outer_loops == n
    assert c_worst.outer_loops == n
    assert c_best.inner_tests == expected_inner_tests
    assert c_worst.inner_tests == expected_inner_tests

    # Only swaps differ: 0 (best) vs n*(n-1)//2 (worst)
    assert c_best.swaps == 0
    assert c_worst.swaps == expected_comparisons

    # Exact closed-form Model-S unit costs (c1 = ... = c9 = 1; n=0 -> 3 units)
    assert c_best.unit_cost() == (3 * n * n + 5 * n + 6) // 2
    assert c_worst.unit_cost() == 2 * n * n + 2 * n + 3

    # Verify positive arbitrary weights c1..c9 match positive lower/upper bounds
    weights = (1.5, 1.0, 2.0, 1.0, 1.0, 3.0, 1.0, 2.5, 4.0)
    assert c_worst.weighted_cost(weights) >= c_best.weighted_cost(weights)


def test_stable_counting_sort_preserves_fifo_order_for_priority_records() -> None:
    """Verify Theta(n+k) Counting Sort preserves relative order of (priority_id, payload) ties."""
    records = [
        (5, "order-z"),
        (2, "order-b"),
        (5, "order-a"),
        (1, "order-first"),
        (2, "order-a"),
        (5, "order-m"),
        (1, "order-second"),
    ]
    original = list(records)
    sorted_records = stable_counting_sort(records)

    assert records == original  # Must not mutate caller input
    assert sorted_records == [
        (1, "order-first"),
        (1, "order-second"),
        (2, "order-b"),
        (2, "order-a"),
        (5, "order-z"),
        (5, "order-a"),
        (5, "order-m"),
    ]

    # Plain dense integer list also works directly
    assert stable_counting_sort([4, 1, 3, 4, 0, 2]) == [0, 1, 2, 3, 4, 4]


def test_counting_sort_6_gates_reject_sparse_1e8_keys_and_invalid_domains() -> None:
    """Enforce all 6 rollout gates: reject sparse k=10^8 keys, negatives, non-ints, and OOM."""
    # Healthy dense workload passes all 6 gates
    dense_records = [(i % 25, f"pkg-{i}") for i in range(200)]
    ok_report = validate_counting_sort_gates(dense_records, max_k_ratio=10.0, max_memory_mb=64.0)
    assert ok_report.passed is True
    assert len(ok_report.gates) == 6
    assert ok_report.failed_gates == ()

    # Sparse k = 10^8 keys: must fail Gate 3 (range_k_order_n) & Gate 4 (concurrent_memory_budget)
    sparse_keys = [0, 10**8] + list(range(1, 50))
    sparse_report = validate_counting_sort_gates(sparse_keys, max_k_ratio=10.0, max_memory_mb=64.0)
    assert sparse_report.passed is False
    assert "range_k_order_n" in sparse_report.failed_gates
    assert "concurrent_memory_budget" in sparse_report.failed_gates

    with pytest.raises(CountingSortGateError) as exc_info:
        stable_counting_sort(sparse_keys, max_k_ratio=10.0, max_memory_mb=64.0)
    assert exc_info.value.report.k == 10**8 + 1

    # Gate 1: Reject floats and Python booleans
    float_report = validate_counting_sort_gates([1, 2.5, 3])
    assert float_report.passed is False
    assert "integer_type_check" in float_report.failed_gates

    bool_report = validate_counting_sort_gates([True, False, 1])
    assert bool_report.passed is False
    assert "integer_type_check" in bool_report.failed_gates

    # Gate 2: Reject negative keys
    neg_report = validate_counting_sort_gates([-1, 0, 2, 3])
    assert neg_report.passed is False
    assert "non_negative_bounds" in neg_report.failed_gates

    # Gate 4: Reject tight concurrent memory budget across many workers
    tight_mem = validate_counting_sort_gates(
        list(range(10_000)), max_k_ratio=10.0, max_memory_mb=1.0, concurrency=8
    )
    assert tight_mem.passed is False
    assert "concurrent_memory_budget" in tight_mem.failed_gates


def test_lomuto_quadratic_blowup_vs_randomized_three_way_quicksort() -> None:
    """Prove Lomuto hits Theta(n^2) & O(n) stack on sorted input while 3-way randomized stays O(n log n)."""
    n = 250
    sorted_keys = list(range(n))

    lomuto_out, lomuto_cnt = lomuto_quicksort(sorted_keys)
    assert lomuto_out == sorted_keys
    assert lomuto_cnt.comparisons == n * (n - 1) // 2
    assert lomuto_cnt.max_stack_depth == n - 1

    rand_out, rand_cnt = randomized_three_way_quicksort(sorted_keys, seed=42)
    assert rand_out == sorted_keys
    assert rand_cnt.comparisons < n * 15  # O(n log n) << n*(n-1)//2 = 31,125
    assert rand_cnt.max_stack_depth <= 16  # Guaranteed O(log n) stack

    # Heavy duplicate priority keys + sparse 10^8 fallback
    sparse_dups = [10**8, 0, 500, 10**8, 0, 500] * 40
    fallback_out, fallback_cnt = randomized_three_way_quicksort(sparse_dups, seed=7)
    assert fallback_out == sorted(sparse_dups)
    assert fallback_cnt.comparisons < len(sparse_dups) * 4


# ---------------------------------------------------------------------------
# Part B: Metric Invariants, Held-Karp, Hungarian Fallback & Christofides 3/2
# ---------------------------------------------------------------------------


def test_verify_metric_invariants_rejects_triangle_inequality_and_asymmetry() -> None:
    """Audit all 6 metric invariants and verify exact Triangle Inequality counterexample reporting."""
    # Direct edge 0 -> 2 costs 20, while 0 -> 1 -> 2 costs 3 + 4 = 7 (excess = 13)
    non_metric = [
        [0.0, 3.0, 20.0],
        [3.0, 0.0, 4.0],
        [20.0, 4.0, 0.0],
    ]
    report = verify_metric_invariants(non_metric)
    assert report.is_metric is False
    assert report.checks["undirected_symmetry"] is True
    assert report.checks["triangle_inequality"] is False
    assert report.first_triangle_counterexample is not None
    ce = report.first_triangle_counterexample
    assert (ce.i, ce.j, ce.k) == (0, 1, 2)
    assert ce.direct_cost == pytest.approx(20.0)
    assert ce.via_cost == pytest.approx(7.0)
    assert ce.excess == pytest.approx(13.0)

    # Christofides MUST refuse non-metric input with MetricInvariantError
    with pytest.raises(MetricInvariantError, match="triangle_inequality"):
        christofides_tsp(non_metric)

    # Asymmetric wind-affected leg costs must fail undirected_symmetry
    asymmetric = [
        [0.0, 5.0, 9.0],
        [8.0, 0.0, 4.0],
        [9.0, 4.0, 0.0],
    ]
    asym_report = verify_metric_invariants(asymmetric)
    assert asym_report.is_metric is False
    assert asym_report.checks["undirected_symmetry"] is False
    with pytest.raises(MetricInvariantError, match="undirected_symmetry"):
        christofides_tsp(asymmetric)

    # Missing edge (no-fly zone encoded as inf) fails completeness
    incomplete = [
        [0.0, 5.0, math.inf],
        [5.0, 0.0, 4.0],
        [math.inf, 4.0, 0.0],
    ]
    inc_report = verify_metric_invariants(incomplete)
    assert inc_report.is_metric is False
    assert inc_report.checks["completeness"] is False

    # Negative edge weight fails non_negative
    neg_mat = [
        [0.0, -2.0],
        [-2.0, 0.0],
    ]
    assert verify_metric_invariants(neg_mat).checks["non_negative"] is False


def test_edmonds_blossom_mwpm_matches_exact_bitmask_dp_oracle() -> None:
    """Cross-validate polynomial Edmonds Blossom MWPM against exact bitmask DP on random graphs."""
    for seed in range(25):
        m = 4 + 2 * (seed % 5)  # m in {4, 6, 8, 10, 12}
        rng = random.Random(1000 + seed)
        # Mix Euclidean and random symmetric non-Euclidean weights to stress blossom contractions
        if seed % 2 == 0:
            mat = _euclidean_matrix(m, seed=2000 + seed)
        else:
            mat = [[0.0] * m for _ in range(m)]
            for i in range(m):
                for j in range(i + 1, m):
                    w = round(rng.uniform(1.0, 50.0), 3)
                    mat[i][j] = mat[j][i] = w

        edmonds_pairs = min_weight_perfect_matching(mat)
        dp_pairs = _bitmask_dp_mwpm(mat)

        assert len(edmonds_pairs) == m // 2
        assert sorted(v for pair in edmonds_pairs for v in pair) == list(range(m))

        edmonds_weight = sum(mat[u][v] for u, v in edmonds_pairs)
        dp_weight = sum(mat[u][v] for u, v in dp_pairs)
        assert edmonds_weight == pytest.approx(dp_weight, rel=1e-6, abs=1e-6)


def test_held_karp_matches_bruteforce_and_enforces_size_cap() -> None:
    """Verify Held-Karp exact DP equals brute-force minimum on asymmetric 6-vertex graph."""
    rng = random.Random(99)
    n = 6
    mat = [
        [0.0 if i == j else rng.uniform(2.0, 30.0) for j in range(n)]
        for i in range(n)
    ]

    hk = held_karp_exact_tsp(mat, start=0)
    validate_closed_tour(hk.tour, n, start=0)
    assert hk.guarantee == "EXACT_OPTIMUM"

    best_bf = min(
        tour_cost([0, *perm, 0], mat)
        for perm in itertools.permutations(range(1, n))
    )
    assert hk.cost == pytest.approx(best_bf, rel=1e-9)

    with pytest.raises(ValueError, match="capped at max_n=14"):
        held_karp_exact_tsp([[0.0] * 15 for _ in range(15)])


def test_tier1_hungarian_fallback_handles_asymmetric_subtours_with_no_false_guarantee() -> None:
    """Verify Tier-1 Hungarian + cycle patching merges multi-subtour asymmetric graphs cleanly."""
    # Two tight disjoint 3-cycles (0->1->2->0 and 3->4->5->3) with expensive cross-links
    asymmetric = [
        [0.0, 1.0, 50.0, 18.0, 40.0, 45.0],
        [45.0, 0.0, 1.0, 35.0, 22.0, 40.0],
        [1.0, 40.0, 0.0, 12.0, 30.0, 35.0],
        [25.0, 40.0, 35.0, 0.0, 2.0, 50.0],
        [40.0, 35.0, 30.0, 45.0, 0.0, 2.0],
        [14.0, 30.0, 28.0, 2.0, 45.0, 0.0],
    ]
    assert verify_metric_invariants(asymmetric).is_metric is False

    sol = hungarian_subtour_fallback(asymmetric, start=0)
    validate_closed_tour(sol.tour, 6, start=0)
    assert sol.tier == "TIER_1_HEURISTIC"
    assert sol.guarantee is None
    assert sol.metric_verified is False
    assert sol.diagnostics["initial_subtours"] == 2
    assert sol.diagnostics["merges_performed"] == 1
    assert sol.cost == pytest.approx(tour_cost(sol.tour, asymmetric))
    assert sol.cost >= sol.diagnostics["assignment_lower_bound"] - 1e-9

    # Two-tier dispatcher routes asymmetric matrix automatically to Tier-1
    dispatched = solve_drone_tsp(asymmetric)
    assert dispatched.tier == "TIER_1_HEURISTIC"
    assert dispatched.guarantee is None


def test_christofides_satisfies_1_5_opt_bound_across_randomized_euclidean_graphs() -> None:
    """Prove christofides_cost <= 1.5 * held_karp_opt across 25 randomized Euclidean metric graphs."""
    for idx in range(25):
        n = 5 + (idx % 8)  # n in 5..12
        mat = _euclidean_matrix(n, seed=500 + idx)

        assert verify_metric_invariants(mat).is_metric is True
        opt = held_karp_exact_tsp(mat, start=0)
        approx = christofides_tsp(mat, start=0)

        validate_closed_tour(approx.tour, n, start=0)
        assert approx.tier == "TIER_2_METRIC_APPROX"
        assert approx.guarantee == "<= 1.5 * OPT"
        assert approx.metric_verified is True
        assert approx.cost == pytest.approx(tour_cost(approx.tour, mat))
        assert approx.cost >= opt.cost - 1e-9
        assert approx.cost <= 1.5 * opt.cost + 1e-9

    # Two-tier dispatcher routes verified metric graphs automatically to Tier-2
    metric_mat = _euclidean_matrix(10, seed=777)
    dispatched = solve_drone_tsp(metric_mat)
    assert dispatched.tier == "TIER_2_METRIC_APPROX"
    assert dispatched.guarantee == "<= 1.5 * OPT"


def test_christofides_scales_beyond_held_karp_to_32_drone_stops() -> None:
    """Confirm polynomial Christofides scales cleanly to 32 stops (where 31! is astronomical)."""
    n = 32
    mat = _euclidean_matrix(n, seed=3232)
    sol = christofides_tsp(mat, start=0)
    validate_closed_tour(sol.tour, n, start=0)
    assert sol.guarantee == "<= 1.5 * OPT"
    assert sol.cost <= sol.diagnostics["eulerian_weight"] + 1e-9


def test_christofides_on_non_euclidean_shortest_path_metrics_and_edge_cases() -> None:
    """Verify <= 1.5 * OPT on general Floyd-Warshall metric closures, custom hubs, and small N."""
    for seed in range(10):
        n = 9
        rng = random.Random(8800 + seed)
        dist = [[0.0 if i == j else math.inf for j in range(n)] for i in range(n)]
        # Build connected random sparse weighted graph then take shortest-path metric closure
        for i in range(n - 1):
            w = rng.uniform(1.0, 20.0)
            dist[i][i + 1] = dist[i + 1][i] = w
        for _ in range(n):
            u, v = rng.sample(range(n), 2)
            w = rng.uniform(1.0, 30.0)
            dist[u][v] = dist[v][u] = min(dist[u][v], w)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if dist[i][k] + dist[k][j] < dist[i][j]:
                        dist[i][j] = dist[i][k] + dist[k][j]

        assert verify_metric_invariants(dist).is_metric is True
        opt = held_karp_exact_tsp(dist, start=3)
        approx = christofides_tsp(dist, start=3)
        validate_closed_tour(approx.tour, n, start=3)
        assert approx.cost <= 1.5 * opt.cost + 1e-9

    # Small degenerate graphs (n=1, n=2) & malformed matrices
    for solver in (held_karp_exact_tsp, hungarian_subtour_fallback, christofides_tsp):
        s1 = solver([[0.0]])
        assert s1.tour == [0, 0] and s1.cost == 0.0
        s2 = solver([[0.0, 7.5], [7.5, 0.0]])
        assert s2.tour == [0, 1, 0] and s2.cost == pytest.approx(15.0)

    assert verify_metric_invariants([]).checks["square_shape"] is False
    assert verify_metric_invariants([[0.0, 1.0], [1.0]]).checks["square_shape"] is False
    assert verify_metric_invariants([[1.0, 2.0], [2.0, 0.0]]).checks["zero_diagonal"] is False
    assert verify_metric_invariants([[0.0, math.nan], [math.nan, 0.0]]).checks["completeness"] is False
    assert len(min_weight_perfect_matching([[0.0] * 4 for _ in range(4)])) == 2

