"""Part B: Metric invariant auditing and two-tier Drone Closed-Tour TSP solvers.

Implements the SwiftCart Part B complexity roadmap using pure Python stdlib:
- ``verify_metric_invariants``: Audits square shape, completeness, zero diagonal,
  non-negativity, undirected symmetry, and exact Triangle Inequality across all
  triples (reporting the first counterexample if violated).
- ``held_karp_exact_tsp``: Exact ``O(n^2 2^n)`` dynamic programming baseline for
  small verification graphs (``n <= 14``).
- ``hungarian_subtour_fallback``: Tier-1 immediate operational heuristic using a
  pure-Python ``O(n^3)`` Kuhn-Munkres Hungarian assignment solver plus directed
  Karp-Steele sub-tour cycle merging (works on non-metric & asymmetric matrices;
  explicitly returns ``guarantee=None``).
- ``christofides_tsp``: Tier-2 conditional ``3/2``-approximation (Prim MST ->
  exact Edmonds Blossom Minimum-Weight Perfect Matching on odd-degree vertices ->
  Hierholzer Eulerian circuit -> metric shortcutting), strictly gated on
  ``verify_metric_invariants()`` and raising ``MetricInvariantError`` otherwise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

CostMatrix = Sequence[Sequence[float]]


@dataclass(frozen=True)
class TriangleCounterexample:
    """First triple ``(i, j, k)`` violating ``d[i][k] <= d[i][j] + d[j][k]``."""

    i: int
    j: int
    k: int
    direct_cost: float
    via_cost: float
    excess: float


@dataclass(frozen=True)
class MetricViolation:
    """Structured metric-space invariant failure."""

    invariant: str
    detail: str


@dataclass(frozen=True)
class MetricAuditReport:
    """Complete metric-invariant audit result gating Tier-2 Christofides."""

    is_metric: bool
    num_vertices: int
    checks: dict[str, bool]
    violations: tuple[MetricViolation, ...]
    first_triangle_counterexample: TriangleCounterexample | None


class MetricInvariantError(ValueError):
    """Raised when ``christofides_tsp`` is invoked on a non-metric cost matrix."""

    def __init__(self, report: MetricAuditReport) -> None:
        self.report = report
        self.violations = report.violations
        summary = "; ".join(f"[{v.invariant}] {v.detail}" for v in report.violations)
        super().__init__(
            "Christofides 3/2-approximation requires a verified undirected, complete, "
            f"metric cost matrix. Failed invariants: {summary}"
        )


@dataclass(frozen=True)
class TSPSolution:
    """Closed-tour TSP routing result with explicit tier and theoretical guarantee."""

    tour: list[int]
    cost: float
    algorithm: str
    tier: str
    guarantee: str | None
    metric_verified: bool
    diagnostics: dict[str, Any]


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def verify_metric_invariants(
    cost_matrix: CostMatrix,
    *,
    tol: float = 1e-9,
) -> MetricAuditReport:
    """Verify all prerequisites required for Christofides' ``3/2`` metric guarantee.

    Checks in order:
    1. ``square_shape``: non-empty ``n x n`` matrix.
    2. ``completeness``: every entry is a finite real number (no missing edges/NaN/Inf).
    3. ``zero_diagonal``: ``|d[i][i]| <= tol`` for all ``i``.
    4. ``non_negative``: ``d[i][j] >= -tol`` for all ``i, j``.
    5. ``undirected_symmetry``: ``|d[i][j] - d[j][i]| <= tol`` for all ``i < j``.
    6. ``triangle_inequality``: ``d[i][k] <= d[i][j] + d[j][k] + tol`` for all
       distinct triples ``(i, j, k)``, recording the first counterexample on failure.
    """
    if tol < 0.0:
        raise ValueError(f"tol must be >= 0; got {tol}.")

    violations: list[MetricViolation] = []
    checks: dict[str, bool] = {
        "square_shape": False,
        "completeness": False,
        "zero_diagonal": False,
        "non_negative": False,
        "undirected_symmetry": False,
        "triangle_inequality": False,
    }

    n = len(cost_matrix)
    if n == 0:
        violations.append(MetricViolation("square_shape", "Cost matrix must be non-empty."))
        return MetricAuditReport(
            is_metric=False,
            num_vertices=0,
            checks=checks,
            violations=tuple(violations),
            first_triangle_counterexample=None,
        )

    for r_idx, row in enumerate(cost_matrix):
        if len(row) != n:
            violations.append(
                MetricViolation(
                    "square_shape",
                    f"Row {r_idx} has length {len(row)}; expected square {n}x{n} matrix.",
                )
            )
            return MetricAuditReport(
                is_metric=False,
                num_vertices=n,
                checks=checks,
                violations=tuple(violations),
                first_triangle_counterexample=None,
            )
    checks["square_shape"] = True

    mat: list[list[float]] = []
    for i in range(n):
        parsed_row: list[float] = []
        for j in range(n):
            raw = cost_matrix[i][j]
            if not _is_real_number(raw) or not math.isfinite(float(raw)):
                violations.append(
                    MetricViolation(
                        "completeness",
                        f"Missing/non-finite edge weight at ({i}, {j}): {raw!r}.",
                    )
                )
                return MetricAuditReport(
                    is_metric=False,
                    num_vertices=n,
                    checks=checks,
                    violations=tuple(violations),
                    first_triangle_counterexample=None,
                )
            parsed_row.append(float(raw))
        mat.append(parsed_row)
    checks["completeness"] = True

    zero_diag_ok = True
    for i in range(n):
        if abs(mat[i][i]) > tol:
            zero_diag_ok = False
            violations.append(
                MetricViolation(
                    "zero_diagonal",
                    f"Non-zero self-loop cost d[{i}][{i}] = {mat[i][i]:.6g}.",
                )
            )
            break
    checks["zero_diagonal"] = zero_diag_ok

    non_neg_ok = True
    for i in range(n):
        for j in range(n):
            if mat[i][j] < -tol:
                non_neg_ok = False
                violations.append(
                    MetricViolation(
                        "non_negative",
                        f"Negative edge cost d[{i}][{j}] = {mat[i][j]:.6g}.",
                    )
                )
                break
        if not non_neg_ok:
            break
    checks["non_negative"] = non_neg_ok

    sym_ok = True
    for i in range(n):
        for j in range(i + 1, n):
            if abs(mat[i][j] - mat[j][i]) > tol:
                sym_ok = False
                violations.append(
                    MetricViolation(
                        "undirected_symmetry",
                        f"Asymmetric leg costs: d[{i}][{j}]={mat[i][j]:.6g} != d[{j}][{i}]={mat[j][i]:.6g}.",
                    )
                )
                break
        if not sym_ok:
            break
    checks["undirected_symmetry"] = sym_ok

    tri_ok = True
    counterexample: TriangleCounterexample | None = None
    for i in range(n):
        row_i = mat[i]
        for j in range(n):
            if j == i:
                continue
            d_ij = row_i[j]
            row_j = mat[j]
            for k in range(n):
                if k == i or k == j:
                    continue
                direct = row_i[k]
                via = d_ij + row_j[k]
                if direct > via + tol:
                    tri_ok = False
                    excess = direct - via
                    counterexample = TriangleCounterexample(
                        i=i,
                        j=j,
                        k=k,
                        direct_cost=direct,
                        via_cost=via,
                        excess=excess,
                    )
                    violations.append(
                        MetricViolation(
                            "triangle_inequality",
                            f"Counterexample ({i} -> {k} via {j}): "
                            f"d[{i}][{k}]={direct:.6g} > d[{i}][{j}]+d[{j}][{k}]={via:.6g} "
                            f"(excess={excess:.6g}).",
                        )
                    )
                    break
            if not tri_ok:
                break
        if not tri_ok:
            break
    checks["triangle_inequality"] = tri_ok

    return MetricAuditReport(
        is_metric=len(violations) == 0,
        num_vertices=n,
        checks=checks,
        violations=tuple(violations),
        first_triangle_counterexample=counterexample,
    )


def _validate_general_cost_matrix(
    cost_matrix: CostMatrix,
    *,
    start: int,
    allow_infinite_diagonal: bool = False,
) -> list[list[float]]:
    """Validate a square matrix for general (possibly asymmetric/non-metric) TSP."""
    n = len(cost_matrix)
    if n == 0:
        raise ValueError("cost_matrix must be non-empty.")
    if not (0 <= start < n):
        raise ValueError(f"start vertex {start} out of range [0, {n - 1}].")

    mat: list[list[float]] = []
    for i, row in enumerate(cost_matrix):
        if len(row) != n:
            raise ValueError(f"Row {i} has length {len(row)}; expected square {n}x{n} matrix.")
        parsed: list[float] = []
        for j, raw in enumerate(row):
            if not _is_real_number(raw):
                raise TypeError(f"Entry ({i}, {j}) must be numeric; got {raw!r}.")
            val = float(raw)
            if math.isnan(val):
                raise ValueError(f"Entry ({i}, {j}) is NaN.")
            if i != j and not math.isfinite(val):
                raise ValueError(f"Off-diagonal entry ({i}, {j}) must be finite; got {val!r}.")
            if i == j and not allow_infinite_diagonal and not math.isfinite(val):
                raise ValueError(f"Diagonal entry ({i}, {i}) must be finite; got {val!r}.")
            parsed.append(val)
        mat.append(parsed)
    return mat


def tour_cost(tour: Sequence[int], cost_matrix: CostMatrix) -> float:
    """Compute the exact total cost of a closed tour ``[v0, v1, ..., v0]``."""
    if len(tour) < 2:
        raise ValueError("Closed tour must contain at least 2 entries [start, ..., start].")
    total = 0.0
    for idx in range(len(tour) - 1):
        total += float(cost_matrix[tour[idx]][tour[idx + 1]])
    return total


def validate_closed_tour(tour: Sequence[int], num_vertices: int, start: int = 0) -> None:
    """Assert that ``tour`` is a valid Hamiltonian closed tour starting/ending at ``start``."""
    if len(tour) != num_vertices + 1:
        raise ValueError(
            f"Closed tour must have length n + 1 = {num_vertices + 1}; got {len(tour)}."
        )
    if tour[0] != start or tour[-1] != start:
        raise ValueError(f"Tour must start and end at hub {start}; got {tour[0]}..{tour[-1]}.")
    visited = set(tour[:-1])
    if visited != set(range(num_vertices)):
        raise ValueError(
            f"Tour must visit every vertex 0..{num_vertices - 1} exactly once; visited={sorted(visited)}."
        )


def held_karp_exact_tsp(
    cost_matrix: CostMatrix,
    *,
    start: int = 0,
    max_n: int = 14,
) -> TSPSolution:
    """Exact dynamic programming Held-Karp TSP solver (``O(n^2 2^n)`` time).

    Supports both symmetric and asymmetric complete matrices for exact verification
    on small graphs (``n <= max_n``, default ``14``).
    """
    mat = _validate_general_cost_matrix(cost_matrix, start=start, allow_infinite_diagonal=True)
    n = len(mat)
    if n > max_n:
        raise ValueError(
            f"Held-Karp exact DP is exponential O(n^2 2^n) and capped at max_n={max_n}; "
            f"got n={n}. Use hungarian_subtour_fallback or christofides_tsp for larger graphs."
        )

    metric_ok = verify_metric_invariants(cost_matrix).is_metric

    if n == 1:
        return TSPSolution(
            tour=[start, start],
            cost=0.0,
            algorithm="held_karp_exact",
            tier="EXACT",
            guarantee="EXACT_OPTIMUM",
            metric_verified=metric_ok,
            diagnostics={"states_evaluated": 1},
        )

    if n == 2:
        other = 1 - start
        tour = [start, other, start]
        return TSPSolution(
            tour=tour,
            cost=mat[start][other] + mat[other][start],
            algorithm="held_karp_exact",
            tier="EXACT",
            guarantee="EXACT_OPTIMUM",
            metric_verified=metric_ok,
            diagnostics={"states_evaluated": 1},
        )

    others = [v for v in range(n) if v != start]
    m = n - 1
    num_masks = 1 << m

    dp: list[list[float]] = [[math.inf] * m for _ in range(num_masks)]
    parent: list[list[int]] = [[-1] * m for _ in range(num_masks)]

    for u_idx, u_vertex in enumerate(others):
        dp[1 << u_idx][u_idx] = mat[start][u_vertex]

    for mask in range(1, num_masks):
        row_dp = dp[mask]
        for u_idx in range(m):
            cur_cost = row_dp[u_idx]
            if not math.isfinite(cur_cost):
                continue
            u_vertex = others[u_idx]
            u_row = mat[u_vertex]
            rem = (~mask) & (num_masks - 1)
            while rem:
                low_bit = rem & -rem
                v_idx = low_bit.bit_length() - 1
                next_mask = mask | low_bit
                cand = cur_cost + u_row[others[v_idx]]
                if cand < dp[next_mask][v_idx]:
                    dp[next_mask][v_idx] = cand
                    parent[next_mask][v_idx] = u_idx
                rem ^= low_bit

    full_mask = num_masks - 1
    best_cost = math.inf
    best_last = -1
    for u_idx, u_vertex in enumerate(others):
        total = dp[full_mask][u_idx] + mat[u_vertex][start]
        if total < best_cost:
            best_cost = total
            best_last = u_idx

    # Reconstruct optimal closed tour.
    rev_path: list[int] = []
    cur_mask = full_mask
    cur_u = best_last
    while cur_u != -1:
        rev_path.append(others[cur_u])
        prev_u = parent[cur_mask][cur_u]
        cur_mask ^= 1 << cur_u
        cur_u = prev_u

    tour = [start] + list(reversed(rev_path)) + [start]
    validate_closed_tour(tour, n, start=start)

    return TSPSolution(
        tour=tour,
        cost=float(best_cost),
        algorithm="held_karp_exact",
        tier="EXACT",
        guarantee="EXACT_OPTIMUM",
        metric_verified=metric_ok,
        diagnostics={"states_evaluated": num_masks * m},
    )


def _hungarian_min_assignment(matrix: list[list[float]]) -> tuple[list[int], float]:
    """Pure-Python ``O(n^3)`` Kuhn-Munkres (Hungarian) minimum-cost linear assignment."""
    n = len(matrix)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            row_i0 = matrix[i0 - 1]
            delta = math.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [0] * n
    for j in range(1, n + 1):
        assignment[p[j] - 1] = j - 1
    total_cost = sum(matrix[i][assignment[i]] for i in range(n))
    return assignment, float(total_cost)


def _extract_directed_cycles(next_node: list[int]) -> list[list[int]]:
    """Decompose a permutation ``next_node`` into disjoint directed cycles."""
    n = len(next_node)
    visited = [False] * n
    cycles: list[list[int]] = []
    for start in range(n):
        if visited[start]:
            continue
        cycle: list[int] = []
        cur = start
        while not visited[cur]:
            visited[cur] = True
            cycle.append(cur)
            cur = next_node[cur]
        cycles.append(cycle)
    return cycles


def hungarian_subtour_fallback(
    cost_matrix: CostMatrix,
    *,
    start: int = 0,
) -> TSPSolution:
    """Tier-1 operational heuristic: Hungarian assignment + directed sub-tour merging.

    Handles arbitrary square asymmetric and non-metric cost matrices by solving
    the minimum-cost assignment relaxation (forbidding self-loops ``i -> i``) via
    Kuhn-Munkres and iteratively patching disjoint directed sub-tours using
    minimum-delta Karp-Steele edge swaps (preserving all edge orientations).

    Transparently reports ``guarantee=None`` because no worst-case approximation
    ratio holds on general asymmetric/non-metric graphs.
    """
    mat = _validate_general_cost_matrix(cost_matrix, start=start, allow_infinite_diagonal=True)
    n = len(mat)
    metric_ok = verify_metric_invariants(cost_matrix).is_metric

    if n == 1:
        return TSPSolution(
            tour=[start, start],
            cost=0.0,
            algorithm="hungarian_subtour_fallback",
            tier="TIER_1_HEURISTIC",
            guarantee=None,
            metric_verified=metric_ok,
            diagnostics={
                "assignment_lower_bound": 0.0,
                "initial_subtours": 1,
                "merges_performed": 0,
            },
        )

    if n == 2:
        other = 1 - start
        tour = [start, other, start]
        cost = mat[start][other] + mat[other][start]
        return TSPSolution(
            tour=tour,
            cost=float(cost),
            algorithm="hungarian_subtour_fallback",
            tier="TIER_1_HEURISTIC",
            guarantee=None,
            metric_verified=metric_ok,
            diagnostics={
                "assignment_lower_bound": float(cost),
                "initial_subtours": 1,
                "merges_performed": 0,
            },
        )

    # Construct assignment matrix with a large finite penalty forbidding self-loops i -> i.
    max_abs = max(
        abs(mat[i][j]) for i in range(n) for j in range(n) if i != j
    )
    big_m = (max_abs * n * 10.0) + 1e6
    assign_matrix = [
        [big_m if i == j else mat[i][j] for j in range(n)]
        for i in range(n)
    ]

    next_node, assignment_lb = _hungarian_min_assignment(assign_matrix)
    cycles = _extract_directed_cycles(next_node)
    initial_subtours = len(cycles)
    merges = 0

    # Iteratively patch two disjoint directed cycles via minimum-delta swap:
    # (u -> next_u, v -> next_v) => (u -> next_v, v -> next_u).
    while len(cycles) > 1:
        best_delta = math.inf
        best_pair: tuple[int, int] | None = None

        for a_idx in range(len(cycles)):
            cyc_a = cycles[a_idx]
            for b_idx in range(a_idx + 1, len(cycles)):
                cyc_b = cycles[b_idx]
                for u in cyc_a:
                    nu = next_node[u]
                    old_u = mat[u][nu]
                    row_u = mat[u]
                    for v in cyc_b:
                        nv = next_node[v]
                        delta = (row_u[nv] + mat[v][nu]) - (old_u + mat[v][nv])
                        if delta < best_delta:
                            best_delta = delta
                            best_pair = (u, v)

        assert best_pair is not None
        u_best, v_best = best_pair
        next_node[u_best], next_node[v_best] = next_node[v_best], next_node[u_best]
        merges += 1
        cycles = _extract_directed_cycles(next_node)

    tour = [start]
    cur = next_node[start]
    while cur != start:
        tour.append(cur)
        cur = next_node[cur]
    tour.append(start)

    validate_closed_tour(tour, n, start=start)
    final_cost = tour_cost(tour, mat)

    return TSPSolution(
        tour=tour,
        cost=float(final_cost),
        algorithm="hungarian_subtour_fallback",
        tier="TIER_1_HEURISTIC",
        guarantee=None,
        metric_verified=metric_ok,
        diagnostics={
            "assignment_lower_bound": float(assignment_lb),
            "initial_subtours": initial_subtours,
            "merges_performed": merges,
        },
    )


def _prim_mst(mat: list[list[float]], start: int = 0) -> tuple[list[tuple[int, int]], float]:
    """Dense ``O(n^2)`` Prim's Minimum Spanning Tree on a complete symmetric graph."""
    n = len(mat)
    in_tree = [False] * n
    min_edge = [math.inf] * n
    parent = [-1] * n
    min_edge[start] = 0.0

    edges: list[tuple[int, int]] = []
    total_weight = 0.0

    for _ in range(n):
        u = -1
        best = math.inf
        for v in range(n):
            if not in_tree[v] and min_edge[v] < best:
                best = min_edge[v]
                u = v
        assert u != -1
        in_tree[u] = True
        if parent[u] != -1:
            edges.append((parent[u], u))
            total_weight += best

        row_u = mat[u]
        for v in range(n):
            if not in_tree[v] and row_u[v] < min_edge[v]:
                min_edge[v] = row_u[v]
                parent[v] = u

    return edges, float(total_weight)


def _bitmask_dp_mwpm(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Exact bitmask DP minimum-weight perfect matching for small even ``m <= 16``."""
    m = len(weights)
    if m == 0:
        return []
    if m % 2 != 0:
        raise ValueError(f"Perfect matching requires even vertex count; got {m}.")

    full_mask = (1 << m) - 1
    memo: dict[int, float] = {0: 0.0}
    choice: dict[int, tuple[int, int]] = {}

    def solve(mask: int) -> float:
        if mask in memo:
            return memo[mask]
        first_bit = mask & -mask
        i = first_bit.bit_length() - 1
        rest = mask ^ first_bit
        best = math.inf
        best_j = -1
        sub = rest
        row_i = weights[i]
        while sub:
            jb = sub & -sub
            j = jb.bit_length() - 1
            cand = row_i[j] + solve(rest ^ jb)
            if cand < best:
                best = cand
                best_j = j
            sub ^= jb
        memo[mask] = best
        choice[mask] = (i, best_j)
        return best

    solve(full_mask)

    pairs: list[tuple[int, int]] = []
    cur = full_mask
    while cur:
        i, j = choice[cur]
        pairs.append((i, j))
        cur ^= (1 << i) | (1 << j)
    return pairs


def _edmonds_max_weight_matching(
    edges: list[tuple[int, int, int]],
    *,
    maxcardinality: bool = True,
) -> list[int]:
    """Exact ``O(V^3)`` Edmonds Blossom primal-dual maximum-weight matching.

    Adapted from Galil (1986) / van Rantwijk's primal-dual blossom formulation
    using exact integer-quantized weights (all arithmetic stays exact dyadic
    floating-point within IEEE-754's 53-bit mantissa when weights <= 10^9).
    Returns ``mate`` list where ``mate[v] == u`` if matched else ``-1``.
    """
    if not edges:
        return []

    nedge = len(edges)
    nvertex = 0
    for i, j, _ in edges:
        if i >= nvertex:
            nvertex = i + 1
        if j >= nvertex:
            nvertex = j + 1

    maxweight = max(0, max(w for _, _, w in edges))

    endpoint = [edges[p // 2][p % 2] for p in range(2 * nedge)]
    neighbend: list[list[int]] = [[] for _ in range(nvertex)]
    for k, (i, j, _) in enumerate(edges):
        neighbend[i].append(2 * k + 1)
        neighbend[j].append(2 * k)

    mate = [-1] * nvertex
    label = [0] * (2 * nvertex)
    labelend = [-1] * (2 * nvertex)
    inblossom = list(range(nvertex))
    blossomparent = [-1] * (2 * nvertex)
    blossomchilds: list[list[int] | None] = [None] * (2 * nvertex)
    blossombase = list(range(nvertex)) + [-1] * nvertex
    blossomendps: list[list[int] | None] = [None] * (2 * nvertex)
    bestedge = [-1] * (2 * nvertex)
    blossombestedges: list[list[int] | None] = [None] * (2 * nvertex)
    unusedblossoms = list(range(nvertex, 2 * nvertex))
    dualvar: list[float] = [float(maxweight)] * nvertex + [0.0] * nvertex
    allowedge = [False] * nedge
    queue: list[int] = []

    def slack(k: int) -> float:
        i, j, wt = edges[k]
        return dualvar[i] + dualvar[j] - 2.0 * wt

    def blossom_leaves(b: int) -> list[int]:
        if b < nvertex:
            return [b]
        leaves: list[int] = []
        children = blossomchilds[b]
        assert children is not None
        for t in children:
            if t < nvertex:
                leaves.append(t)
            else:
                leaves.extend(blossom_leaves(t))
        return leaves

    def assign_label(w: int, t: int, p: int) -> None:
        b = inblossom[w]
        label[w] = label[b] = t
        labelend[w] = labelend[b] = p
        bestedge[w] = bestedge[b] = -1
        if t == 1:
            queue.extend(blossom_leaves(b))
        elif t == 2:
            base = blossombase[b]
            assign_label(endpoint[mate[base]], 1, mate[base] ^ 1)

    def scan_blossom(v: int, w: int) -> int:
        path: list[int] = []
        base = -1
        while v != -1 or w != -1:
            b = inblossom[v]
            if label[b] & 4:
                base = blossombase[b]
                break
            path.append(b)
            label[b] = 5
            if labelend[b] == -1:
                v = -1
            else:
                v = endpoint[labelend[b]]
                b = inblossom[v]
                v = endpoint[labelend[b]]
            if w != -1:
                v, w = w, v
        for b in path:
            label[b] = 1
        return base

    def add_blossom(base: int, k: int) -> None:
        v, w, _ = edges[k]
        bb = inblossom[base]
        bv = inblossom[v]
        bw = inblossom[w]
        b = unusedblossoms.pop()
        blossombase[b] = base
        blossomparent[b] = -1
        blossomparent[bb] = b
        path: list[int] = []
        blossomchilds[b] = path
        endps: list[int] = []
        blossomendps[b] = endps

        while bv != bb:
            blossomparent[bv] = b
            path.append(bv)
            endps.append(labelend[bv])
            v = endpoint[labelend[bv]]
            bv = inblossom[v]
        path.append(bb)
        path.reverse()
        endps.reverse()
        endps.append(2 * k)

        while bw != bb:
            blossomparent[bw] = b
            path.append(bw)
            endps.append(labelend[bw] ^ 1)
            w = endpoint[labelend[bw]]
            bw = inblossom[w]

        label[b] = 1
        labelend[b] = labelend[bb]
        dualvar[b] = 0.0
        for leaf in blossom_leaves(b):
            if label[inblossom[leaf]] == 2:
                queue.append(leaf)
            inblossom[leaf] = b

        bestedgeto = [-1] * (2 * nvertex)
        for bv_sub in path:
            if blossombestedges[bv_sub] is None:
                nblists = [[p // 2 for p in neighbend[v_leaf]] for v_leaf in blossom_leaves(bv_sub)]
            else:
                nblists = [blossombestedges[bv_sub]]  # type: ignore[list-item]
            for nblist in nblists:
                for ek in nblist:
                    ei, ej, _ = edges[ek]
                    if inblossom[ej] == b:
                        ei, ej = ej, ei
                    bj = inblossom[ej]
                    if (
                        bj != b
                        and label[bj] == 1
                        and (bestedgeto[bj] == -1 or slack(ek) < slack(bestedgeto[bj]))
                    ):
                        bestedgeto[bj] = ek
            blossombestedges[bv_sub] = None
            bestedge[bv_sub] = -1

        blossombestedges[b] = [ek for ek in bestedgeto if ek != -1]
        bestedge[b] = -1
        for ek in blossombestedges[b]:  # type: ignore[union-attr]
            if bestedge[b] == -1 or slack(ek) < slack(bestedge[b]):
                bestedge[b] = ek

    def expand_blossom(b: int, endstage: bool) -> None:
        children = blossomchilds[b]
        endps = blossomendps[b]
        assert children is not None and endps is not None
        for s in children:
            blossomparent[s] = -1
            if s < nvertex:
                inblossom[s] = s
            elif endstage and dualvar[s] == 0.0:
                expand_blossom(s, endstage)
            else:
                for v_leaf in blossom_leaves(s):
                    inblossom[v_leaf] = s

        if (not endstage) and label[b] == 2:
            entrychild = inblossom[endpoint[labelend[b] ^ 1]]
            j = children.index(entrychild)
            if j & 1:
                j -= len(children)
                jstep = 1
                endptrick = 0
            else:
                jstep = -1
                endptrick = 1
            p = labelend[b]
            while j != 0:
                label[endpoint[p ^ 1]] = 0
                label[endpoint[endps[j - endptrick] ^ endptrick ^ 1]] = 0
                assign_label(endpoint[p ^ 1], 2, p)
                allowedge[endps[j - endptrick] // 2] = True
                j += jstep
                p = endps[j - endptrick] ^ endptrick
                allowedge[p // 2] = True
                j += jstep
            bv = children[j]
            label[endpoint[p ^ 1]] = label[bv] = 2
            labelend[endpoint[p ^ 1]] = labelend[bv] = p
            bestedge[bv] = -1
            j += jstep
            while children[j] != entrychild:
                bv = children[j]
                if label[bv] == 1:
                    j += jstep
                    continue
                v_hit = -1
                for v_leaf in blossom_leaves(bv):
                    if label[v_leaf] != 0:
                        v_hit = v_leaf
                        break
                if v_hit != -1:
                    label[v_hit] = 0
                    label[endpoint[mate[blossombase[bv]]]] = 0
                    assign_label(v_hit, 2, labelend[v_hit])
                j += jstep

        label[b] = labelend[b] = -1
        blossomchilds[b] = blossomendps[b] = None
        blossombase[b] = -1
        blossombestedges[b] = None
        bestedge[b] = -1
        unusedblossoms.append(b)

    def augment_blossom(b: int, v: int) -> None:
        t = v
        while blossomparent[t] != b:
            t = blossomparent[t]
        if t >= nvertex:
            augment_blossom(t, v)
        children = blossomchilds[b]
        endps = blossomendps[b]
        assert children is not None and endps is not None
        i = j = children.index(t)
        if i & 1:
            j -= len(children)
            jstep = 1
            endptrick = 0
        else:
            jstep = -1
            endptrick = 1
        while j != 0:
            j += jstep
            t = children[j]
            p = endps[j - endptrick] ^ endptrick
            if t >= nvertex:
                augment_blossom(t, endpoint[p])
            j += jstep
            t = children[j]
            if t >= nvertex:
                augment_blossom(t, endpoint[p ^ 1])
            mate[endpoint[p]] = p ^ 1
            mate[endpoint[p ^ 1]] = p
        blossomchilds[b] = children[i:] + children[:i]
        blossomendps[b] = endps[i:] + endps[:i]
        blossombase[b] = blossombase[blossomchilds[b][0]]

    def augment_matching(k: int) -> None:
        v, w, _ = edges[k]
        for s, p in ((v, 2 * k + 1), (w, 2 * k)):
            while True:
                bs = inblossom[s]
                if bs >= nvertex:
                    augment_blossom(bs, s)
                mate[s] = p
                if labelend[bs] == -1:
                    break
                t = endpoint[labelend[bs]]
                bt = inblossom[t]
                s = endpoint[labelend[bt]]
                j = endpoint[labelend[bt] ^ 1]
                if bt >= nvertex:
                    augment_blossom(bt, j)
                mate[j] = labelend[bt]
                p = labelend[bt] ^ 1

    # Main Edmonds primal-dual loop: at most nvertex stages.
    for _ in range(nvertex):
        label[:] = [0] * (2 * nvertex)
        bestedge[:] = [-1] * (2 * nvertex)
        blossombestedges[nvertex:] = [None] * nvertex
        allowedge[:] = [False] * nedge
        queue[:] = []

        for v in range(nvertex):
            if mate[v] == -1 and label[inblossom[v]] == 0:
                assign_label(v, 1, -1)

        augmented = False
        while True:
            while queue and not augmented:
                v = queue.pop()
                for p in neighbend[v]:
                    k = p // 2
                    w = endpoint[p]
                    if inblossom[v] == inblossom[w]:
                        continue
                    kslack = 0.0
                    if not allowedge[k]:
                        kslack = slack(k)
                        if kslack <= 0.0:
                            allowedge[k] = True
                    if allowedge[k]:
                        if label[inblossom[w]] == 0:
                            assign_label(w, 2, p ^ 1)
                        elif label[inblossom[w]] == 1:
                            base = scan_blossom(v, w)
                            if base >= 0:
                                add_blossom(base, k)
                            else:
                                augment_matching(k)
                                augmented = True
                                break
                        elif label[w] == 0:
                            label[w] = 2
                            labelend[w] = p ^ 1
                    elif label[inblossom[w]] == 1:
                        b = inblossom[v]
                        if bestedge[b] == -1 or kslack < slack(bestedge[b]):
                            bestedge[b] = k
                    elif label[w] == 0:
                        if bestedge[w] == -1 or kslack < slack(bestedge[w]):
                            bestedge[w] = k

            if augmented:
                break

            deltatype = -1
            delta = 0.0
            deltaedge = -1
            deltablossom = -1

            if not maxcardinality:
                deltatype = 1
                delta = min(dualvar[:nvertex])

            for v in range(nvertex):
                if label[inblossom[v]] == 0 and bestedge[v] != -1:
                    d = slack(bestedge[v])
                    if deltatype == -1 or d < delta:
                        delta = d
                        deltatype = 2
                        deltaedge = bestedge[v]

            for b in range(2 * nvertex):
                if blossomparent[b] == -1 and label[b] == 1 and bestedge[b] != -1:
                    d = slack(bestedge[b]) / 2.0
                    if deltatype == -1 or d < delta:
                        delta = d
                        deltatype = 3
                        deltaedge = bestedge[b]

            for b in range(nvertex, 2 * nvertex):
                if (
                    blossombase[b] >= 0
                    and blossomparent[b] == -1
                    and label[b] == 2
                    and (deltatype == -1 or dualvar[b] < delta)
                ):
                    delta = dualvar[b]
                    deltatype = 4
                    deltablossom = b

            if deltatype == -1:
                deltatype = 1
                delta = max(0.0, min(dualvar[:nvertex]))

            for v in range(nvertex):
                if label[inblossom[v]] == 1:
                    dualvar[v] -= delta
                elif label[inblossom[v]] == 2:
                    dualvar[v] += delta
            for b in range(nvertex, 2 * nvertex):
                if blossombase[b] >= 0 and blossomparent[b] == -1:
                    if label[b] == 1:
                        dualvar[b] += delta
                    elif label[b] == 2:
                        dualvar[b] -= delta

            if deltatype == 1:
                break
            elif deltatype == 2:
                allowedge[deltaedge] = True
                i, j, _ = edges[deltaedge]
                if label[inblossom[i]] == 0:
                    i, j = j, i
                queue.append(i)
            elif deltatype == 3:
                allowedge[deltaedge] = True
                i, _, _ = edges[deltaedge]
                queue.append(i)
            elif deltatype == 4:
                expand_blossom(deltablossom, False)

        if not augmented:
            break

        for b in range(nvertex, 2 * nvertex):
            if blossomparent[b] == -1 and blossombase[b] >= 0 and label[b] == 1 and dualvar[b] == 0.0:
                expand_blossom(b, True)

    result = [-1] * nvertex
    for v in range(nvertex):
        if mate[v] >= 0:
            result[v] = endpoint[mate[v]]
    return result


def min_weight_perfect_matching(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Compute an exact minimum-weight perfect matching on a complete symmetric graph.

    Uses exact polynomial-time ``O(m^3)`` Edmonds Blossom primal-dual matching
    with normalized integer weights (exact dyadic arithmetic in IEEE-754 float).
    """
    m = len(weights)
    if m == 0:
        return []
    if m % 2 != 0:
        raise ValueError(f"Minimum-weight perfect matching requires even vertex count; got {m}.")
    if m == 2:
        return [(0, 1)]

    max_w = max(weights[i][j] for i in range(m) for j in range(i + 1, m))
    # Quantize to [0, 10^8] so all dual/slack arithmetic fits comfortably in 53-bit exact mantissa.
    scale = (10**8 / max_w) if max_w > 0.0 else 1.0
    max_int = int(round(max_w * scale)) + 1

    edmonds_edges: list[tuple[int, int, int]] = []
    for i in range(m):
        for j in range(i + 1, m):
            cost_int = int(round(weights[i][j] * scale))
            edmonds_edges.append((i, j, max_int - cost_int))

    mate = _edmonds_max_weight_matching(edmonds_edges, maxcardinality=True)
    pairs: list[tuple[int, int]] = []
    for i in range(m):
        j = mate[i]
        if j < 0:
            raise RuntimeError("Edmonds blossom solver failed to find a perfect matching.")
        if i < j:
            pairs.append((i, j))
    return pairs


def _hierholzer_eulerian_circuit(
    num_vertices: int,
    multigraph_edges: list[tuple[int, int]],
    *,
    start: int = 0,
) -> list[int]:
    """Compute a closed Eulerian circuit over an even-degree connected multigraph."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(num_vertices)]
    for edge_id, (u, v) in enumerate(multigraph_edges):
        adj[u].append((v, edge_id))
        adj[v].append((u, edge_id))

    used = [False] * len(multigraph_edges)
    next_idx = [0] * num_vertices
    stack = [start]
    circuit: list[int] = []

    while stack:
        u = stack[-1]
        adj_u = adj[u]
        idx = next_idx[u]
        while idx < len(adj_u) and used[adj_u[idx][1]]:
            idx += 1
        next_idx[u] = idx
        if idx < len(adj_u):
            v, eid = adj_u[idx]
            next_idx[u] = idx + 1
            used[eid] = True
            stack.append(v)
        else:
            circuit.append(stack.pop())

    circuit.reverse()
    return circuit


def christofides_tsp(
    cost_matrix: CostMatrix,
    *,
    start: int = 0,
    tol: float = 1e-9,
) -> TSPSolution:
    """Tier-2 conditional ``3/2``-approximation for undirected metric Closed-Tour TSP.

    Strictly enforces ``verify_metric_invariants(cost_matrix, tol=tol)`` before
    running, raising ``MetricInvariantError`` if symmetry, completeness,
    non-negativity, zero diagonal, or the triangle inequality fail.

    Pipeline:
    1. Build Minimum Spanning Tree via Prim's algorithm (``w(MST) <= OPT``).
    2. Identify odd-degree vertices ``O`` of MST and compute an exact
       Minimum-Weight Perfect Matching ``M`` via Edmonds Blossom (``w(M) <= OPT/2``).
    3. Combine ``MST U M`` into an even-degree multigraph and extract an Eulerian
       circuit via Hierholzer's algorithm (``w(W) <= 3/2 * OPT``).
    4. Apply metric shortcutting from ``start``, preserving first visits only
       (``ALG <= w(W) <= 3/2 * OPT``).
    """
    report = verify_metric_invariants(cost_matrix, tol=tol)
    if not report.is_metric:
        raise MetricInvariantError(report)

    n = report.num_vertices
    if not (0 <= start < n):
        raise ValueError(f"start vertex {start} out of range [0, {n - 1}].")

    mat = [[float(cost_matrix[i][j]) for j in range(n)] for i in range(n)]

    if n == 1:
        return TSPSolution(
            tour=[start, start],
            cost=0.0,
            algorithm="christofides_3_2_approx",
            tier="TIER_2_METRIC_APPROX",
            guarantee="<= 1.5 * OPT",
            metric_verified=True,
            diagnostics={
                "mst_weight": 0.0,
                "odd_vertices_count": 0,
                "matching_weight": 0.0,
                "eulerian_weight": 0.0,
                "shortcut_savings": 0.0,
            },
        )

    if n == 2:
        other = 1 - start
        tour = [start, other, start]
        cost = mat[start][other] + mat[other][start]
        return TSPSolution(
            tour=tour,
            cost=float(cost),
            algorithm="christofides_3_2_approx",
            tier="TIER_2_METRIC_APPROX",
            guarantee="<= 1.5 * OPT",
            metric_verified=True,
            diagnostics={
                "mst_weight": float(mat[start][other]),
                "odd_vertices_count": 2,
                "matching_weight": float(mat[start][other]),
                "eulerian_weight": float(cost),
                "shortcut_savings": 0.0,
            },
        )

    # Step 1: Prim's MST.
    mst_edges, mst_weight = _prim_mst(mat, start=start)

    # Step 2: Odd-degree vertices & exact MWPM via Edmonds Blossom.
    degree = [0] * n
    for u, v in mst_edges:
        degree[u] += 1
        degree[v] += 1
    odd_vertices = [v for v in range(n) if degree[v] % 2 == 1]
    assert len(odd_vertices) % 2 == 0  # Handshaking lemma.

    odd_submatrix = [
        [mat[u][v] for v in odd_vertices]
        for u in odd_vertices
    ]
    local_matching = min_weight_perfect_matching(odd_submatrix)
    matching_edges = [(odd_vertices[i], odd_vertices[j]) for i, j in local_matching]
    matching_weight = sum(mat[u][v] for u, v in matching_edges)

    # Step 3: Multigraph union MST U M + Hierholzer Eulerian circuit.
    multigraph_edges = mst_edges + matching_edges
    euler_circuit = _hierholzer_eulerian_circuit(n, multigraph_edges, start=start)
    eulerian_weight = mst_weight + matching_weight

    # Step 4: Metric shortcutting keeping first visit of each stop.
    seen: set[int] = set()
    tour: list[int] = []
    for node in euler_circuit:
        if node not in seen:
            seen.add(node)
            tour.append(node)
    tour.append(start)

    validate_closed_tour(tour, n, start=start)
    final_cost = tour_cost(tour, mat)

    return TSPSolution(
        tour=tour,
        cost=float(final_cost),
        algorithm="christofides_3_2_approx",
        tier="TIER_2_METRIC_APPROX",
        guarantee="<= 1.5 * OPT",
        metric_verified=True,
        diagnostics={
            "mst_weight": float(mst_weight),
            "odd_vertices_count": len(odd_vertices),
            "matching_weight": float(matching_weight),
            "eulerian_weight": float(eulerian_weight),
            "shortcut_savings": float(max(0.0, eulerian_weight - final_cost)),
        },
    )


def solve_drone_tsp(
    cost_matrix: CostMatrix,
    *,
    start: int = 0,
    tol: float = 1e-9,
) -> TSPSolution:
    """Two-tier SwiftCart dispatcher: Tier-2 Christofides if metric, else Tier-1 Hungarian."""
    report = verify_metric_invariants(cost_matrix, tol=tol)
    if report.is_metric:
        return christofides_tsp(cost_matrix, start=start, tol=tol)
    return hungarian_subtour_fallback(cost_matrix, start=start)
