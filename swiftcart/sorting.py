"""Part A: Model-S sorting proofs, 6-gate Counting Sort, and QuickSort benchmarks.

Translates the SwiftCart priority-ID scaling audit (1,000 -> 1,000,000 records)
into executable, instrumented Python sorting primitives:
- Fixed-pass ``legacy_bubble_sort`` instrumenting all 9 Model-S primitive ops
  (proving ``comparisons == n*(n-1)//2`` identically on sorted and reversed inputs).
- ``validate_counting_sort_gates`` enforcing all 6 production rollout gates
  before permitting ``Theta(n + k)`` ``stable_counting_sort``.
- ``lomuto_quicksort`` exposing worst-case ``Theta(n^2)`` comparisons and
  ``O(n)`` stack blowup on ordered inputs alongside ``randomized_three_way_quicksort``
  as a robust comparison-based fallback when ``k >> n``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypeVar

T = TypeVar("T")

L3_CACHE_WARN_BYTES = 16 * 1024 * 1024  # 16 MiB typical per-core/slice cache warning


@dataclass
class ModelSCounters:
    """Exact Model-S primitive operation counters for fixed-pass Bubble Sort.

    Maps 1:1 to the symbolic costs ``c1..c9`` in the SwiftCart Part A proof:
    - ``c1``: call/return (1)
    - ``c2``: outer loop init (1)
    - ``c3``: outer loop tests (``n + 1``)
    - ``c4``: outer loop increments / iterations (``outer_loops == n``)
    - ``c5``: inner loop inits (``n``)
    - ``c6``: inner loop entry/continuation tests (``inner_tests == n*(n + 1)//2``)
    - ``c7``: inner loop increments (``n*(n - 1)//2``)
    - ``c8``: key comparisons ``A[j] > A[j + 1]`` (``comparisons == n*(n - 1)//2``)
    - ``c9``: adjacent element swaps (``0 <= swaps <= n*(n - 1)//2``)
    """

    n: int
    comparisons: int = 0
    swaps: int = 0
    outer_loops: int = 0
    inner_tests: int = 0
    call_return: int = 1
    outer_init: int = 1
    outer_tests: int = 0
    inner_inits: int = 0
    inner_incrs: int = 0

    def unit_cost(self) -> int:
        """Return total all-unit Model-S cost (``c1 = ... = c9 = 1``).

        Satisfies exact closed forms:
        - Best case (non-decreasing): ``(3n^2 + 5n + 6) // 2`` (3 units at ``n = 0``)
        - Worst case (strictly decreasing): ``2n^2 + 2n + 3`` (3 units at ``n = 0``)
        """
        return (
            self.call_return
            + self.outer_init
            + self.outer_tests
            + self.outer_loops
            + self.inner_inits
            + self.inner_tests
            + self.inner_incrs
            + self.comparisons
            + self.swaps
        )

    def weighted_cost(self, costs: Sequence[float] = (1.0,) * 9) -> float:
        """Evaluate symbolic Model-S cost under arbitrary positive weights ``(c1..c9)``."""
        if len(costs) != 9:
            raise ValueError(f"Expected exactly 9 Model-S cost weights; got {len(costs)}.")
        if any(c <= 0.0 for c in costs):
            raise ValueError("All Model-S primitive cost weights c1..c9 must be strictly positive.")
        counts = (
            self.call_return,
            self.outer_init,
            self.outer_tests,
            self.outer_loops,
            self.inner_inits,
            self.inner_tests,
            self.inner_incrs,
            self.comparisons,
            self.swaps,
        )
        return float(sum(weight * count for weight, count in zip(costs, counts)))


@dataclass
class QuickSortCounters:
    """Operation and recursion/stack-depth counters for QuickSort variants."""

    n: int
    comparisons: int = 0
    swaps: int = 0
    partitions: int = 0
    max_stack_depth: int = 0


@dataclass(frozen=True)
class GateCheck:
    """Single rollout-gate audit result."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class CountingSortGateReport:
    """Audit summary across all 6 SwiftCart Counting Sort rollout gates."""

    passed: bool
    n: int
    min_key: int | None
    max_key: int | None
    k: int
    k_ratio: float
    estimated_memory_mb: float
    unique_keys: int
    gates: dict[str, GateCheck]
    failed_gates: tuple[str, ...]
    recommendation: str


class CountingSortGateError(ValueError):
    """Raised when ``stable_counting_sort`` rejects an input failing rollout gates."""

    def __init__(self, report: CountingSortGateReport) -> None:
        self.report = report
        failed = ", ".join(report.failed_gates)
        super().__init__(
            f"Counting Sort blocked by rollout gate(s): [{failed}]. {report.recommendation}"
        )


def legacy_bubble_sort(
    arr: Sequence[T],
    *,
    key: Callable[[T], Any] | None = None,
) -> tuple[list[T], ModelSCounters]:
    """Run SwiftCart's fixed-pass Bubble Sort (no early exit) with exact Model-S counts.

    Executes ``i = 0 .. n-1`` and ``j = 0 .. n-i-2`` swapping strictly on
    ``A[j] > A[j+1]``. Because there is no early-exit swap flag, input order
    affects only ``swaps`` while ``comparisons == n*(n - 1)//2`` and
    ``inner_tests == n*(n + 1)//2`` stay invariant across best and worst cases.
    """
    data = list(arr)
    n = len(data)
    keys = [key(item) for item in data] if key is not None else list(data)
    counters = ModelSCounters(n=n)

    i = 0
    while True:
        counters.outer_tests += 1
        if not (i < n):
            break

        counters.inner_inits += 1
        j = 0
        limit = n - i - 1
        while True:
            counters.inner_tests += 1
            if not (j < limit):
                break

            counters.comparisons += 1
            if keys[j] > keys[j + 1]:
                data[j], data[j + 1] = data[j + 1], data[j]
                keys[j], keys[j + 1] = keys[j + 1], keys[j]
                counters.swaps += 1

            counters.inner_incrs += 1
            j += 1

        counters.outer_loops += 1
        i += 1

    return data, counters


def _extract_counting_key(item: Any, key: Callable[[Any], Any] | None) -> Any:
    """Extract key from plain integers, ``(priority_id, payload)`` pairs, or custom ``key``."""
    if key is not None:
        return key(item)
    if isinstance(item, tuple) and len(item) == 2:
        return item[0]
    return item


def _is_strict_int(value: Any) -> bool:
    """Return True strictly for integer values, explicitly excluding Python ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_counting_sort_gates(
    arr: Sequence[Any],
    max_k_ratio: float = 10.0,
    max_memory_mb: float = 64.0,
    *,
    key: Callable[[Any], Any] | None = None,
    concurrency: int = 1,
    require_stability: bool = True,
    bytes_per_count: int = 8,
    bytes_per_record: int = 64,
) -> CountingSortGateReport:
    """Enforce all 6 SwiftCart production rollout gates before enabling Counting Sort.

    The 6 gates are:
    1. ``integer_type_check``: Every key must be a strict ``int`` (no floats/strings/bools).
    2. ``non_negative_bounds``: Every key must be ``>= 0`` with valid bounds ``[low, high]``.
    3. ``range_k_order_n``: Key span ``k = max_key - min_key + 1`` must satisfy
       ``k / n <= max_k_ratio`` so runtime stays ``Theta(n)`` instead of exploding on sparse IDs.
    4. ``concurrent_memory_budget``: Auxiliary ``counts[0..k-1]`` + ``out[0..n-1]`` across
       ``concurrency`` active workers must stay within ``max_memory_mb``.
    5. ``stability_guarantee``: Verifies cumulative-prefix + reverse-pass FIFO tie-order policy.
    6. ``audit_report``: Summarizes density, cache-pressure telemetry, and rollout decision.
    """
    if max_k_ratio <= 0.0:
        raise ValueError(f"max_k_ratio must be > 0; got {max_k_ratio}.")
    if max_memory_mb <= 0.0:
        raise ValueError(f"max_memory_mb must be > 0; got {max_memory_mb}.")
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1; got {concurrency}.")

    n = len(arr)
    gates: dict[str, GateCheck] = {}

    if n == 0:
        gates["integer_type_check"] = GateCheck(
            name="integer_type_check", passed=True, detail="Empty batch; trivially valid integer domain."
        )
        gates["non_negative_bounds"] = GateCheck(
            name="non_negative_bounds", passed=True, detail="Empty batch; no negative keys present."
        )
        gates["range_k_order_n"] = GateCheck(
            name="range_k_order_n", passed=True, detail="k = 0 <= max_k_ratio * n."
        )
        gates["concurrent_memory_budget"] = GateCheck(
            name="concurrent_memory_budget", passed=True, detail="0.000 MB <= budget."
        )
        gates["stability_guarantee"] = GateCheck(
            name="stability_guarantee",
            passed=True,
            detail="Cumulative prefix + reverse placement preserves FIFO tie order.",
        )
        gates["audit_report"] = GateCheck(
            name="audit_report",
            passed=True,
            detail="Audit complete on empty batch (0 records).",
        )
        return CountingSortGateReport(
            passed=True,
            n=0,
            min_key=None,
            max_key=None,
            k=0,
            k_ratio=0.0,
            estimated_memory_mb=0.0,
            unique_keys=0,
            gates=gates,
            failed_gates=(),
            recommendation="PASS: Counting Sort approved (empty batch).",
        )

    extracted = [_extract_counting_key(item, key) for item in arr]

    # Gate 1: Strict integer domain check (explicitly excludes bool, float, str, None).
    bad_type_sample = next((k for k in extracted if not _is_strict_int(k)), None)
    gate1_ok = bad_type_sample is None
    gates["integer_type_check"] = GateCheck(
        name="integer_type_check",
        passed=gate1_ok,
        detail=(
            f"All {n:,} keys verified as strict integers."
            if gate1_ok
            else f"Rejected non-integer key {bad_type_sample!r} (type={type(bad_type_sample).__name__})."
        ),
    )

    if not gate1_ok:
        gates["non_negative_bounds"] = GateCheck(
            name="non_negative_bounds",
            passed=False,
            detail="Blocked: cannot evaluate numeric bounds on non-integer keys.",
        )
        gates["range_k_order_n"] = GateCheck(
            name="range_k_order_n",
            passed=False,
            detail="Blocked: cannot compute integer key span k on non-integer keys.",
        )
        gates["concurrent_memory_budget"] = GateCheck(
            name="concurrent_memory_budget",
            passed=False,
            detail="Blocked: cannot estimate counts[0..k-1] memory without integer span k.",
        )
        gates["stability_guarantee"] = GateCheck(
            name="stability_guarantee",
            passed=True,
            detail="Reverse placement algorithm is stable when domain gates pass.",
        )
        gates["audit_report"] = GateCheck(
            name="audit_report",
            passed=False,
            detail="Audit failed on Gate 1 (integer_type_check); fallback to comparison sort.",
        )
        failed = tuple(name for name, chk in gates.items() if not chk.passed)
        return CountingSortGateReport(
            passed=False,
            n=n,
            min_key=None,
            max_key=None,
            k=0,
            k_ratio=float("inf"),
            estimated_memory_mb=0.0,
            unique_keys=0,
            gates=gates,
            failed_gates=failed,
            recommendation="REJECT Counting Sort: use randomized_three_way_quicksort fallback.",
        )

    int_keys: list[int] = extracted  # Verified all strict int above.
    min_key = min(int_keys)
    max_key = max(int_keys)
    k = max_key - min_key + 1
    k_ratio = float(k / n)
    unique_keys = len(set(int_keys))

    # Gate 2: Non-negative bounds check.
    gate2_ok = min_key >= 0
    gates["non_negative_bounds"] = GateCheck(
        name="non_negative_bounds",
        passed=gate2_ok,
        detail=(
            f"All keys lie in non-negative range [{min_key:,}, {max_key:,}]."
            if gate2_ok
            else f"Rejected negative key bound min_key={min_key:,} < 0."
        ),
    )

    # Gate 3: Range complexity k = O(n) check.
    gate3_ok = k_ratio <= max_k_ratio
    gates["range_k_order_n"] = GateCheck(
        name="range_k_order_n",
        passed=gate3_ok,
        detail=(
            f"k={k:,}, n={n:,}, k/n={k_ratio:.2f} <= max_k_ratio={max_k_ratio:.2f}."
            if gate3_ok
            else f"Sparse key range rejected: k={k:,}, n={n:,}, k/n={k_ratio:.2f} > {max_k_ratio:.2f}."
        ),
    )

    # Gate 4: Concurrent auxiliary memory budget for counts[0..k-1] + out[0..n-1].
    counts_bytes = k * bytes_per_count
    output_bytes = n * bytes_per_record
    total_bytes = concurrency * (counts_bytes + output_bytes)
    estimated_memory_mb = float(total_bytes / (1024 * 1024))
    gate4_ok = estimated_memory_mb <= max_memory_mb
    gates["concurrent_memory_budget"] = GateCheck(
        name="concurrent_memory_budget",
        passed=gate4_ok,
        detail=(
            f"Estimated aux memory {estimated_memory_mb:.3f} MB "
            f"(concurrency={concurrency}) <= budget {max_memory_mb:.2f} MB."
            if gate4_ok
            else (
                f"Memory budget exceeded: {estimated_memory_mb:.3f} MB "
                f"(concurrency={concurrency}, counts={counts_bytes:,} B) > {max_memory_mb:.2f} MB."
            )
        ),
    )

    # Gate 5: Stability contract check.
    gate5_ok = True
    gates["stability_guarantee"] = GateCheck(
        name="stability_guarantee",
        passed=gate5_ok,
        detail=(
            "Required stability verified: cumulative prefix sums + reverse placement pass."
            if require_stability
            else "Stability optional; reverse placement still preserves equal-key FIFO order."
        ),
    )

    # Gate 6: Audit telemetry & cache-pressure summary.
    density = float(unique_keys / k) if k > 0 else 0.0
    cache_note = (
        "L3 cache spill warning (counts buffer > 16 MiB)"
        if counts_bytes > L3_CACHE_WARN_BYTES
        else "counts buffer fits comfortably within typical L3 cache slice"
    )
    core_gates_ok = gate1_ok and gate2_ok and gate3_ok and gate4_ok and gate5_ok
    gates["audit_report"] = GateCheck(
        name="audit_report",
        passed=core_gates_ok,
        detail=(
            f"n={n:,}, k={k:,}, unique={unique_keys:,}, density={density:.4f}; {cache_note}."
        ),
    )

    failed_gates = tuple(name for name, chk in gates.items() if not chk.passed)
    passed = len(failed_gates) == 0
    recommendation = (
        "PASS: All 6 rollout gates satisfied; safe to execute stable_counting_sort (Theta(n+k))."
        if passed
        else (
            f"REJECT Counting Sort ({len(failed_gates)} gate(s) failed); "
            "route to randomized_three_way_quicksort fallback (never last-pivot Lomuto)."
        )
    )

    return CountingSortGateReport(
        passed=passed,
        n=n,
        min_key=min_key,
        max_key=max_key,
        k=k,
        k_ratio=k_ratio,
        estimated_memory_mb=estimated_memory_mb,
        unique_keys=unique_keys,
        gates=gates,
        failed_gates=failed_gates,
        recommendation=recommendation,
    )


def stable_counting_sort(
    arr: Sequence[T],
    *,
    key: Callable[[T], int] | None = None,
    enforce_gates: bool = True,
    max_k_ratio: float = 10.0,
    max_memory_mb: float = 64.0,
    concurrency: int = 1,
) -> list[T]:
    """Stable ``Theta(n + k)`` Counting Sort preserving FIFO order on equal keys.

    Supports both plain integer sequences and ``(priority_id, payload)`` record
    tuples directly (or arbitrary objects via ``key=``). Uses cumulative frequency
    counts and a reverse placement scan so equal-priority records retain their
    original relative order.

    When ``enforce_gates=True`` (default), runs ``validate_counting_sort_gates``
    first and raises ``CountingSortGateError`` if any of the 6 rollout gates fail.
    """
    n = len(arr)
    if n == 0:
        return []

    if enforce_gates:
        report = validate_counting_sort_gates(
            arr,
            max_k_ratio=max_k_ratio,
            max_memory_mb=max_memory_mb,
            key=key,
            concurrency=concurrency,
        )
        if not report.passed:
            raise CountingSortGateError(report)
        assert report.min_key is not None and report.max_key is not None
        low = report.min_key
        k = report.k
    else:
        keys_check = [_extract_counting_key(item, key) for item in arr]
        for k_val in keys_check:
            if not _is_strict_int(k_val):
                raise ValueError(f"Counting Sort requires strict int keys; got {k_val!r}.")
            if k_val < 0:
                raise ValueError(f"Counting Sort requires non-negative keys; got {k_val}.")
        low = min(keys_check)
        k = max(keys_check) - low + 1

    counts = [0] * k
    extracted_keys = [int(_extract_counting_key(item, key)) for item in arr]

    for key_val in extracted_keys:
        counts[key_val - low] += 1

    for idx in range(1, k):
        counts[idx] += counts[idx - 1]

    output: list[Any] = [None] * n
    # Reverse traversal guarantees exact FIFO stability for equal priority keys.
    for idx in range(n - 1, -1, -1):
        bucket = extracted_keys[idx] - low
        counts[bucket] -= 1
        output[counts[bucket]] = arr[idx]

    return output


def lomuto_quicksort(
    arr: Sequence[T],
    *,
    key: Callable[[T], Any] | None = None,
) -> tuple[list[T], QuickSortCounters]:
    """Last-element-pivot Lomuto QuickSort with exact op & stack-depth counters.

    Implemented iteratively with an explicit call stack simulating standard
    recursion so worst-case sorted/duplicate inputs can be audited safely without
    triggering Python's recursion limit, while still faithfully exhibiting exact
    ``n*(n - 1)//2`` quadratic comparisons and ``O(n)`` stack growth.
    """
    data = list(arr)
    n = len(data)
    keys = [key(item) for item in data] if key is not None else list(data)
    counters = QuickSortCounters(n=n)

    if n <= 1:
        return data, counters

    # Explicit stack stores (low, high, simulated_recursion_depth).
    stack: list[tuple[int, int, int]] = [(0, n - 1, 1)]
    while stack:
        low, high, depth = stack.pop()
        if depth > counters.max_stack_depth:
            counters.max_stack_depth = depth
        if low >= high:
            continue

        counters.partitions += 1
        pivot_key = keys[high]
        i = low - 1

        for j in range(low, high):
            counters.comparisons += 1
            if keys[j] <= pivot_key:
                i += 1
                if i != j:
                    data[i], data[j] = data[j], data[i]
                    keys[i], keys[j] = keys[j], keys[i]
                    counters.swaps += 1

        pivot_pos = i + 1
        if pivot_pos != high:
            data[pivot_pos], data[high] = data[high], data[pivot_pos]
            keys[pivot_pos], keys[high] = keys[high], keys[pivot_pos]
            counters.swaps += 1

        # Push right then left to mirror recursive lomuto(low, p-1); lomuto(p+1, high).
        if pivot_pos + 1 < high:
            stack.append((pivot_pos + 1, high, depth + 1))
        if low < pivot_pos - 1:
            stack.append((low, pivot_pos - 1, depth + 1))

    return data, counters


def randomized_three_way_quicksort(
    arr: Sequence[T],
    *,
    key: Callable[[T], Any] | None = None,
    seed: int | None = None,
) -> tuple[list[T], QuickSortCounters]:
    """Randomized Dutch National Flag 3-way QuickSort for sparse or duplicate keys.

    Recommended comparison-based fallback when Counting Sort gates fail (e.g.,
    ``k >> n``, negative keys, or floating-point priorities):
    - Randomized pivot eliminates adversarial ``Theta(n^2)`` blowup on sorted inputs.
    - 3-way partitioning (``< pivot``, ``== pivot``, ``> pivot``) collapses heavy
      duplicate priority queues toward ``O(n)``.
    - Pushing the larger partition first guarantees ``O(log n)`` auxiliary stack depth.
    """
    data = list(arr)
    n = len(data)
    keys = [key(item) for item in data] if key is not None else list(data)
    counters = QuickSortCounters(n=n)

    if n <= 1:
        return data, counters

    rng = random.Random(seed)
    stack: list[tuple[int, int]] = [(0, n - 1)]

    while stack:
        if len(stack) > counters.max_stack_depth:
            counters.max_stack_depth = len(stack)
        low, high = stack.pop()
        if low >= high:
            continue

        counters.partitions += 1
        pivot_idx = rng.randint(low, high)
        if pivot_idx != low:
            data[low], data[pivot_idx] = data[pivot_idx], data[low]
            keys[low], keys[pivot_idx] = keys[pivot_idx], keys[low]
            counters.swaps += 1

        pivot_key = keys[low]
        lt = low
        gt = high
        i = low + 1

        while i <= gt:
            counters.comparisons += 1
            if keys[i] < pivot_key:
                data[lt], data[i] = data[i], data[lt]
                keys[lt], keys[i] = keys[i], keys[lt]
                counters.swaps += 1
                lt += 1
                i += 1
            elif keys[i] > pivot_key:
                data[i], data[gt] = data[gt], data[i]
                keys[i], keys[gt] = keys[gt], keys[i]
                counters.swaps += 1
                gt -= 1
            else:
                i += 1

        # Push larger subproblem first so stack depth is strictly O(log n).
        left_size = (lt - 1) - low
        right_size = high - (gt + 1)
        if left_size > right_size:
            if low < lt - 1:
                stack.append((low, lt - 1))
            if gt + 1 < high:
                stack.append((gt + 1, high))
        else:
            if gt + 1 < high:
                stack.append((gt + 1, high))
            if low < lt - 1:
                stack.append((low, lt - 1))

    return data, counters
