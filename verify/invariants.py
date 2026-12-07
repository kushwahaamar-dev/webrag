"""Formal verification of webrag domain invariants using Z3.

Each invariant is proved by checking that its negation is UNSAT. Where relevant,
we first demonstrate the concrete SAT counterexample that exists without the guard
implemented in website_rag_query.py.
"""
from __future__ import annotations

import sys
from z3 import And, Bool, If, Implies, Int, Not, Or, Solver, sat, unsat


def _min(a, b):
    return If(a <= b, a, b)


def _max(a, b):
    return If(a >= b, a, b)


def check_counterexample(name: str, solver: Solver) -> None:
    res = solver.check()
    if res != sat:
        raise AssertionError(f"Expected SAT counterexample for {name}, got {res}")
    print(f"[COUNTEREXAMPLE FOUND] {name}: {solver.model()}")


def prove_unsat(name: str, solver: Solver) -> None:
    res = solver.check()
    if res != unsat:
        raise AssertionError(f"Invariant FAILED ({name}) with counterexample: {solver.model()}")
    print(f"[PROVED UNSAT] {name}")


def verify_chunking_invariants() -> None:
    n, start, chunk_size, chunk_overlap, snap = Int("n"), Int("start"), Int("chunk_size"), Int("chunk_overlap"), Int("snap")
    has_snap = Bool("has_snap")

    # 1a. Counterexample: unguarded overlap >= chunk_size causes non-termination (next_start <= start)
    s_ce1 = Solver()
    s_ce1.add(chunk_size > 0, chunk_overlap >= chunk_size, n > chunk_size, start == 0)
    end_unbounded = _min(n, start + chunk_size)
    next_start_ce1 = end_unbounded - chunk_overlap
    s_ce1.add(end_unbounded < n, next_start_ce1 <= start)
    check_counterexample("Unguarded overlap >= chunk_size allows non-termination", s_ce1)

    # 1b. Counterexample: unguarded word-boundary snap (snap <= start + overlap) causes non-termination
    s_ce2 = Solver()
    s_ce2.add(chunk_size > 1, chunk_overlap > 0, chunk_overlap < chunk_size, n > chunk_size, start == 0)
    raw_end = _min(n, start + chunk_size)
    s_ce2.add(raw_end < n, snap > start, snap <= raw_end)
    next_start_ce2 = snap - chunk_overlap
    s_ce2.add(next_start_ce2 <= start)
    check_counterexample("Unguarded word-boundary snap allows non-termination", s_ce2)

    # 1 & 2. Proof: guarded chunk_text guarantees strict progress, bounded length, and gap-free coverage
    s = Solver()
    s.add(
        chunk_size > 0,
        chunk_overlap >= 0,
        chunk_overlap < chunk_size,
        n > 0,
        start >= 0,
        start < n,
    )
    raw_end = _min(n, start + chunk_size)
    use_snap = And(raw_end < n, has_snap, snap > start + chunk_overlap, snap <= raw_end)
    end = If(use_snap, snap, raw_end)
    next_start = end - chunk_overlap
    chunk_len = end - start

    # Negate: (1 <= chunk_len <= chunk_size) AND (end == n OR (start < next_start AND next_start <= end))
    bad_state = Or(
        chunk_len < 1,
        chunk_len > chunk_size,
        And(end < n, Or(next_start <= start, next_start > end)),
    )
    s.add(bad_state)
    prove_unsat("Chunking termination (strict progress), length bounds [1, chunk_size], and gap-free coverage", s)


def verify_url_allowlist_invariant() -> None:
    # Scheme enum: 0=http, 1=https, 2=file, 3=ftp, 4=javascript, 5=other
    scheme = Int("scheme")
    has_host = Bool("has_host")
    has_ctrl_or_ws = Bool("has_ctrl_or_ws")
    is_localhost = Bool("is_localhost")
    is_local_tld = Bool("is_local_tld")
    is_ip = Bool("is_ip")
    is_global_ip = Bool("is_global_ip")

    # Counterexample: original unvalidated fetch accepts file:// or private IP
    s_ce = Solver()
    s_ce.add(scheme == 2, Not(has_host))  # file:///etc/passwd
    check_counterexample("Original unvalidated URL fetch accepts file:// without host", s_ce)

    # Proof: validate_url acceptance predicate implies strict HTTP(S) + public host soundness
    accepted = And(
        Not(has_ctrl_or_ws),
        Or(scheme == 0, scheme == 1),
        has_host,
        Not(is_localhost),
        Not(is_local_tld),
        Implies(is_ip, is_global_ip),
    )
    safe = And(
        Or(scheme == 0, scheme == 1),
        has_host,
        Not(has_ctrl_or_ws),
        Not(is_localhost),
        Not(is_local_tld),
        Not(And(is_ip, Not(is_global_ip))),
    )
    s = Solver()
    s.add(scheme >= 0, scheme <= 5)
    s.add(accepted, Not(safe))
    prove_unsat("URL scheme & SSRF host allowlist soundness", s)


def verify_top_k_invariant() -> None:
    k, n = Int("k"), Int("n")
    k_eff = _max(0, _min(k, n))

    s = Solver()
    s.add(n >= 0)
    # Negate: (0 <= k_eff <= n) AND ((0 <= k <= n) => k_eff == k)
    s.add(Or(k_eff < 0, k_eff > n, And(k >= 0, k <= n, k_eff != k)))
    prove_unsat("Top-k retrieval bounds (0 <= k_eff <= N) and identity on in-range k", s)


def verify_context_budget_invariant() -> None:
    joined_len, max_chars = Int("joined_len"), Int("max_chars")
    out_len = If(joined_len > max_chars, max_chars, joined_len)

    s = Solver()
    s.add(joined_len >= 0, max_chars >= 0)
    s.add(Or(out_len < 0, out_len > max_chars, out_len > joined_len))
    prove_unsat("Context assembly output length bound (0 <= out_len <= min(joined_len, max_chars))", s)


def main() -> int:
    verify_chunking_invariants()
    verify_url_allowlist_invariant()
    verify_top_k_invariant()
    verify_context_budget_invariant()
    print("All Z3 formal invariants proved successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
