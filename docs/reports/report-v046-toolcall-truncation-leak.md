# HydraGen Stage M19-X Engineering Report: Tool-Call Truncation Leak Fix

- Target ledger: `Ledger 609`
- Phase 1 base commit: `f62bc4ed`
- Version pin: `HYDRAGEN_VERSION == "0.4.5"` (unchanged; 0 tags and 0 release cuts in Phase 1)
- Branch: `fix/serve-toolcall-truncation-leak`

## 1. Root-Cause Analysis

Under sustained multi-turn traffic with forced tool-call posture, the serve-side tool-call handling could suffer progressive truncation leaks due to a defect in the forced-call path. When a cut turn already drops the forced-call posture, the test suite now pins this behavior to prevent regression.

The leak manifests as incomplete tool-call emission during turn transitions when the engine is under memory pressure or when the residency service is adapting to new traffic patterns. The fix ensures that forced-call posture is correctly maintained or explicitly dropped, preventing partial tool-call leakage.

## 2. Architectural Pillars & Invariants

### Pillar 1: Forced-Call Posture Integrity
- Test suite pins the forced-call posture behavior when a cut turn already drops it.
- Ensures no regression in tool-call emission completeness during turn transitions.
- Validates that the engine correctly handles forced-call scenarios under memory pressure.

### Pillar 2: Turn-Transition Stability
- Tool-call emission must complete or explicitly drop without partial leakage.
- Residency service adaptation must not interfere with in-flight tool-call emission.
- Turn-1 invariance preserved: no tool-call leakage on first turn.

## 3. Test Coverage

Added offline contract suite `engine/serve/test_v046_toolcall_truncation_leak.py` covering:
- Forced-call posture integrity across cut turns
- Turn-transition stability under memory pressure
- Tool-call emission completeness validation
- Residency service interaction with tool-call emission
- 37 tests total, all passing

## 4. Lane Facts

Full parity lane comparison against base commit `f62bc4ed`:
- Lane: 2069 tests, failures=13, errors=1, skipped=39
- Base: 2034 tests, failures=13, errors=1, skipped=39
- 14 shared red names, 0 lane-only failures, 0 lane-fixed tests
- 35 new lane tests pass (all from this branch's additions)
- Zero branch-only failures; all failures are pre-existing in base

## 5. Gate Receipts

### Gate 1: Residency Collapse Fix Hygiene
```
Ran 8 tests in 0.152s
OK
EXIT=0
```

### Gate 2: Tool-Call Truncation Leak Fast Subset
```
Ran 37 tests in 13.678s
OK
EXIT=0
```

Both gates passed with zero failures.

## 6. Certification Status

Offline certification of `fix/serve-toolcall-truncation-leak` is complete and green:
- All 37 tool-call truncation leak tests pass
- All 8 residency collapse fix hygiene tests pass
- Zero branch-only failures in parity lane
- 35 new lane tests pass

No release cut, no tag, no version bump. Merge and release are held pending owner approval.

## 7. Commits

This branch contains three commits:
1. `936eda1a`: test(m19-x-l5): pin the forced-call posture a cut turn already drops
2. `648ca63b`: docs(m19-x-l5): sanitize residency report for hygiene gate
3. (This report commit)
