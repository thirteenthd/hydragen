#!/usr/bin/env bash
# tools/gate1_run.sh - §354 T1 (§390): the diff-triggered Gate 1 runner for the strata/HydraGen engine.
#
#   tools/gate1_run.sh --build-dir <dir> [--base-ref <ref>] [--full-slow-kernel] [--no-quiesce]
#                      [--dry-run] [--bench-lock <file>] [--settle <seconds>]
#
# What it enforces, in order:
#   1. R1 quiesce before anything touches the device (unless --no-quiesce): no hydragen_v2_* process, the card
#      idle and nearly empty, enough free RAM, then a settle pause and a re-check.
#   2. Two label partitions, both checked (§391 ruling 2).  Census axis: count(-L gpu) + count(-L cpu) ==
#      count(all), empty intersection - what each test process touches.  Schedule axis: count(-L serial) +
#      count(-L parallel) == count(all), empty intersection - how the gate runs it.  An unlabeled or
#      dual-labeled registered test on either axis is a hard FAIL here, whatever CMake said.
#   3. The diff-trigger law: the slow_kernel families run only when --full-slow-kernel is given or the branch
#      changed a production file under engine/src/kernels/ or engine/src/prefill/.  Standalone test/parity
#      sources (a basename matching _(test|parity)[^/]*\.(cpp|cu)$) do not count: they are the harness, not the
#      code those families measure.  Otherwise Pass A runs -L serial -LE slow_kernel -j 1.
#   4. Pass A is the serial-exclusive set (cudaMemGetInfo callers, real-model loaders, large-VRAM allocators,
#      hydragen_v2_core_unit, slow_kernel) at -j 1; Pass B is everything else at -j 8: ctest -L parallel -j 8.
#   5. The failing-name set: every failing test is resolved to its NAME through the ctest -N listing of the same
#      selection (never an index, never a pre-filter), and the set must equal {ple_parity, cuda_spill_guard}
#      filtered to what this run selected.  Anything else - including one of those two going green - is a FAIL.
#   6. Teardown: every ctest runs in its own process group; the trap kills the group and waits, and the run
#      fails if any process it started (or any watch_restarts() watcher, §365's debt) is still alive at exit.
#
# Exit code: 0 only when every check above passed.  The two known-failing tests failing is expected and does not
# make the gate fail; a third failure, a missing one, a label gap, or an orphaned process does.
set -uo pipefail

BUILD_DIR="" BASE_REF="" FULL_SLOW=0 QUIESCE=1 DRY_RUN=0 BENCH_LOCK="" SETTLE=8
BENCH_LOCK_HELD=""
CTEST="${CTEST:-ctest}"
KNOWN_FAIL="ple_parity cuda_spill_guard"
PROD_RE='^engine/src/(kernels|prefill)/'
HARNESS_RE='_(test|parity)[^/]*\.(cpp|cu)$'

usage() { sed -n '3,24p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --build-dir)    BUILD_DIR="$2"; shift 2 ;;
    --base-ref)     BASE_REF="$2"; shift 2 ;;
    --full-slow-kernel) FULL_SLOW=1; shift ;;
    --no-quiesce)   QUIESCE=0; shift ;;
    --dry-run)      DRY_RUN=1; shift ;;
    --bench-lock)   BENCH_LOCK="$2"; shift 2 ;;
    --settle)       SETTLE="$2"; shift 2 ;;
    -h|--help)      usage ;;
    *) echo "gate1_run: unknown argument: $1" >&2; usage ;;
  esac
done
[ -n "$BUILD_DIR" ] || { echo "gate1_run: --build-dir is required" >&2; exit 2; }
[ -d "$BUILD_DIR" ] || { echo "gate1_run: no such build dir: $BUILD_DIR" >&2; exit 2; }
command -v "$CTEST" >/dev/null || { echo "gate1_run: ctest not found (set CTEST=/path/to/ctest)" >&2; exit 2; }
REPO="${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || (cd "$(dirname "$0")/.." && pwd))}"

# ---- teardown: one process group per ctest, killed and reaped on every exit path -----------------------------
CHILD_PGIDS=""
LEFTOVER_OK=1
kill_group() {
  local pgid="$1" i=0
  kill -TERM -- -"$pgid" 2>/dev/null
  while [ $i -lt 50 ]; do
    pgrep -g "$pgid" >/dev/null 2>&1 || return 0
    sleep 0.2; i=$((i + 1))
  done
  kill -KILL -- -"$pgid" 2>/dev/null
  sleep 1
}
on_exit() {
  local rc=$? pg alive orphans="" watchers=""
  for pg in $CHILD_PGIDS; do kill_group "$pg"; done
  for pg in $CHILD_PGIDS; do
    alive=$(pgrep -g "$pg" 2>/dev/null | tr '\n' ' ')
    [ -n "$alive" ] && orphans="$orphans pgid=$pg:$alive"
  done
  watchers=$(pgrep -af 'watch_restarts' 2>/dev/null | grep -v '[p]grep' | tr '\n' ';')
  if [ -n "$orphans" ] || [ -n "$watchers" ]; then
    echo "GATE1 ORPHANS: processes survived teardown${orphans:+ -$orphans}${watchers:+ - watchers: $watchers}"
    LEFTOVER_OK=0
  fi
  if [ -n "$BENCH_LOCK_HELD" ]; then rm -f "$BENCH_LOCK" 2>/dev/null; echo "GATE1: bench lock released: $BENCH_LOCK"; fi
  echo "GATE1 RC=$rc"
}
trap on_exit EXIT
trap 'on_exit; exit 130' INT
trap 'on_exit; exit 143' TERM

# ---- bench lock (noclobber): the rig's rule, taken only when asked ------------------------------------------
if [ -n "$BENCH_LOCK" ] && [ $DRY_RUN -eq 0 ]; then
  if ! ( set -o noclobber; printf 'gate1_run pid=%s user=%s start=%s\n' "$$" "$(id -un)" "$(date -u +%FT%TZ)" > "$BENCH_LOCK" ) 2>/dev/null; then
    echo "GATE1 FAIL: the bench lock is held by someone else: $BENCH_LOCK"
    sed -n '1,3p' "$BENCH_LOCK" 2>/dev/null | sed 's/^/    /'
    exit 1
  fi
  BENCH_LOCK_HELD=1
  echo "GATE1: bench lock taken: $BENCH_LOCK"
fi

# ---- R1 quiesce ---------------------------------------------------------------------------------------------
quiesce_report() {
  local bad="" procs mem util avail
  procs=$(pgrep -f 'hydragen_v2_(serve|core_test)' 2>/dev/null | grep -c . || true)
  [ "${procs:-0}" -gt 0 ] && bad="$bad hydragen_v2_processes=$procs"
  if command -v nvidia-smi >/dev/null 2>&1; then
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ -n "${mem:-}" ] && [ "$mem" -gt 512 ] && bad="$bad gpu_memory_used_MiB=$mem"
    [ -n "${util:-}" ] && [ "$util" -gt 5 ] && bad="$bad gpu_util_pct=$util"
  fi
  avail=$(awk '/^MemAvailable/ {print $2}' /proc/meminfo 2>/dev/null)
  [ -n "${avail:-}" ] && [ "$avail" -lt $((40 * 1024 * 1024)) ] && bad="$bad mem_available_kib=$avail"
  if [ -n "$bad" ]; then echo "NOT QUIESCED:$bad"; else echo "quiesced (no hydragen_v2 process, card idle, MemAvailable ok)"; fi
}
if [ $QUIESCE -eq 1 ] && [ $DRY_RUN -eq 0 ]; then
  echo "GATE1 quiesce: $(quiesce_report)"
  case "$(quiesce_report)" in *"NOT QUIESCED"*) echo "GATE1 FAIL: the rig is not quiesced (--no-quiesce is for a CPU-only run)"; exit 1 ;; esac
  echo "GATE1: settling ${SETTLE}s before the device is touched"
  sleep "$SETTLE"
  echo "GATE1 quiesce (after settle): $(quiesce_report)"
  case "$(quiesce_report)" in *"NOT QUIESCED"*) echo "GATE1 FAIL: the rig stopped being quiesced during the settle"; exit 1 ;; esac
fi

# ---- the label partition invariant --------------------------------------------------------------------------
list_tests() {   # (names, in ctest's order; extra args go to ctest -N)
  "$CTEST" --test-dir "$BUILD_DIR" -N "$@" 2>/dev/null | sed -n 's/^[[:space:]]*Test[[:space:]]*#[0-9]*:[[:space:]]*//p'
}
index_map() {    # ("<index> <name>" for the same selection: the indexes ctest numbers in the run)
  "$CTEST" --test-dir "$BUILD_DIR" -N "$@" 2>/dev/null | sed -n 's/^[[:space:]]*Test[[:space:]]*#\([0-9]*\):[[:space:]]*\(.*\)$/\1 \2/p'
}
ALL_TESTS=$(list_tests)
GPU_TESTS=$(list_tests -L gpu)
CPU_TESTS=$(list_tests -L cpu)
SLOW_TESTS=$(list_tests -L slow_kernel)
SERIAL_TESTS=$(list_tests -L serial)
PARALLEL_TESTS=$(list_tests -L parallel)
count() { printf '%s\n' "$1" | grep -c . || true; }
n_all=$(count "$ALL_TESTS"); n_gpu=$(count "$GPU_TESTS"); n_cpu=$(count "$CPU_TESTS"); n_slow=$(count "$SLOW_TESTS")
n_serial=$(count "$SERIAL_TESTS"); n_parallel=$(count "$PARALLEL_TESTS")
BOTH=$(comm -12 <(printf '%s\n' "$GPU_TESTS" | sort) <(printf '%s\n' "$CPU_TESTS" | sort) | grep -c . || true)
UNLABELED_LIST=$(comm -23 <(printf '%s\n' "$ALL_TESTS" | sort) <(printf '%s\n%s\n' "$GPU_TESTS" "$CPU_TESTS" | sort -u) | grep . || true)
UNLABELED=$(printf '%s\n' "$UNLABELED_LIST" | grep -c . || true)
echo "GATE1 labels: registered=$n_all gpu=$n_gpu cpu=$n_cpu slow_kernel=$n_slow gpu_and_cpu=$BOTH unlabeled=$UNLABELED"
if [ "$BOTH" -ne 0 ] || [ "$UNLABELED" -ne 0 ] || [ $((n_gpu + n_cpu)) -ne "$n_all" ]; then
  echo "GATE1 FAIL: gpu/cpu is not a partition (gpu+cpu=$((n_gpu + n_cpu)) vs all=$n_all, dual=$BOTH, unlabeled=$UNLABELED)"
  [ -n "$UNLABELED_LIST" ] && printf '    unlabeled: %s\n' $UNLABELED_LIST
  comm -12 <(printf '%s\n' "$GPU_TESTS" | sort) <(printf '%s\n' "$CPU_TESTS" | sort) | sed 's/^/    both: /'
  exit 1
fi
SCHED_BOTH=$(comm -12 <(printf '%s\n' "$SERIAL_TESTS" | sort) <(printf '%s\n' "$PARALLEL_TESTS" | sort) | grep -c . || true)
SCHED_UNLABELED_LIST=$(comm -23 <(printf '%s\n' "$ALL_TESTS" | sort) <(printf '%s\n%s\n' "$SERIAL_TESTS" "$PARALLEL_TESTS" | sort -u) | grep . || true)
SCHED_UNLABELED=$(printf '%s\n' "$SCHED_UNLABELED_LIST" | grep -c . || true)
echo "GATE1 schedule: serial=$n_serial parallel=$n_parallel serial_and_parallel=$SCHED_BOTH unscheduled=$SCHED_UNLABELED"
if [ "$SCHED_BOTH" -ne 0 ] || [ "$SCHED_UNLABELED" -ne 0 ] || [ $((n_serial + n_parallel)) -ne "$n_all" ]; then
  echo "GATE1 FAIL: serial/parallel is not a partition (serial+parallel=$((n_serial + n_parallel)) vs all=$n_all, dual=$SCHED_BOTH, unscheduled=$SCHED_UNLABELED)"
  [ -n "$SCHED_UNLABELED_LIST" ] && printf '    unscheduled: %s\n' $SCHED_UNLABELED_LIST
  comm -12 <(printf '%s\n' "$SERIAL_TESTS" | sort) <(printf '%s\n' "$PARALLEL_TESTS" | sort) | sed 's/^/    both: /'
  exit 1
fi

# ---- the diff trigger ---------------------------------------------------------------------------------------
# A production change under engine/src/kernels/ or engine/src/prefill/ turns the slow_kernel families back on.
# The harness sources standing in those directories (a basename ending _test*.cpp/.cu or _parity*.cpp/.cu)
# measure the kernels; changing one changes no kernel, so it does not turn the families on.
TRIGGER=""
if [ -n "$BASE_REF" ]; then
  # A diff that cannot run is a hard stop, not a silent "no trigger": an empty CHANGED from a failed git would
  # otherwise skip the slow families on exactly the diffs that need them.
  if ! CHANGED=$(git -C "$REPO" diff --name-only "$BASE_REF"..HEAD 2>/dev/null); then
    CHANGED=$(git -C "$REPO" diff --name-only "$BASE_REF" HEAD 2>/dev/null) \
      || { echo "GATE1 FAIL: cannot diff $BASE_REF..HEAD in $REPO (pass --base-ref a ref this checkout has, or REPO=<toplevel>)"; exit 1; }
  fi
  TRIGGER=$(printf '%s\n' "$CHANGED" | grep -E "$PROD_RE" | grep -Ev "$HARNESS_RE" | tr '\n' ' ')
  echo "GATE1 diff: $(printf '%s\n' "$CHANGED" | grep -c .) file(s) changed vs $BASE_REF; production trigger: ${TRIGGER:-none}"
fi
RUN_SLOW=0
[ $FULL_SLOW -eq 1 ] && RUN_SLOW=1
[ -n "$TRIGGER" ] && RUN_SLOW=1
if [ $RUN_SLOW -eq 1 ]; then
  echo "GATE1 pass A: ctest -L serial -j 1 (slow_kernel INCLUDED$([ $FULL_SLOW -eq 1 ] && echo ' via --full-slow-kernel')${TRIGGER:+, changed: $TRIGGER})"
else
  echo "GATE1 pass A: ctest -L serial -LE slow_kernel -j 1 (fast path: no production kernel/prefill change since ${BASE_REF:-<no base-ref>})"
fi
echo "GATE1 pass B: ctest -L parallel -j 8"
if [ $DRY_RUN -eq 1 ]; then
  echo "GATE1 DRY-RUN: slow_kernel=$([ $RUN_SLOW -eq 1 ] && echo ON || echo OFF) - nothing was run"
  exit 0
fi

# ---- the two passes -----------------------------------------------------------------------------------------
WALL_A=0; WALL_B=0; RC_A=0; RC_B=0
run_pass() {   # (tag, log, ctest args...)
  local tag="$1" log="$2"; shift 2
  local t0 t1 pid rc
  t0=$(date +%s)
  setsid "$CTEST" --test-dir "$BUILD_DIR" "$@" >"$log" 2>&1 &
  pid=$!
  CHILD_PGIDS="$CHILD_PGIDS $pid"     # (setsid: the child is its own group leader, so pgid == pid)
  wait "$pid"; rc=$?
  t1=$(date +%s)
  eval "WALL_$tag=$((t1 - t0))"
  eval "RC_$tag=$rc"
  echo "GATE1 pass $tag: rc=$rc wall=$((t1 - t0))s log=$log"
}
failures_of() {   # (log, ctest args of that pass) -> failing test NAMES, resolved through ctest -N
  local log="$1"; shift
  local map name
  map=$(index_map "$@")
  sed -n '/The following tests FAILED:/,$p' "$log" \
    | sed -n 's/^[[:space:]]*\([0-9]*\)[[:space:]]*-[[:space:]]*\([^[:space:](]*\).*$/\1 \2/p' \
    | while read -r idx name; do
        local resolved
        resolved=$(printf '%s\n' "$map" | awk -v i="$idx" '$1 == i {print $2; exit}')
        printf '%s\n' "${resolved:-$name}"
      done | grep . | sort -u
}

A_LOG="${GATE1_LOG_DIR:-.}/gate1-passA.log"
B_LOG="${GATE1_LOG_DIR:-.}/gate1-passB.log"
if [ $RUN_SLOW -eq 1 ]; then
  run_pass A "$A_LOG" -L serial -j 1
  SELECTED=$(list_tests -L serial)
  FAIL_A=$(failures_of "$A_LOG" -L serial -j 1)
else
  run_pass A "$A_LOG" -L serial -LE slow_kernel -j 1
  SELECTED=$(list_tests -L serial -LE slow_kernel)
  FAIL_A=$(failures_of "$A_LOG" -L serial -LE slow_kernel -j 1)
fi
run_pass B "$B_LOG" -L parallel -j 8
FAIL_B=$(failures_of "$B_LOG" -L parallel -j 8)

FAILED_NAMES=$(printf '%s\n%s\n' "$FAIL_A" "$FAIL_B" | grep . | sort -u)
echo "GATE1 selected: passA=$(count "$SELECTED") passB=$(count "$PARALLEL_TESTS")"
echo "GATE1 failing names: $(printf '%s ' $FAILED_NAMES)"

# ---- the failing-name set must equal the known set, filtered to what this run selected ------------------------
# "what this run selected" is BOTH passes: pass A ($SELECTED) and pass B ($PARALLEL_TESTS). Filtering against pass A
# plus the cpu-labeled list instead drops any gpu;parallel known failure (measured at the 17:26:44Z G2 arm: ple_parity,
# labeled gpu;parallel, was reported as "outside the known set" and failed an arm whose wall bar it had met).
EXPECTED_SEL=$(printf '%s\n' $KNOWN_FAIL | sort -u | while read -r n; do
                 if printf '%s\n' "$SELECTED" "$PARALLEL_TESTS" | grep -qx -- "$n"; then printf '%s\n' "$n"; fi
               done | sort -u)
UNEXPECTED=$(comm -23 <(printf '%s\n' "$FAILED_NAMES") <(printf '%s\n' "$EXPECTED_SEL") | grep . || true)
MISSING=$(comm -13 <(printf '%s\n' "$FAILED_NAMES") <(printf '%s\n' "$EXPECTED_SEL") | grep . || true)
VERDICT=0
[ -n "$UNEXPECTED" ] && { echo "GATE1 FAIL: failing tests outside the known set:"; printf '    %s\n' $UNEXPECTED; VERDICT=1; }
[ -n "$MISSING" ] && { echo "GATE1 FAIL: known-failing tests that did not fail (green, or never ran):"; printf '    %s\n' $MISSING; VERDICT=1; }
[ $LEFTOVER_OK -eq 1 ] || VERDICT=1
echo "GATE1 wall: passA=${WALL_A}s passB=${WALL_B}s total=$((WALL_A + WALL_B))s"
if [ $VERDICT -eq 0 ]; then
  echo "GATE1 PASS: partition gpu^cpu=$n_all, failing set exactly {$(printf '%s ' $EXPECTED_SEL)}"
else
  echo "GATE1 FAIL"
fi
exit $VERDICT
