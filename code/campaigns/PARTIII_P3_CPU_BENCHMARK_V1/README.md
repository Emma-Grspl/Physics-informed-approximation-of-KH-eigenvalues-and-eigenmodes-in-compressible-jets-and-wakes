# Part III P3 — CPU benchmark V1

Seven repeated single-query timings using the frozen P2 models, TRAIN data,
initializations and numerical solver/certification. No training, new reference
bank, parameter tuning or change to P2 scientific results.

## Population and output contracts

* Full P2 population: nine model/seed configurations, 1,000 coordinates each.
* Three full-field contracts: NATIVE751_FD4 (primary P2-compatible contract),
  NATIVE751_AD (native-grid derivative control), COMMON241_AD (241 physical points
  on [-12,12] for the common-grid comparison). Each returns c, pressure and its
  physical derivative. The FD4 contract evaluates two halo points per edge so
  the returned 751 derivatives are finite; the P2 scoring interior is unchanged.
* Standalone spectral initialization: all 27,000 logical P2 inputs. Nearest and
  IDW are timed separately using the exact frozen arithmetic and tie-breaks.
  Random initializations use the original Part III RNG and masters.
* Matched shooting panel: 32 geometry-selected coordinates per branch, common
  to every method/model/seed. All nonempty predefined Mach/alpha regions retain
  at least two points; remaining allocation follows proportional deficits.
  Selection never reads success, error or timing. The panel is not claimed to
  reproduce every rare failure or the full population's timing distribution.

There are 864 separately executed model/method/seed panel attempts. The 834
unique numerical inputs from P2 are retained for provenance; each initializer is
regenerated independently so its own end-to-end latency is measured.
Seven repeats give **6,048 measured numerical solves**, plus **217 untimed full
numerical warmups** (one per task). Full-field neural calls total 189,000 and
standalone initialization calls total 189,000. The 63,000 neural initialization
timings are the standalone spectral-only contract, not pressure evaluations.

## Timers and checks

One CPU thread, canonical Intel Xeon Gold 6248, PyTorch 2.1.1, NumPy 1.24.4 and
SciPy 1.11.4. All thread environment values, CPU affinity, hosts and versions are
retained. A mismatching CPU type stops the task. Loading checkpoints and their
digest verification are timed separately. Neural warmups: five per loaded expert
and field contract; spectral-only warmups for the shooting seed models.

Routing, per-query tensor construction and transfer to CPU NumPy outputs are in
the timers. Grids, models and TRAIN labels are preloaded. Validation, hashing,
scientific scoring, reads/writes and warmups are outside the measurement.
Point order and contract order rotate deterministically across repetitions.

Shooting executes the actual initialization before the unchanged P2 kernel and
C53 certificate, then reflects certified fields onto the native 751-point grid.
The recorded end-to-end duration includes initialization, search, reconstruction,
certificate and output reflection. A missing mode is marked absent rather than
interpreted as a zero-cost reconstruction. Failed attempts retain all elapsed
time and remain in the panel. Raw mode, search and mixed certificate costs are
separate; the C53 certificate is not relabeled as purely spectral or purely modal.

The original P2 runtime files and case driver are unchanged. The two original
drivers use a merged runtime containing byte-identical source files. The existing
external-seed substitution is unchanged. Checkpoints, source seal, P2 plans and
outputs are verified before preparing the new plan. Archived P2 numerical roots
and fields are used only for validation after timing; they never initialize a
solve or select a successful repeat. Same raw/certified availability is required,
with root drift <=1e-7 and modal relative drift <=1e-6. A numerical failure is a
valid replay if it matches the frozen outcome. There is no success-rate gate.

The first CPU job checks all nine real checkpoints against archived P2 spectra,
pressures and AD derivatives on both sides of the B routing cutoff. The local
tests cannot load these HPC checkpoint files; that check is mandatory before
any measurement arrays execute.

## Run

Load `pytorch-gpu/py3/2.1.1`, then run `bash submit.sh` once. The new directory is
`$WORK/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220`. Existing P2 runs are read only.
The kit refuses to overwrite a run or a committed task. Monitor with
`bash status.sh`.

Automatic dependencies: nine-model canary -> direct and initialization arrays
and shooting pilot -> pilot validation -> remaining shooting array -> report.
The report also waits for direct and initialization measurements. The 54
pilot cases, across 14 tasks, are reused. The remaining 203 shooting tasks run
with concurrency 16. Jobs request one CPU on cpu_p1 under fdb@cpu; no memory flag
or GPU is requested. A failed task must be inspected and retried using the same
frozen plan, never by dropping the case or changing the solve parameters.

## Reports and interpretation

Each task retains every raw duration in TIMINGS.csv and its identity/hashes in
RESULT.json. FINAL first takes the median of seven repeats for each query, then
reports medians, P95 and means across queries. The repeats are not treated as
independent physical coordinates. P2 numerical aliases retain their source ID, while P3 end-to-end
measurements remain separate for each initializer. No initialization cost is
borrowed from another method or model.

* DIRECT_*: full-population direct latency, separate by output contract.
* INITIALIZATION_*: full-population actual initialization latency.
* SHOOTING_*: observed end-to-end latencies on the 32-point-per-branch panel.
* FULL_POPULATION_COMPOSED_COST: archived full P2 numerical time plus the new
  median initialization time. This is explicitly a composition across runs,
  not a jointly observed full-population repeated end-to-end measurement.

No speedup factor is automatically formed across unmatched outputs or populations.
The random comparator remains a bounded local root search, as in P1/P2. This kit
does not convert it into an exhaustive global classical search. Accuracy and
success remain the frozen P2 scientific results. Loading/warmup costs are separate
from steady-query latency and are not a complete construction/amortization cost.

The final expected status is **P3_CPU_BENCHMARK_COMPLETE**.
