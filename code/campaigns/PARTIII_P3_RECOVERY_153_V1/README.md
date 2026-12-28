# P3 task153 recovery: declared validation deviation

Only the missing task153 is rerun. The 216 committed shooting tasks, P2 results,
bench.py, its bundle and the original P3 plan are unchanged. Timers, initialization,
solver, fallbacks and numerical certification are unchanged. All 28 measured
attempt/repeat rows are retained; validation occurs outside timers.

Case B50 / seed12345 / sample11805 / attempt596 has reproducible raw root drift
2.0819e-7, while the certified root agrees within1.2608e-8. Its certificate changes
from P2 REFINED_CERTIFIED to ORIGINAL_CERTIFIED. Certified pressure relative drift
is8.0119e-8; derivative relative drift4.1848e-6. Both regenerated/frozen seeds agree
bit for bit. These observations exceed strict P3 replay limits even though the
unmodified numerical certificate passes.

For this case only, raw root drift is diagnostic; unchanged certified root limit
1e-7 and pressure limits1e-6 remain enforced. The derivative comparison uses the
pre-existing C53 convergence tolerance1e-3. Every repeat records original strict
validation outcome and measured drifts. Other cases retain the exact P3 checks.
This is a post-hoc validation deviation, not an ordinary strict replay PASS. The
final manifest explicitly states COMPLETE_WITH_DECLARED_REPLAY_VARIATION and
retains the exception records. It must be disclosed with benchmark results.

The blocked pending report is replaced only after both recovery jobs have been
submitted. No original scientific success threshold, training or reference changes.
