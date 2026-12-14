# Step-1 expert co-selection recorder

Enable it on the head 8192x6 and head 32768x1 kit launches. For each MoE layer it records training step 1 only, every
microbatch of it, and skips no-grad, eval and reentrant-recompute forwards through Halo's own
`counts_toward_expert_load()` guard. It keeps the upper-triangular 128x128 int64 count of tokens whose top-6 holds both
experts, the per-expert counts, the token count, and a strided 4096-row int16 sample of full top-6 rows, all with the
logical ids `_record_expert_load` sees, before any dispatch or placement mapping. It costs 23 x 128 x 128 x 8 B = 3 MB
of pair counts plus 1.1 MB of samples per rank, plus up to ~12 MB of scratch per layer call in step 1, freed right away.
The compute is negligible: a sort, a gather and a scatter-add per layer in step 1, outside the timed steps 6-25, then
one attribute check per call, with no host sync. Each rank writes its file once, at exit, as
`<entry out>/pairs/pairs_rank<r>_pid<p>.pt` (~4.2 MB, ~34 MB per launch). On halo-runs that is
`/results/<job>/<tag>/<n>_head_8192x6/pairs/` and `.../<n>_head_32768x1/pairs/`. Read them with
`python /job/pairs/pair_summary.py <that dir>`, which prints ranks per token under today's placement, a load-only
greedy and a co-selection greedy (load cap 1.05x the mean) and writes `placements.json` beside the files. To install
it, ship this folder in the job dir as `pairs/` (it lands at `/job/pairs/`), add the first line below to
`job_driver.py` right after `USERCUSTOMIZE` (the user-site usercustomize is that one string, rewritten for each hooked
entry), and add the rest to the Modal script. Check with `python3 test_pairs.py --halo <the head checkout shipped>`.

```python
USERCUSTOMIZE += (Path(__file__).resolve().parent / "pairs" / "usercustomize_snippet.py").read_text()  # job_driver.py

PAIRS_AT = {"head:8192x6", "head:32768x1"}                              # the Modal script, beside COUNTS_AT
hooked = entry in COUNTS_AT or entry in ALLOC_AT or entry in PAIRS_AT   # usercustomize is written only when hooked
if entry in PAIRS_AT:
    env["RECORD_PAIR_COUNTS"] = f"{out}/pairs"
```
