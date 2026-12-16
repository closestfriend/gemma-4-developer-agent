# Why the 12 never-resolved dev tasks did not resolve

**Valid as of: 2026-10-03.** Inputs: `eval/{baseline-v1,baseline-v2,no-graph-v1}-2026-10-02.csv` + traces, `evidence/tasks.jsonl`.
Reproduce every number here with `python3 experiments/failure_modes.py` (stdlib only, read-only). Tables below are
script output plus my wording; the script also checks every judged label against mechanical evidence and
fails if one contradicts it.

## Answer

Almost none of the 12 failures is "the agent needed more time". Of the 36 task-runs (12 tasks x 3 runs), the tool-call
cap was never reached (max 52 of 60 calls, max 52 of 100 turns); the only binding cap is the 4-minute one, hit in 26 of 36.
Reading each trace against the reference fix, I find: **12 runs left no source change** (3 died of a context-window
error, 8 read until the cap, 1 wrote the correct fix and then reverted it), **6 changed the wrong thing**, **13 were
right-direction but incomplete when they ended** (some leaving a half-refactored tree that probably does not import),
and **5 produced a patch that I judge behaviourally equivalent to the reference and it still did not resolve**; all
5 are on `psf/requests`, and `requests` is 0/12 overall, which points at the verification path rather than the agent.
Separately from what the agent did, 7 of the 12 tasks have hidden tests that assert names, values or exact output the
problem statement never gives, and 3 have references too large to write in 4 minutes (rich_3930's added lines alone
would take ~43 min of pure typing at the measured 29 tokens/s). By a rule-based reading, more time or tool calls
could plausibly change the verdict in only **3 task-runs (all rich_4070)**, plus 3 low-confidence ones (fastapi_15785):
at most 2 of the 12 tasks, 6 of 36 task-runs. The other 30 task-runs would not be helped. Caveats: 12 tasks, three
non-independent runs, tests never executed by me, and the 5 "equivalent patch" judgements are by reading (section 5).

## 1. The 12 tasks: reference size and what the hidden tests need

`typing floor` = seconds just to *emit* the reference's added lines at the measured 29.1 completion tokens per agent-second
(**assumes 3.5 chars/token**; a lower bound that ignores all reading, reasoning and tool use).

| task | resolved /3 | ref files | + lines | - lines | typing floor s | hidden test needs something the statement does not give |
|---|---|---|---|---|---|---|
| fastapi_14609 | 0 | 20 | 192 | 1855 | 88 | no (drop pydantic.v1 is stated); size is the issue |
| fastapi_15023 | 0 | 1 | 18 | 8 | 6 | yes: new route `/image/stream-no-async-yield-from` in `tutorial002` |
| fastapi_15030 | 0 | 9 | 525 | 35 | 178 | yes: module `fastapi.sse`, class `ServerSentEvent` |
| fastapi_15785 | 0 | 2 | 66 | 15 | 23 | yes: public `RouteContext` and module-level `iter_route_contexts(routes)` |
| requests_6629 | 0 | 1 | 10 | 0 | 4 | no |
| requests_6757 | 0 | 2 | 16 | 1 | 5 | yes: `requests.compat.is_urllib3_1`; statement only says "enable testing on urllib3 1.26.x" |
| requests_7502 | 0 | 1 | 3 | 1 | 2 | no |
| requests_7505 | 0 | 2 | 9 | 7 | 4 | no |
| rich_3061 | 0 | 1 | 67 | 24 | 24 | yes: new `Text.extend_style`, exact span lists; statement names `extend_tabs`, which does not exist (it is `expand_tabs`) |
| rich_3930 | 0 | 26 | 12170 | 544 | 2608 | yes (grapheme API / `_unicode_data` modules) and generated tables |
| rich_3942 | 0 | 2 | 43 | 27 | 14 | yes: statement is "Update to markdown styles"; tests snapshot exact ANSI output |
| rich_4070 | 0 | 9 | 71 | 57 | 23 | no: statement tabulates the changes; the one test that changes is `getpass` being patched at `getpass.getpass` |

For contrast the 4 resolved tasks have references of 1-2 files and a median of 3 added lines (never-resolved median: 54.5).
Three never-resolved tasks are equally tiny (requests_6629/7502/7505: <=10 added lines, 1-2 files); those are the
`requests` anomaly in section 5.

Localisation is not the bottleneck: in the 36 task-runs a reference file was opened by 30 s in 29, by 100 s in 31,
and its path appeared in some tool output or command in 36/36. The 4 runs that never opened one are fastapi_15023 (b2, ng)
and requests_6757 (b1, ng): the path was visible in grep output at 9-40 s, but b2 overflowed first and the other three went to other files.

## 2. Task x run

Run codes: b1 = baseline-v1, b2 = baseline-v2, ng = no-graph-v1. "Ended" is how the run ended, with the time of its last
tool observation (cap hit = harness error "Agent exceeded session timeout"; a run can finish its last tool call and still
cross the line while writing the closing message, e.g. requests_7505 b2 submitted at 236 s). "Conf" = how sure I am of the
*label*, from the trace alone (high = unambiguous in the trace; medium = rests on my reading of equivalence/intent).

Categories (derived from the data, not imposed):
- **A1** context-window error, no edit. **A2** read/probed until the cap, no source edit. **A3** wrote the right fix, reverted it.
- **B** edited, but not what the reference changes / not what the tests exercise.
- **C** on-target but incomplete when the run ended.
- **D** patch judged behaviourally equivalent to the reference; unresolved anyway.

| task | run | cat | ended (s) | key evidence | conf |
|---|---|---|---|---|---|
| fastapi_14609 | b1 | C | cap 224 | opened `_compat/v1.py` @16 s; first edit @209 s; moved 3 helpers into `v2.py` (+32/-2); 1 of 20 ref files; nothing deleted | high |
| fastapi_14609 | b2 | C | cap 242 | first edit @125 s; `rm` of 3 modules + edits to 3 files; 17 ref files untouched incl. `routing.py`, which still imports the deleted modules | high |
| fastapi_14609 | ng | C | cap 241 | first edit @109 s; `rm` of 2 modules, 12 edits across 3 files; `routing.py` untouched; mid-edit in `dependencies/utils.py` | high |
| fastapi_15023 | b1 | B | submitted 187 | edited `stream-data.md` + `tutorial001`; reference edits `tutorial002` (read @173 s, not changed) | high |
| fastapi_15023 | b2 | A1 | overflow 198 | 18 steps reading docs; overflow at 199 s; never opened `tutorial002` (path was in grep output @40 s) | high |
| fastapi_15023 | ng | B | cap 212 | same wrong files as b1; `tutorial002` path in grep output @16 s, never opened | high |
| fastapi_15030 | b1 | C | submitted 164 | 28-line `SSEResponse` in `responses.py` @120 s (ref: 9 files, 525 lines, new `fastapi/sse.py`); submitted | high |
| fastapi_15030 | b2 | C | cap 239 | same; one bad edit corrupted `ORJSONResponse.render`, then 100+ s repairing it and debugging its own scratch test | high |
| fastapi_15030 | ng | C | submitted 221 | `EventSourceResponse` (the right name) in `responses.py`, first edit @190 s after ~160 s of grep; escaped-quote docstring bug fixed @212 s | high |
| fastapi_15785 | b1 | A2 | cap 220 | 48 calls reading `routing.py` in ~100-line chunks; `_EffectiveRouteContext` seen @129 s; planned a *method* on `APIRouter` (tests call a module-level function); 0 edits | medium |
| fastapi_15785 | b2 | A2 | cap 241 | `_iter_routes_with_context` seen @107 s; same plan; 0 edits | medium |
| fastapi_15785 | ng | A2 | cap 244 | `_iter_routes_with_context` seen @24 s, said it would implement it @76 s, then 170 s more reading; 0 edits | medium |
| requests_6629 | b1 | A3 | cap 212 | wrote the reference `__reduce__` @167 s; its repro still passed (simplejson installed), so it reverted the edit @193 s; 33 calls | high |
| requests_6629 | b2 | D | cap 229 | `__reduce__` -> `CompatJSONDecodeError.__reduce__(self)` @210 s: identical in effect to the reference; verified @220 s | high |
| requests_6629 | ng | A2 | cap 224 | 12 scratch/debug scripts in `/workspace`, never edited `exceptions.py` (opened @6 s) | high |
| requests_6757 | b1 | B | submitted 129 | edited only `tox.ini`; reference edits `compat.py` + `utils.py`; never opened either; 111 s of cap unused | high |
| requests_6757 | b2 | B | submitted 127 | opened `compat.py` @96 s, still edited only `tox.ini`; 113 s unused | high |
| requests_6757 | ng | B | submitted 162 | edited only `tox.ini`; 78 s unused | high |
| requests_7502 | b1 | D | cap 229 | `hasattr(fp,'read')` in `_encode_files` (+2 other sites), all four edits @220-229 s; cap hit before any verification run | medium |
| requests_7502 | b2 | D | submitted 202 | same three `hasattr` edits @148-180 s; verdict "failed" (verifier ran) | medium |
| requests_7502 | ng | B | cap 231 | only `_encode_params` (line 161) edited @231 s; the path the test exercises is `_encode_files`, never changed | medium |
| requests_7505 | b1 | D | cap 230 | `is_supports_read` helper (`isinstance or hasattr`) in `_types.py` + all 3 call sites, edits @152-209 s; same logic as reference `has_read` | medium |
| requests_7505 | b2 | D | cap 236 | same helper + 3 sites; `submit_patch` @236 s | medium |
| requests_7505 | ng | C | cap 231 | `TypeGuard` import + helper added to `_types.py` @222-231 s; `models.py` call sites untouched | high |
| rich_3061 | b1 | A2 | cap 231 | grepped for `extend_tabs` 6 times; real name `expand_tabs` found @31 s; 39 calls reading `Text`/`Style` internals; 0 edits | high |
| rich_3061 | b2 | C | cap 236 | one edit to `expand_tabs` @209 s; tests need a new `Text.extend_style` and exact `Span` lists | medium |
| rich_3061 | ng | A2 | cap 187 | same wrong-name detour; 40 calls, 0 edits | high |
| rich_3930 | b1 | C | cap 235 | single edit (a `split_graphemes` helper) @235 s after one 117 s generation; 1 of 26 ref files | high |
| rich_3930 | b2 | C | cap 226 | single edit (imports) @226 s; one 108 s generation (72-180 s) produced only a read | high |
| rich_3930 | ng | A2 | cap 195 | probed `chop_cells` in a shell; last tool call @195 s, next generation cut by the cap; 0 edits | high |
| rich_3942 | b1 | A1 | overflow 70 | opened `markdown.py` @7 s and `default_styles.py` @20 s; overflow at 70 s | high |
| rich_3942 | b2 | A1 | overflow 66 | same two files opened by 21 s; overflow at 66 s | high |
| rich_3942 | ng | A2 | cap 228 | both files read by 30 s, then ~200 s of 31 read/grep calls looking for what "update" means; 0 edits | high |
| rich_4070 | b1 | C | cap 241 | `logging.py` done @101 s; `console.py` imports (`zlib`, `getpass`, `escape`, `Pretty`, `render_scope`) removed with no deferred imports added: NameErrors; 2 of 9 ref files | high |
| rich_4070 | b2 | C | cap 236 | `logging.py` done @67 s; `console.py` edits @204-231 s only `inspect`->`sys._getframe` (and deleted the `inspect.stack()` fallback); `getpass` never started | high |
| rich_4070 | ng | C | cap 214 | `logging.py` done @74 s; removed `inspect`/`zlib`/`getpass`/`escape` imports @162 s with no deferred imports: NameErrors | high |
| *rich_3454* | *ng* | *extra* | *apply error 72* | *not one of the 12: correct one-char regex fix @31 s, but it also added a test line at the spot the hidden `test_patch` edits (@@ -134); "Failed to apply test_patch"* | *high* |

Counts (36 task-runs): **A1 3 (8%), A2 8 (22%), A3 1 (3%), B 6 (17%), C 13 (36%), D 5 (14%)**; label confidence 27 high / 9 medium.
By how they ended: 26 cap, 7 submitted themselves, 3 overflow. "Tree state" (script terms): NONE 12, WRONG 6, PARTIAL 13, COMPLETE 5.
Six tasks land in the same tree state in all 3 runs (fastapi_14609, 15030, 15785, requests_6757, rich_3942, rich_4070); the other six
differ in one run (fastapi_15023, requests_6629/7502/7505, rich_3061/3930), e.g. requests_6629 is A3 / D / A2. So the category of a single
run is only moderately stable even though the verdict (unresolved) is.

Notes on specific rows:
- **requests_6757 (B)**: `tox.ini` is on the verifier's protected list (HARNESS_README s8.2: config files touched by the patch are reset to
  baseline before tests), so these three patches are effectively empty at verification. I have not seen that reset run; this is from the doc.
- **rich_3454 ng**: the two baseline runs also edited `tests/test_highlighter.py` and resolved, but at line ~143, not at line 134 where
  the hidden test hunk lands. So "edited a test file" is not by itself the trigger; overlap with the hidden hunk is the likely one. The
  README says test-file edits are reset before `test_patch` is applied; this run contradicts that, so the reset is not behaving as documented
  (cause unknown). `notes/decisions.md` left open whether a harness cause exists; this is a data point for it.
- **fastapi_14609 b2/ng**: "likely unimportable" is inferred from `rm` of modules that unedited reference files still import. I did not run it.

## 3. Where the agent seconds went

Method: for each tool call, time = generation wait before the call (previous observation -> this call) + tool execution, assigned to the
kind of call that step produced. Thinking therefore lands in whatever the model did next; "explore" means "steps that ended in a read/grep".

| | explore | scratch script | run py/tests | edit | edit test-like file | submit | lost turn | cut off at cap |
|---|---|---|---|---|---|---|---|---|
| 36 unresolved (mean 217 s) | 62.0% | 4.1% | 8.0% | 17.9% | 2.0% | 0.9% | 0.7% | 4.3% |
| 11 resolved (mean 173 s) | 38.3% | 17.5% | 9.1% | 20.8% | 10.6% | 0.7% | 3.0% | 0 |
| unresolved, A (no source change, 12) | 76.3% | 7.6% | 7.5% | 1.1% | 0 | 0 | 0 | 7.4% |
| unresolved, B (wrong target, 6) | 55.1% | 1.1% | 4.6% | 26.2% | 3.8% | 2.9% | 2.8% | 3.4% |
| unresolved, C (incomplete, 13) | 59.1% | 1.3% | 5.9% | 27.4% | 2.5% | 1.0% | 0.2% | 2.6% |
| unresolved, D (equivalent, 5) | 45.4% | 6.7% | 18.0% | 21.5% | 3.2% | 0.8% | 1.4% | 3.0% |

What this says:
- **99.3% of covered agent time is model generation; tool execution is 0.7%** (resolved: 98.2% / 1.8%). Tools are effectively instant. The
  4-minute cap is a cap on generated tokens: ~29 tokens/s, so ~7,000 tokens per task (median completion tokens/run: 6,372 unresolved, 5,966 resolved).
  This is why `tool_calls` is irrelevant as a budget (max 52 of 60 used).
- Time to the first successful source edit: median **125 s** for unresolved vs **78 s** for resolved; 11 of 36 unresolved runs never edited
  source at all (vs 0 of 11 resolved). 14 of the 25 unresolved runs that did edit started editing after 120 s (resolved: 3 of 11).
- Single generations over 30 s carry 29% of all generation time in unresolved runs (51 of 932 calls; longest 117 s) and 28% in resolved runs.
  So long-generation habits are not what separates the groups; *what the steps were spent on* is: A-runs put 76% into reading, with 7.6% in
  scratch scripts, and ~0 into editing.
- Resolved runs are close to the cap too: 5 of 11 finished after 215 s (latest 243 s). The cap sits at the upper end of what even the successes use.
- 36 of 48 runs reached a prompt above the 14,336-token compaction line (the earlier notes' point), and 3 hit the 16,385-token wall (A1).
- Lost turns are small: 2 malformed tool calls in unresolved runs, 0 in resolved; 8 `read_file` calls with mangled argument names (e.g.
  `start_line"`), which silently return the file head instead of the range (2 in resolved runs, 6 in 3 unresolved runs). I would not put weight on this.
- Scratch files left in the final patch: 5 of 11 resolved runs, 10 of 37 unresolved (counting the extra row). Scratch files alone do not prevent
  a resolve (this matters for section 5).

## 4. What more time or more tool calls would and would not fix

Rule-based, from `budget_class()` in the script (first rule that fires): this encodes what the trace shows, not a prediction that a longer
run would resolve.

| class | task-runs | tasks | would more time / calls help? |
|---|---|---|---|
| `too_large` | 7 | fastapi_14609 (3), fastapi_15030 b2, rich_3930 (3) | **No, not at any plausible cap.** rich_3930 needs ~43 min just to type its additions; fastapi_15030 floor is 178 s of a 240 s cap before any reading. fastapi_14609 floor is only 88 s, but 20 files at the observed pace (3 of 20 files by the cap) extrapolates to roughly 820-980 s (3.4-4.1x), crude, and the partial tree is already broken |
| `stopped_on_own` | 6 | requests_6757 (3), fastapi_15023 b1, fastapi_15030 b1, ng | **No.** The agent submitted with 19-113 s unused; a larger cap would not have been spent. The fault is interpretation |
| `info_missing` | 5 | rich_3061 (3), rich_3942 ng, fastapi_15023 ng | **No.** Hidden tests assert names/values absent from the statement (`extend_style`, exact styles, a new route name); more reading cannot find them |
| `already_complete` | 5 | requests_6629 b2, requests_7502 b1/b2, requests_7505 b1/b2 | **No.** The patch is already there; time cannot add to it |
| `requests_capped` | 4 | requests_6629 b1/ng, requests_7502 ng, requests_7505 ng | **No evidence it would.** More time would at best reach D, and 0 of 5 D-patches resolved |
| `config_overflow` | 3 | rich_3942 (2), fastapi_15023 b2 | **No; different fix.** Context-window error (`max_output_tokens` 16,384 of a 32,768 window caps the prompt at 16,384 tokens). Fixing it frees the run to continue, but both tasks are `info_missing`, so I expect 0 of 3 to flip (not tested) |
| `maybe_low` | 3 | fastapi_15785 (3) | **Possibly, low confidence.** The right internals were in view at 24-129 s and then 100+ s went to reading; but the agent planned the wrong API shape and the tests need `RouteContext`, which the statement never names |
| `maybe_more_time` | 3 | rich_4070 (3) | **Plausibly.** The only task where the work was on target, listed in the statement, and not blocked by missing information. `logging.py` was finished by 67-101 s in each run, and the only test that changes (`getpass` patched at `getpass.getpass`) needs one deferred import. But all three runs left `console.py` half-refactored, so the same time would have to be spent on *not* breaking it; crude extrapolation to finish all 9 files is 790-910 s (3.3-3.8x) |

So: **plausible 3 of 36 (1 task), possible 3 more (1 task), not helped 30 of 36.** In plain terms: raising the cap converts at most
1-2 of the 12 tasks; most of the 12 are decided by information the agent does not have, by task size, by a config limit, or by something I cannot
see in the verifier. Tool-call count never constrained anything.

What might move these, as the evidence suggests (not tested): the overflow fix (3 runs, and it turns a dead run into a measurable one); the
"agent stops with 78-113 s unused and an effectively empty patch" behaviour on requests_6757; reverting a correct fix because a self-written repro
passed (requests_6629 b1); and a rule that stops the agent from deleting imports before it has added their replacements (rich_4070, fastapi_14609).

## 5. The requests anomaly, and what I am least sure of

`requests_*` is **0 of 12** task-runs; fastapi + rich is 11 of 36. Five task-runs on three requests tasks (6629 b2, 7502 b1/b2, 7505 b1/b2)
carry patches I judge equivalent to the reference (6629 b2 is the reference's `__reduce__` line for line in effect; 7502 and 7505 apply the
same `hasattr(..., "read")` logic at the same sites, 7505 via a helper like the reference's `has_read`). All five were verified by the harness
and not resolved. Facts that bear on it:
- 7502 b2 and 7505 b2 are the clean cases: submitted patches, verifier ran (verdict "failed" for 7502 b2).
- After the agent stops, requests tasks spend a median 82 s in verification (n=12) vs 5 s fastapi, 8 s rich.
- All five carry scratch files in `/workspace`, but so do 5 of 11 resolved runs, so by itself that is not an explanation.
- In the agent's own sandbox the 6629 bug did not reproduce in two of three runs' repro scripts (b1, ng; simplejson is installed and its
  `JSONDecodeError` round-trips). If the verifier shared that environment, an *empty* source patch would already pass 6629, yet b1 and ng
  (no source change) did not resolve; and if the verifier instead used stdlib `json`, b2's patch should pass, yet it did not. So a simple
  "different environment" story does not explain both; something that fails regardless of the patch (H1/H2 below) does.

Hypotheses, none confirmed: (H1) the verifier's pytest target for requests is a whole test file whose unrelated tests fail in the sandbox, so
exit code is never 0; (H2) scratch files in the patch interact with requests' test collection; (H3) my equivalence reading is wrong.
H1 predicts the *reference* patch also fails; H2 predicts a D-patch without scratch files would resolve; H3 predicts nothing special. The
discriminating test is a **gold-patch control**: submit each requests task's reference `patch` through the same verifier. I did not run it
(read-only, no Kaggle). Until then I treat the 5 D rows as "unexplained", not as "agent failed".

Other uncertainties, stated plainly:
- **Small, correlated sample.** 12 tasks; the 3 runs share tasks and (near) greedy decoding, so 36 task-runs behave like ~12 tasks. Category
  percentages are descriptive only. No significance claim is made or implied.
- **Nothing was executed.** All "tree state" labels come from reading the agent's tool calls against the reference diff. The final patch is
  reconstructed from `edit_file`/`write_file`/`rm`/shell-redirect calls; as a check the rebuilt file count equals the CSV `files_changed` in 48/48
  task-runs, but that validates file lists, not contents. The fastapi_14609 and rich_4070 "NameError"/"unimportable" claims are inferred.
- **Hidden tests are only `test_patch`.** `tasks.jsonl` has no FAIL_TO_PASS / PASS_TO_PASS lists, so which tests decide the verdict is unknown.
  UNDERSPEC flags (7 tasks) are my judgement of test_patch vs statement; LARGE (3 tasks) is mechanical (>300 lines or >=9 files).
- **9 of 36 labels are medium confidence** (fastapi_15785 x3, requests_7502 x3, requests_7505 b1/b2, rich_3061 b2); they rest on my reading of intent/equivalence.
- **The budget classes are rules, not forecasts.** The 790-980 s extrapolations assume files take equal effort and the pace stays constant; both are wrong.
  The 43-minute figure for rich_3930 depends on the 3.5 chars/token assumption and ignores that the real PR generates tables with a script.
- **Time attribution is coarse** (section 3 method), and "explore" includes thinking that preceded each read.
- **Verdict strings are as recorded at run time.** I read `budget_exhausted`/`error`/`failed` from the CSV only to find cap hits and overflows; everything else is from traces.
