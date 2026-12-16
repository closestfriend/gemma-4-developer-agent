# think-1k and diag-8min: what the two arms changed

**Valid as of: 2026-10-03.** Inputs: `eval/{baseline-v1,baseline-v2,no-graph-v1}-2026-10-02.csv`, `eval/{think-1k-v1,diag-8min-v1}-2026-10-03.csv`,
their `*-traces/`, `eval/*-run_meta.json`, `evidence/tasks.jsonl`. Every number below is printed by
`python3 experiments/arms_think_diag.py` (stdlib only, read-only; it imports `experiments/failure_modes.py` rather than forking it).
**Nothing was executed**: no patch was applied and no test was run (there are no source checkouts at the base commits in the repo).
"Equivalent to the reference" and "unimportable" are readings of diffs, labelled as such.

## Answer

**1. diag-8min.** The extra 240 s and 60 calls bought no conversion and, on this evidence, no patch that is closer to the reference in behaviour.
Of the 12 never-resolved tasks, 6 submitted on their own (4 of them after 240 s, so the baseline cap had been cutting them), 5 hit the 8-minute cap and 1
died of a context overflow at 317 s. 11 of 12 landed in a failure category the same task already had in b1/b2/ng; the one new one is `fastapi_15785`,
which went from "never edits" to "edits the wrong class". `rich_4070`, the report's likeliest conversion, edited 4 of 9 reference files (2 in the other
runs) but, by my reading of the diff, left `rich.console` unimportable (it removed `import inspect` while `inspect.currentframe` is still a default argument), and never ran Python. `fastapi_15785` got its first edit at 232 s, but the method went into the wrong class, the agent's own script showed the
`AttributeError` at 318 s, and the next 170 s were reading. Three requests tasks reached a patch I judge equivalent to the reference (all three
`D`), as b1/b2 had within 240 s; none resolved (requests is now 0 of 20 task-runs), and two of those patches contain no scratch file. The failure-modes
budget rule survived (0 conversions against "at most 1 or 2"); its ranking of which task would convert did not. A/A flips between b1 and b2: 0; diag vs
either baseline: 0 discordant pairs.

**2. think-1k.** The saved reasoning did not become more steps, more edits or different tools. Agent steps in the first 240 s: 363 against 365 to 418 in the
other four runs; source edits 24 against 33 to 45; the tool mix is flat. What changed is the shape of generation: steps over 1,100 completion tokens fell from
12 to 14 to 6 (and from 22 to 26% to 9% of tokens), the longest step from 2,276 to 4,111 tokens to 1,900, but the mass moved into 400 to 1,100-token steps
(50% of tokens against 25 to 38%), not into additional steps. On the solved tasks the agent finished earlier on two of three (`fastapi_13537` 131 s against
182 to 239 s; `fastapi_14372` 173 s against 213 to 243 s). The `rich_3454` loss looks like noise rather than an arm effect (medium confidence): the agent's source
fix and test edit were the same as in the two baseline runs that resolved, and it died because it ran `pytest ... -v` (10,277 characters) when its prompt was
13,527 tokens, 800 below the compaction line; no other `rich_3454` run used `-v`. The reasoning-budget arm did not increase overflows elsewhere (1 of 16, against
1, 2, 0, 1 in b1, b2, ng, diag). The one-sample caveat stands: I cannot rule out that shorter thinking changed which command the agent chose.

**3. Contradictions.** Section 4 lists them. The ones that matter: the decisions entry counts 4 overflow deaths in 6 runs; the CSVs give **5** in the five full runs
(it omits diag-8min's `rich_3942`). Its "total output tokens unchanged, so the saved reasoning was not spent" argument is invalid on its own because tokens per task
are pinned by the time cap (the conclusion survives on steps and edits). The failure-modes report's scratch-file hypothesis (H2) for requests loses support. And the premise
that `rich_3454` failed in every non-baseline arm is wrong for diag-8min, which resolved it.

## 1. Per-task table

`dg` = diag-8min, `tk` = think-1k. Category codes are the failure-modes report's (A1 overflow/no edit, A2 read only, A3 right fix reverted, B wrong target,
C on target but incomplete, D equivalent to the reference by reading). "Closer?" compares reference files edited and the state of the tree with the best of
b1/b2/ng/tk. Conf = confidence in the dg label (high = read directly from trace/CSV, medium = judgement of equivalence/intent).

| task | dg ended (agent s) | dg cat (b1/b2/ng cat) | what 240 to 480 s bought | closer to reference? | tk outcome (source edits by 240 s) | conf |
|---|---|---|---|---|---|---|
| fastapi_14609 | cap 458 | C (C/C/C) | 40 more calls, 9 more source edits; 4 of 20 ref files (others 3) | files +1, but `routing.py:640,680` still call `annotation_is_pydantic_v1`, whose import (step 53) and definition (step 18) were removed; 3 edits (steps 56 to 58) were malformed and never applied; 0 python runs | cap (7) | high; breakage inferred |
| fastapi_15023 | submitted 254 (244) | B (B/A1/B) | the submit itself, 4 s after the baseline cap | no: docs + `tutorial001`; reference edits `tutorial002`, never opened | cap (0) | high |
| fastapi_15030 | submitted 144 | C (C/C/C) | nothing; 336 s unused | no: same `SSEResponse` as b1; reference is a new `fastapi/sse.py` | cap (3) | high |
| fastapi_15785 | cap 486 | **B** (A2/A2/A2) | first edit at 232 s; then 170 s reading | no: `iter_route_contexts` added as a method inside a class defined before `APIRouter`; tests call a module-level function and `RouteContext` | cap (0) | high |
| requests_6629 | submitted 370 (359) | D (A3/D/A2) | correct line landed at 327 s | equal to b2's patch (b2 had it at 210 s); `reproduce_issue.py` left in patch | cap (0) | high |
| requests_6757 | submitted 137 | B (B/B/B) | nothing; 343 s unused | no: `tox.ini` only, as in all 5 runs | submitted (2) | high |
| requests_7502 | submitted 261 (250) | D (D/D/B) | all 3 edits done by 238 s; extra time removed the scratch file and re-submitted | equal to b1/b2 in logic, no scratch file | cap (0) | medium |
| requests_7505 | submitted 337 (331) | D (D/D/C) | 2 edits at 250 to 252 s | equal to b1/b2 in logic (inline `hasattr`), no scratch file | cap (2) | medium |
| rich_3061 | cap 461 | A2 (A2/C/A2) | nothing: 0 source edits, one 103 s generation, 3 scratch scripts showing `expand_tabs` "already works" | no | cap (0) | high |
| rich_3930 | cap 419 | C (C/C/A2) | 4 edits in `cells.py` from 241 s | no: 1 of 26 ref files, helper named `graphemes`; tests import `split_graphemes`, `CellSpan`, `split_text` | cap (0) | high |
| rich_3942 | overflow 317 | A1 (A1/A1/A2) | 21 calls (reads and one pytest), 0 edits, then overflow | no | cap (0) | high |
| rich_4070 | cap 475 | C (C/C/C) | 11 more edits; 4 of 9 ref files (others 2); `getpass` deferral added at 288 s (b1, ng, tk removed the import without adding one; b2 did not touch it) | files +2, but top-level `import inspect` removed with `inspect.currentframe` (`console.py:1904`) and `inspect.stack()` (`:1933`) left; `theme.py` lost `import configparser` with no deferred import; 0 python runs | cap (6) | high; NameError inferred |

Run-level: diag 4/16 (same four tasks as baseline), think-1k 3/16, baselines 4/16 each, no-graph 3/16. Calls after 240 s in diag: 187 of 462; source edits at or before 240 s: 29,
after: 30 (over these 12 tasks). Total agent time in diag 79.8 min against 50.2 and 54.1 for the baselines; wall clock 87.5 min against 57.6 and 61.0 (`aggregate.py`).

## 2. Evidence for question 1 (what the extra budget bought)

### 2.1 How the 12 diag runs ended (high; CSV + traces)
5 cap (all "Agent exceeded session timeout (8.0 min)": `fastapi_14609`, `fastapi_15785`, `rich_3061`, `rich_3930`, `rich_4070`), 6 self-submitted (`fastapi_15023`, `fastapi_15030`,
`requests_6629`, `requests_6757`, `requests_7502`, `requests_7505`; verdict "failed" for all six, i.e. the verifier ran), 1 overflow (`rich_3942`). Maximum tool calls 82 of 120; the
tool-call cap still never binds. Four of the six self-submitters submitted after 240 s (254/244, 359, 250, 331); in the baselines those tasks were cut at the cap and
they were mostly cut at the cap (`requests_7502` b2 and `fastapi_15023` b1 submitted on their own) and every verified patch failed. The other two (`fastapi_15030`, `requests_6757`) used 144 s and 137 s of 480 s: more budget cannot help a run that stops by itself.

### 2.2 The report's predictions, task by task

| prediction in failure-modes-2026-10-03.md | what diag-8min showed | verdict |
|---|---|---|
| `rich_4070` "plausible" (class `maybe_more_time`); "the same time would have to be spent on *not* breaking" `console.py` | at 2x cap: 4 of 9 files, still cap-limited at 475 s, still left `console.py` in an unverified, likely-unimportable state; the agent ran no Python (0 of 31 `run_command`s; also 0 in the other 4 runs of this task) | not borne out; the second half borne out |
| `fastapi_15785` "possible, low confidence"; agent plans the wrong API shape | first edit at 232 s as a **method** (the report's predicted wrong shape), in the wrong class; no fix in the next 170 s | the shape prediction held; no conversion |
| `stopped_on_own`: a larger cap would not be spent (`requests_6757`, `fastapi_15030`) | submitted at 130 s and 141 s again, same patches | held |
| `info_missing`: more reading cannot find it (`rich_3061`, `rich_3942`, `fastapi_15023`) | `rich_3061` read and ran scratch scripts for 461 s with 0 edits; `rich_3942` made 21 calls (mostly reads) and overflowed; `fastapi_15023` same wrong files | held |
| `already_complete` / `requests_capped`: time cannot help; "0 of 5 D-patches resolved" | 3 more D-patches (6629, 7502, 7505), 0 resolved: **0 of 8** | held, strengthened |
| `too_large`: not at any plausible cap | `fastapi_14609` 4 of 20 files at 2x; `rich_3930` 1 of 26 with non-matching names | held |
| rule: "3 or more conversions would mean the budget rule is wrong" (decisions.md) | 0 conversions | rule held; its pick of which task would convert did not |

### 2.3 "Got further, finished, or went in circles" (measured, then read)
- Seconds from the last successful source edit to the end of the agent: `fastapi_14609` 147 s (26 calls), `fastapi_15785` 169 s (30 calls), `rich_3930` 103 s, `rich_4070` 29 s; `rich_3061` and `rich_3942` never edited. (`arms_think_diag.py` computes the edit times; the call counts come from the same events.)
- `fastapi_14609`, steps 55 to 80 (t=314 to 458): three malformed `edit_file` calls with no `old_string` (steps 56 to 58), then 13 `grep` commands containing a literal backslash-quote that all errored (steps 60 to 80). That is circling. The first of them follows a context compaction (prompt fell to about 4.8k at step 59). One task, association only.
- In the whole extra window, 14 of 79 `run_command`s contain a literal backslash-quote and 12 of those errored, against 1 of 177 before 240 s; 13 of the 14 are `fastapi_14609`. Without that task the late window has 1 of 63. So this is one task's loop, not a general late-run decay (medium; descriptive, n small).
- Edit tool failures: 10 of 40 `edit_file` calls after 240 s against 7 of 43 before. Not a clear difference.
- Finished a change: only the three D tasks, and each matches what b1/b2 had within their 240 s window (first edits at 116 to 229 s). For `requests_6629` the diag run needed until 327 s to write the line b2 wrote at 210 s.
- `rich_4070`, the specific defect (high that the diff reads this way; the NameError is inferred, not run): `import inspect` removed at step 28 (t=194); the base file has `currentframe: ... = inspect.currentframe` as a default argument (grep output at step 10) and `inspect.stack()` (step 23). The reference replaces both. A default argument is evaluated at import, so `import rich.console` would raise, which would fail `tests/test_console.py` and `tests/test_syntax.py` (the two files `test_patch` touches) entirely. The test-specific part (a deferred `from getpass import getpass`, which works with `monkeypatch.setattr(getpass, "getpass", ...)`) was done correctly at 288 s.
- Confound: the task prompt states the budgets (`Time allowance: 8.0 minutes`, `120 calls`, `200 turns`). Checked on all 16 tasks: those three lines are the only difference from baseline-v1's steps 1 to 2. The agent knew it had 8 minutes, so "what extra time buys" is for an agent that knows its allowance; self-submission times may reflect that. Cannot be separated here.

### 2.4 requests, the scratch-file hypothesis
`requests_*` is now 0 of 20 task-runs. Eight patches are judged equivalent (5 from the earlier report, 3 new). Two new ones (`requests_7502` and `requests_7505` in diag) contain no scratch file (rebuilt from tool calls; CSV `files_changed` agrees) and failed. H2 in the earlier report predicted such a patch would resolve. Equivalence is my reading of diffs against hidden tests that check behaviour over HTTP (`test_post_named_tempfile`, `test_post_getattr_proxy_read_only`, both through `httpbin`), so this weakens H2 without proving H1 (whole-file pytest meets the offline sandbox). Verification took 68 to 75 s for every diag requests task. The gold-patch control is still the only thing that separates H1 from H3 (equivalence wrong). `requests_6629` in diag is the cleanest case: `return CompatJSONDecodeError.__reduce__(self)`, the reference's line, and a scratch file at the repo root.

## 3. Evidence for question 2 (think-1k)

### 3.1 Cap is enforced, but it bounds thinking, not the step (high)
Agent steps with a timestamp at or before 240 s, 16 tasks:

| run | steps | completion tokens | mean tokens/step | steps >1100 tok | share of tokens in them | share in 400 to 1100-tok steps | longest step (tok) | longest message (chars) |
|---|---|---|---|---|---|---|---|---|
| b1 | 418 | 86,518 | 207 | 12 | 26% | 25% | 4,111 | 12,936 |
| b2 | 384 | 92,986 | 242 | 13 | 23% | 35% | 3,609 | 11,198 |
| ng | 397 | 93,893 | 237 | 14 | 24% | 37% | 2,841 | 10,625 |
| **tk** | **363** | **88,013** | **242** | **6** | **9%** | **50%** | **1,900** | **4,201** |
| dg (first 240 s) | 365 | 89,504 | 245 | 12 | 22% | 38% | 2,276 | 10,434 |

Mean tokens per step is unchanged (242 against 207 to 245); the long tail is gone and the middle grew. A 1,024-token reasoning budget leaves steps up to 1,900 tokens (thinking plus visible text plus tool arguments).
Whole-trace totals are 89,479 completion tokens for tk against 86,564 and 93,766 for b1 and b2, but tokens per task are bounded by the time cap (about 29 tokens/s x 240 s), so equal totals follow from the cap.

### 3.2 No more steps, no more edits, same tools (high on counts, medium on interpretation)
First 240 s, 16 tasks: read_file 132 (tk) against 114 to 132; run_command 171 against 171 to 204; edit_file 32 against 39 to 55; write_file 15 against 12 to 25; python/pytest runs 51 against 39 to 54;
tasks with a source edit 9 of 16 against 11 to 13; source edits 24 against 33 to 45; median first source edit 76 s against 109 to 120 s (that median is over fewer tasks).
The edit shortfall comes from three tasks where both baselines edited and tk had no source edit by 240 s: `requests_6629`, `requests_7502` (scratch files only) and `rich_3930`. ng also made no edit on two of those, so only `requests_7502` is tk-only. Direction is opposite to "more edits"; magnitude is near the spread between runs that should be equal (b1 and dg's first 240 s: 45 and 33). No variance model, so no significance claim.
Solved tasks (agent end s / steps): `fastapi_13537` tk 131 / 15, others 182 to 239 / 11 to 24; `fastapi_14372` tk 173 / 31, others 213 to 243 / 35 to 45; `rich_3905` tk 64 / 16, others 61 to 93 / 15 to 16. Two of three are faster than every other run; n is three tasks, and the cap does not bind on them, so the resolved count is unaffected.

### 3.3 rich_3454: noise or the arm?

| run | outcome | source fix (s) | test-file edit (hunk start line, s) | pytest runs (prompt tokens, output chars) |
|---|---|---|---|---|
| b1 | resolved | 38 | line 143, left in | (13,692; 624) |
| b2 | resolved | 37 | line 143, left in | (14,744; 3,571) then compaction; (10,761; 624) |
| ng | apply-fail | 31 | line 134, left in | (9,735; 3,591), (11,950; 624) |
| tk | **overflow** | 34 | line 143 | (12,335; 3,631), **(13,527; 10,277, with `-v`)** |
| dg | resolved | 34 | line 131, **removed again at 166 s** | (12,467; 3,591), (14,354; 624) |

Hidden `test_patch` hunk starts at line 134. Read from the table: the failure in each non-baseline arm has a different mechanism, and diag resolved the task. tk's source fix is identical in substance to b2's and the test line sits at 143 (same as b1/b2), so nothing in tk's patch would have collided. The death is arithmetic: last successful prompt 13,527 plus a 1,058-token step plus a 10,277-character observation exceeds 16,384. b2 ran a 3.6k-character pytest at 14,744 and survived only because compaction fired at the next step. tk was about 800 tokens below the compaction line when the large output arrived.
Judgement (medium): a task-specific hazard (prompt sitting just under the compaction line when one verbose command landed), not evidence that the arm hurts. Support: the two tasks that overflowed in baselines did not overflow in tk, and the overflow count is 1 of 16 in tk against 1/2/0/1. Against: one sample, and shorter thinking may have changed the command chosen (`-v`); this cannot be tested here. A/A flips on the resolved set: 0 (b1 vs b2); think-1k vs b1 or b2: 1 discordant pair, McNemar p = 1.0.

## 4. Question 3: what contradicts the report or the recent decisions

1. **Overflow count (high; CSV).** decisions.md (2026-10-03, "First public score") says "4 deaths across 6 runs (`rich_3942` x2, `fastapi_15023`, `rich_3454`)". The CSVs give 5 in the five full runs (smoke has 2 tasks, 0 deaths): `rich_3942` x3 (b1, b2, diag at 317 s), `fastapi_15023` (b2), `rich_3454` (tk). Last prompts before death were 12,997 to 14,114 tokens, followed by a large observation or a large step (table in `arms_think_diag.py --section overflow`).
2. **"Reproducible, with a known test case" (medium).** `rich_3942` overflowed in 3 of 5 runs; in ng and tk it reached the cap with 0 edits instead. The fix (8192) removes a random loss, but the report's expectation that the freed runs will not resolve (`info_missing`) is consistent with diag: with the budget doubled it made 21 calls, no edit, and died at 317 s. The one overflow death whose task plausibly would have resolved is tk's `rich_3454` (medium).
3. **"Total output tokens unchanged" (high that the argument is weak).** Tokens per task are bounded by the time cap, so equal totals show nothing about behaviour. The conclusion is right on better evidence (3.1, 3.2). The note's "largest call's reasoning about 3,500 characters" is a different measure from my longest message (4,201 chars, thinking plus visible text) and not a conflict.
4. **Scratch-file hypothesis H2 (medium).** See 2.4: two scratch-free equivalent patches failed. The report's "unexplained, not agent failed" for the D rows is still the right wording.
5. **Ranking in the budget analysis (high).** `rich_4070` did not convert at 2x; `fastapi_15785` got an edit, wrong. The rule "at most 1 to 2" held with 0. The analysis's "more time could plausibly change the verdict in 3 task-runs (all rich_4070)" is not borne out for that task at 475 s of agent time; its own caveat ("same time spent on not breaking it") was the correct one.
6. **rich_3454 reset (medium).** The report says test-file edits are reset per the README yet ng's apply failed, "overlap with the hidden hunk likely". Diag adds a pair: line inserted at 131, removed at 166 s, resolved; ng's line left at 134, apply failed. Consistent with overlap being the trigger and with the reset not preventing it. Cause still unknown.
7. **Premise in the brief (high).** "`rich_3454` has failed for a different reason in each non-baseline arm": diag resolved it (3 of the 5 runs). decisions.md states this correctly.
8. **"Otherwise identical to baseline" for diag (high).** True, except the prompt states the larger allowance (2.3).
9. **Minor.** `eval_config_hash` is the same (`1da17638a1c7`) for baseline, no-graph and think-1k: it hashes the budgets only, so the CSV cannot identify the arm; `run_meta.json` (bundle hash `0d04e2f471f0` against baseline-v2's `2144057075c6`) can. baseline-v1 has no `run_meta.json`.

## 5. Uncertainties

- **Nothing was run.** Every "unimportable", "equivalent", "wrong class" is a reading. The `rich_4070` and `fastapi_14609` breakage is inferred from removed names that remain referenced; neither was imported.
- **Small, correlated sample.** 16 tasks, five runs of the same tasks; trajectories vary run to run (`rich_3454` took 23, 24, 12, 9, 18 steps), so per-task process differences between two runs say little. The only repeatability measure is the resolved set (0 A/A flips).
- **Category labels are judged.** 12 diag labels: 10 high, 2 medium (`requests_7502`, `requests_7505`); the script checks each against mechanical preconditions (12 of 12 consistent), not its correctness. The earlier categories are copied from the report, not re-derived.
- **Rebuilt patches check file lists only.** Rebuilt file count equals CSV `files_changed` in 74 of 74 non-overflow, non-apply-fail task-runs; contents are not verified.
- **Edit-count comparison for think-1k has no variance model.** 24 against 33 to 45 is the lowest of five runs but I cannot say how far outside chance it is.
- **Step-token shift (3.1) is descriptive.** I did not separate thinking tokens from visible text; `message` mixes them.
- **Late-window quoting loop** is one task; I did not test whether compaction causes it.
- **Not forecast:** nothing here predicts the scorer. Dev score already failed to predict the public score (decisions.md).

Reproduce: `python3 experiments/arms_think_diag.py` (sections `outcomes diag think rich3454 overflow requests checks`).
