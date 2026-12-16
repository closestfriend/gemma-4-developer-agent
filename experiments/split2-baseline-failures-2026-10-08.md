# Why 9 of 16 tasks did not resolve in the first baseline run on dev split v2

**Valid as of: 2026-10-08.** Run: `eval/baseline-split2-v1-2026-10-05.csv` (+ `-traces/`, `-run_meta.json`), bundle `2144057075c6`,
split `0b76f1eacc18`, 7 of 16 resolved. Earlier runs of the four kept tasks: `baseline-v1`, `baseline-v2`, `no-graph-v1`, `think-1k-v1`,
`diag-8min-v1`. Every number below can be reproduced with `python3 experiments/split2_failures.py` (stdlib only, read-only; it imports
`experiments/failure_modes.py` instead of forking it). Nothing was executed against the repositories under test; every statement about what
a patch "would do" is a reading of the diff, except where a line says "stub replay".

## Answer

The 9 failures are two different problems. **Five tasks (rich_3942, rich_3061, rich_3930, fastapi_15800, fastapi_14306) are decided by
information the problem statement does not give**: the hidden tests import or assert names, keyword arguments, message text or exact
output that appear only in the reference patch (e.g. `Text.extend_style`, `split_graphemes`/`CellSpan`/`split_text`, `endpoint_ctx=`,
exact ANSI snapshots, an 858-line `tests/test_frontend.py` for a statement that is a PR template). A behaviour change in the agent cannot
supply those names; the reference fix passing in our sandbox only shows the names exist, not that they are derivable (judgement, medium-high).
**Four tasks (rich_4070, fastapi_15589, fastapi_14986, rich_4006) are fixable from the statement by behaviour** and each failed for a
different proximate reason: rich_4070 left `rich/console.py` half-refactored (imports deleted, uses kept) and never ran Python; fastapi_15589
wrote a repro that passed on unmodified code, concluded "already works", and never opened the existing test file for the feature;
fastapi_14986 misread "do not store `root_path` in servers" as a default flip *and* had its escaping edit silently turned into a no-op by
`edit_file`'s "unescaped" fallback; rich_4006 spent 164 of its 239 s in two generations (2,705 and 3,030 tokens), made one edit at 239.1 s that stops the leading-variation-selector hang but not the `\x1b` hang, and then overflowed the context. Across all 9: **0 submitted, 6 made no surviving source
edit, and all 7 resolved runs did the opposite** (edited source by 153 s, median 84 s; ran Python after the last edit; 6 of 7 submitted).
The four kept tasks fail the same way in all 6 runs (rich_3942: no source edit, only the ending varies between overflow and cap;
rich_4070: the same half-refactored `console.py`; rich_3061 and rich_3930: no or one non-matching edit). The best-supported cross-cutting cost is long reasoning that re-quotes code (unresolved runs: 61 s per run in generations of 1,000+ tokens;
resolved: 15 s), followed by re-reading after context compaction. Neither is shown to cause a failure; both are shown to consume the time
in which the resolved runs had already edited. **Out-8k would not have saved either overflow task** (section 5; judgement, medium-high). No intervention below has a
measured effect on these tasks; the ranking is by mechanism strength and by risk to the 7.

## 1. Per-task table

Class: **I** = hidden tests need names/text/output the statement does not give (judgement, from reading `test_patch` against the statement);
**B** = fixable by behaviour from the statement. "Earlier runs" = the 5 earlier runs of the 4 kept tasks (none for the 5 new tasks).
Confidence is for the proximate cause, from the trace.

| task | split-v2 outcome (agent s / calls) | proximate cause (measured) | vs reference and `test_patch` | class | same in earlier runs? | conf |
|---|---|---|---|---|---|---|
| rich_3942 | cap, 225 s / 28 | 0 edits. markdown.py opened 15 times, default_styles.py 6; 3 compactions (84, 136, 209 s); 9 calls repeated an earlier call | statement is 54 chars ("Update to markdown styles"); reference rewrites style values and `Heading`/table rendering; tests assert exact ANSI strings in 3 files | I | yes: 0 source edits in all 5 earlier runs; ended overflow x3 (66, 70, 317 s), cap x2 | high |
| rich_4070 | cap, last event 195 s / 31 | `logging.py` done by 76 s (matches 3 of the statement's rows). `console.py`: 8 imports deleted at 172-181 s (`inspect`, `zlib`, `getpass`, `escape`, `isclass`, `Pretty`, `is_expandable`, `render_scope`), none re-added, uses left (`inspect.currentframe` default arg line 1897, `isclass(` 1317). 0 Python runs. Final 45 s: a generation that never completed | 2 of 9 reference files. Unimportable `console.py` is **inferred** (default arg evaluated at class creation), not run. Hidden change: `getpass` patched at `getpass.getpass`, plus a `Console` import | B | yes: cap 6/6; 2 of 9 ref files in 5 of 6 runs (4 of 9 at 2x time); 0 Python runs in all 5 earlier runs; imports removed without replacements in 3 of the 5 (earlier reports), `getpass` deferral added in diag-8min and still unresolved | high (pattern), medium (NameError) |
| rich_3061 | cap, 236 s / 31 | 5 empty greps for `extend_tabs` in the first 40 s (real name `expand_tabs` found at 45 s), then reading; repro written at 162 s; 0 source edits; after a compaction at 206 s it re-read `expand_tabs` and re-ran an earlier grep | reference adds `Text.extend_style`, `Span.extend`, rewrites `expand_tabs`, and changes `Text.append` (`if style:`) which `test_panel.py` needs; tests call `extend_style` by name and assert exact span lists | I | yes: 0 source edits in 4 of 5 earlier runs, 1 edit (`expand_tabs` only) at 209 s in baseline-v2; cap 6/6 | high |
| rich_3930 | cap, 247 s / 15 | 0 source edits. 3 reasoning calls of 1,803 / 1,959 / 2,094 tokens = 188 s of 247 s; the last two ended in `read_file` of files already read (cells.py read 4 times, _wrap.py 2) | reference is 26 files, 12,170 added lines (24 generated data modules); tests import `CellSpan`, `split_graphemes`, `split_text` from `rich.cells` and `rich._unicode_data` | I | yes: 0 or 1 source edit in all 6 runs (one helper function), cap 6/6 | high |
| fastapi_15800 | cap, 257 s / 34 | 0 edits. A plan existed at 110 s ("`frontend` = `mount(StaticFiles(...))`"), then 140 s reading `include_router` / `_IncludedRouter`; 2 compactions; applications.py lines 1-100 read 3 times, the head of routing.py 3 times; an unscoped `grep -r StaticFiles .` returned 5,000 chars, 41 of 42 lines in docs | statement is the PR template with the title; `tests/test_frontend.py` is 858 added lines (`fallback=` validation, errno handling, WebSocket cases); reference 649 added lines in 8 files | I (and large) | new task | high |
| fastapi_15589 | cap, 254 s / 26 | 0 source edits (2 scratch files). `request_params_to_args` lines 790-830, including the `processed_keys` logic the reference changes, were in view at 47.7 s. Repro (147 s) used a plain `Header` parameter, passed on unmodified code, agent concluded "already does exactly what is requested", then 100 s on an `alias=` tangent. Existing test file for the feature never opened | reference is **one code line** plus 3 comment lines (`processed_keys.add(get_validation_alias(field))`); tests use a Pydantic header *model* and assert 422 with loc `["header","x_user_id"]`; behaviour only, no new names | B | new task | high |
| fastapi_14306 | overflow, 185 s / 30 | 0 edits; one compaction at 91 s then the same files re-read (routing.py 11 reads, exceptions.py 4); overflow on the call after a 1,400-token reasoning step and a 6,886-char `read_file` | tests construct `RequestValidationError(errors, endpoint_ctx={...})` and assert the text `"Endpoint: GET /api/test"` and `"1 validation error:"`; neither the kwarg nor that text is in the statement (the statement's example shows `File "...", line N, in fn` / `POST /items/`); 5 of 7 tests are behaviour only, but pytest runs the whole file | I | new task | high (cause), medium (class I) |
| rich_4006 | overflow, 239 s / 13 | two generations of 2,705 and 3,030 tokens = 164 s; edit at 239.1 s: `else: index += 1` for a variation selector with no prior character; overflow on the next call; the CSV reports 0 files although 5 files were touched (patch discarded) | reference also fixes the zero-width-first-character case (`"\x1b"`) and ZWJ `index += 2`; tests assert 6 new exact span outputs (e.g. `"\x1b"` -> `[(0,1,0)]`). Stub replay: the agent's edit matches 0 of 6 and the `"\x1b"` loop is still infinite | B (statement is a function name and an issue link; whether a natural fix yields `[(0,1,0)]` for `"\x1b"` is a guess) | new task | high (cause), medium (class B) |
| fastapi_14986 | cap, 256 s / 28 | edits from 119 s: `root_path_in_servers` default `True` -> `False`; `docs.py` escaping. The escape edits contain `'\u003c'` (single backslash) in the file, which Python reads as `<`: a no-op; the agent's own test said `</script>` still present at 200 s, and it spent 187-256 s debugging that (never saw the cause) | reference: stop mutating `self.servers` per request (root_path still appears in the response), add `_html_safe_json`. Tests `test_root_path_does_not_persist` and `test_legitimate_root_path_still_appears` fail with a default flip; 2 of the 3 escape tests fail with a no-op replace, the third checks unescaped output (by reading, not run) | B | new task | high (no-op, from the tool's own diff), medium (flip fails 2 tests) |

Tail note: for cap-hit runs the last recorded event is 195-257 s, not 240 s, so the cap is applied at step boundaries (inferred from those
times); the generation in flight at the cap is lost (rich_4070: ~45 s).

## 2. Evidence by task

**rich_3942 (I).** `trace_rich_3942.json`: steps 3-30, all reads and greps. At step 9 (t=44 s) the agent states "I still don't know what the
'Update' is". `read_file {"start_line\"": 151}` (mangled key) at steps 12 and 25 silently returned the file head. The v1 overflows (66 and
70 s) and this run's cap hit are the same failure with different endings: no source edit in 6 of 6 runs. Hidden tests: `test_patch` replaces
`expected = "..."` ANSI strings in `tests/_card_render.py`, `test_markdown.py`, `test_markdown_no_hyperlinks.py`. A behaviourally sensible
restyle cannot match `\x1b[1;4mHeading` / `\x1b[4;35mSub-heading`.

**rich_4070 (B).** Steps 5-7 (60-76 s): three correct edits to `rich/logging.py`. Steps 8-18 (81-102 s): ten single-name greps in
`console.py` (one per import), then a compaction at step 19 (133 s; prompt 14,341 -> 3,044) and the same greps repeated at steps 20-22
(`Pretty|is_expandable`, `getpass`, `pretty|scope`). Steps 27-29 (172-181 s) delete the imports; step 30's grep still shows
`currentframe: ... = inspect.currentframe` at line 1897. `phase_calls` counts 0 Python/pytest runs. The hidden test change is small
(`monkeypatch.setattr(getpass, "getpass", ...)`, plus `from rich.console import Console` in test_syntax), so a patch that only defers the
`getpass` import would pass the two test files **if** the rest of `console.py` is untouched (medium: I read `test_patch`; not run). The agent
spent its first 80 s on `logging.py`, which no hidden test touches. Earlier runs: same shape (failure-modes report, section 2; arms report line 54).

**rich_3061 (I).** Steps 3-11: five `grep ... extend_tabs` calls with exit code 1 (the statement's method name is wrong; the real one is
`expand_tabs`). Steps 16-23: reading `expand_tabs`, `append`, `split`, `divide`. Repro at step 24 (162 s) was aimed at the right behaviour
(`Span(1, 8, "red")`). Hidden tests need `Text.extend_style` and an `append` change the statement never mentions.

**rich_3930 (I).** Step 13 (106 s, 1,803 tokens) invents a `graphemes` helper; steps 15 and 17 (184 s and 247 s) re-derive `set_cell_size` from
an observation already in context before compaction (step 15's prompt fell 14,534 -> 4,922). In this run it chose `graphemes`; baseline-v1 chose `split_graphemes` and diag-8min `graphemes`
(earlier reports). Even the right name leaves `CellSpan`, `split_text` and `rich._unicode_data` missing.

**fastapi_15800 (I).** Steps 3-7 find the two files by 38 s; steps 14-17 plan; from 110 s on the agent reads `APIRouter.include_router`
(steps 28-34) to decide whether a `Mount` survives inclusion, never editing. Even a perfect `mount`-based
`frontend` would not match `fallback=` handling or the 858 test lines.

**fastapi_15589 (B).** The first grep (`grep -r convert_underscores .`, step 3) returned exactly 5,000 characters (cut mid-line in `docs/de/`, no truncation flag in the result), 20 of 41 lines in
translated docs; no `tests/` line is in the kept part. Step 11 (47.7 s) shows the loop and `processed_keys`. The agent's own reasoning
at step 12 reads the code correctly for the *lookup*; the reference changes the *extra-parameter check* (`for key in received_params.keys():
if key not in processed_keys`). Steps 17-25: a repro for a single `Header(...)` parameter passes; step 20: "the tests passed! ... the current
implementation already does exactly what is requested". The same shape appears earlier: rich_3061 (arms report line 51, "expand_tabs 'already
works'") and requests_6629 baseline-v1 (reverted a correct fix because its repro passed; failure-modes report).

**fastapi_14306 (I).** Compaction at step 18 (91 s; 14,523 -> 3,495). By step 32 the prompt had regrown to 13,511 (below the 14,336 line)
through re-reads, and the 1,400-token reasoning that followed proposes a `cached_property` on `Dependant` - a design with no `endpoint_ctx`.

**fastapi_14986 (B).** Step 4 (30 s) already quotes `self.servers.insert(0, {"url": root_path})`; step 10-11 read the surrounding code and decide
"change the default to False". Edits at steps 14, 16, 17, 28 went through `edit_file`'s `"strategy": "unescaped"` fallback because the model sent
literal `\n` sequences; the same fallback turned the model's `'\\u003c'` into `'\u003c'` (see the `diff` in the observations of steps 16, 17,
28). Python 3.12.13 is the sandbox (pytest header in `trace_fastapi_15589.json`, step 19), so the escape is legal and means `<`.
Agent's own run at step 25: `Content contains </script>: True`.

## 3. Patterns across the 9

Measured by `split2_failures.py`; the resolved/unresolved comparison is descriptive (7 vs 9 task-runs, confounded by run length).

| measure (split-v2 baseline) | resolved (7) | unresolved (9) |
|---|---|---|
| made a source edit (not scratch) | 7 of 7, first at median 84 s (max 153 s) | 3 of 9, median 119 s |
| ran Python/pytest after the last source edit | 7 of 7 | 1 of the 3 that edited (fastapi_14986) |
| called `submit_patch` | 6 of 7 (rich_3454 ended at 244 s) | 0 of 9 |
| generations of 1,000+ completion tokens, per run | 0.3 (15 s) | 1.1 (61 s) |
| compactions per run | 0.6 | 1.2 |
| re-reads of a file first read before the latest compaction, per run | 0.4 | 6.3 |
| calls identical to one made before the latest compaction, per run | 0.6 (2 s) | 2.9 (24 s) |
| first prompt (system + task), tokens | 3.6-5.6k, median 4.5k of the 14.3k compaction line (all 16 runs together) | |

1. **No time-bounded plan.** Unresolved runs do not edit until late or at all, and none submit. For the five class-I tasks this is not what
   decides the verdict; for the four class-B tasks it is part of it (rich_4006 edited at 239 s, fastapi_15589 never).
2. **Reasoning that re-quotes code.** Of the 16 generations of 900+ completion tokens in this run (`split2_failures.py`, "Generations" table),
   7 were followed by a call with at most 110 characters of arguments (6 reads/greps, 1 short edit) after 3.6-8.4k characters of reasoning, 32-72% of it
   inside code fences: rich_3930 steps 15, 17; rich_3061 steps 18, 20; rich_4006 step 10 (2,705 tokens, then a 35-character `read_file`);
   fastapi_14306 step 32; fastapi_14986 step 13. rich_4006 step 15 spent 3,030 tokens before a 1,104-character edit. Reasoning is kept in the
   context (rich_4006: prompt 8,956 -> 13,524 across one step with a 1,680-token observation and 2,705 tokens of thought), so it costs
   time *and* the 10k-token pre-compaction working room.
3. **Context churn.** The prompt grows from ~4.5k to the 14.3k line in 100-150 s of exploration; compaction then discards the tool results
   (decisions.md 2026-10-03 landscape, forum 744794: "summary keeps text parts only"; my evidence is the agent re-issuing identical calls
   afterwards - rich_4070 steps 20-22 repeat steps 11-12 and 15 verbatim). Confounded: compaction only happens in runs that are still
   exploring, so more compactions partly measures "slow run", not harm.
4. **"Repro passes, so it works."** fastapi_15589 now; rich_3061 and requests_6629 earlier. No system-prompt text says what to do when a
   repro passes before the fix.
5. **Edits that leave the tree broken at the cap.** rich_4070 6 of 6 runs (and fastapi_14609 earlier): delete first, replace never. A partial
   patch is still verified at a cap, so a broken tree converts a near-miss into a collection error.
6. **Unscoped `grep -r X .`**: 14 in this run, 3 cut at the harness's 5,000-character cap with no truncation flag (15589, 15800, 3942). In
   15589 and 15800 the kept part is docs translations and contains no `tests/` line; the other 11 returned under 3.3k characters.
7. **Tool-mediated corruption.** 11 of 24 successful `edit_file` calls in this run went through the "unescaped" fallback (the model sends
   literal `\n`); this matters only when the text contains backslashes (1 of 11: fastapi_14986). `read_file` with a mangled argument name
   (`"start_line\""`) silently returns the file head: 3 calls in resolved runs, 3 in unresolved (no difference).

Not a pattern: tool-call count (max 34 of 60), tool execution time (<1%), graph tools (unused), and time budget (diag-8min gave 2x time and
converted 0 of these 4 kept tasks).

## 4. Candidate interventions, ranked

Ranked by (strength of the measured mechanism) x (breadth: repository-agnostic) x (low risk to the 7). "Plausibly affects" means the mechanism
is present in the trace, not that the task would resolve. Confidence = that the intervention changes the *behaviour* named, then (in
brackets) that it changes a *verdict* among the 9. None has been tested on these tasks.

| # | intervention | plausibly affects | what it could break among the 7 resolved | conf. |
|---|---|---|---|---|
| 1 | **Reasoning discipline**: one prompt sentence (at most a few sentences of reasoning between calls; never copy code from a tool result into reasoning; write code only inside the `edit_file`/`write_file` call), optionally with `thinking_budget` 1024. Mechanism: 61 s/run vs 15 s/run in 1,000+ token generations; rich_4006 69% of agent time in two calls, rich_3930 76% in three; reasoning is retained in context | rich_4006 (most), fastapi_14986, rich_4070, fastapi_15589 (decisive minutes saved); rich_3930 / rich_3061 / fastapi_14306 (time saved, verdict unchanged: class I) | fastapi_13537 (2,007-token draft, a 59 s generation, resolved at 191 s), fastapi_14794 (1,499 tokens), rich_3905 (967) all drafted the fix in reasoning; a hard cap could remove a plan they used. think-1k (budget 1024) was run on split v1 (3/16, loss = rich_3454 overflow) where only rich_4070 could convert, so it is not evidence either way | medium (behaviour), low (verdict) |
| 2 | **"A repro that passes before your change is not a repro."** Instruct: if the repro passes on unmodified code, find the existing test for that feature (`find tests -name '*<topic>*'`), copy its setup, and reproduce through it before concluding | fastapi_15589 (primary); rich_3061 earlier runs; requests_6629 b1 | adds 1-2 calls on tasks where the first repro fails correctly (all 7 resolved); a test-file read can lead to editing tests - the prompt already forbids it | medium (behaviour), low-medium (verdict, one task) |
| 3 | **Scoped search, narrow reads**: `grep -rn X --include=*.py <src_dir>`; `grep -n` then `read_file` of 40-80 lines; do not re-read after a compaction unless the lines are needed. Mechanism: three 5,000-char greps dominated by docs; whole-file reads of 1.5-2k tokens eat the 10k working room | fastapi_15589, fastapi_15800, rich_3942, fastapi_14306 (churn); rich_4070 | narrower reads can miss context; the resolved runs have 0.4 re-reads/run, so little to lose | medium (behaviour), low (verdict) |
| 4 | **Keep the tree valid**: add the replacement before deleting the original; after each source edit run `python -c "import <module>"`. Mechanism: rich_4070 6/6 runs, fastapi_14609 earlier | rich_4070 only | 1 extra call per edit (~3 s of generation); the 7 already run Python after their last edit, so little changes | medium (behaviour), low (verdict: it would also have to finish the `getpass` deferral in the ~60 s left) |
| 5 | **Edit hygiene for backslashes**: send real newlines (not the two characters `\` `n`) in `edit_file`; after an edit that contains `\`, `grep -n` the line to confirm what landed | fastapi_14986 (one of its two defects) | none identified | high (mechanism, this instance), low (prevalence on private repos) |
| 6 | **Dated plan**: "by ~90 s you must have made your best-guess edit; by ~150 s run it; submit by ~200 s". Mechanism: 7 of 7 resolved edited by 153 s | rich_4006, fastapi_15589, fastapi_15800 (edit earlier) | none identified; but for class I tasks an early guess cannot supply the names, and diag-8min shows time was not the limit | low (verdict) |
| 7 | **out-8k** (`max_output_tokens` 8192): already shipped, 0.08 = baseline | the two overflow tasks - see below | it changes the prompt allowance to 24.5k only; no resolved run came within 1k tokens of the 16,384 wall (max prompt 15,299) | n/a: no verdict change on these 9 |

Not recommended from this evidence: more time (diag-8min), graph tools (unused), "submit earlier" (all 9 would be verified at the cap anyway,
except overflow runs where the patch is discarded), and anything that rewards guessing test-visible names (class I).

**Fragility to respect when testing any of these on the 7.** rich_3454 resolved here at 244 s with 8 edits, 4 scratch files and no submit,
and was lost in two earlier arms (no-graph: edit on a test line; think-1k: overflow). Any change that moves timing can flip it. The A/A pair
(baseline-v1 vs baseline-v2, `devharness/aggregate.py`) has 0 flips, but that was on split v1 and is a single pair; **there is no A/A on
split v2**, so a second baseline run on v2 comes before any arm comparison.

## 5. The two overflow deaths, and out-8k

Numbers from `split2_failures.py` ("overflow arithmetic"); observation size converted at 3.61 characters per prompt token (median over 98
large observations in the same traces).

| | fastapi_14306 | rich_4006 |
|---|---|---|
| last answered call | step 32, t=185 s: prompt 13,511 + completion 1,400 = 14,911 | step 15, t=239 s: prompt 14,194 + completion 3,030 = 17,224 |
| tool result added before the next call | `read_file` of routing.py: 6,886 chars (~1,900 tokens) | `edit_file` diff: 490 chars (~140 tokens) |
| next prompt (estimate) | ~16,800 (limit 16,384, the error says "at least 16,385") | ~17,400 |
| what pushed it over | a prompt just under the 14,336 compaction line (13,511) plus a 1,400-token thought and a large file read in one step | a prompt just under the line (14,194) plus **one 3,030-token thought**; the tool result was tiny |
| out-8k limit 24,576 | fits (headroom ~7,800) | fits (headroom ~7,200) |
| agent time left | 55 s (~1,600 tokens at 29 tok/s) | **1 s** |
| would it have resolved? | **no, judgement medium-high**: 0 edits so far; the hidden file needs `endpoint_ctx=` and the text `Endpoint: ...`, which the agent had not chosen and the statement does not give; ~1,600 tokens would not cover edits to two files | **no, judgement medium-high**: at most one more step before the cap; the patch would be verified, not discarded, but the stub replay shows the single edit matches 0 of 6 new cases, and `"\x1b"` still loops forever (a hang would fail or time out the file) |

So out-8k converts both from `error` (patch discarded, CSV shows 0 files although rich_4006 touched 5) to a cap-hit with a verified,
failing patch. That is a cleaner failure, not a resolve. What actually pushed both over the wall is the thought text retained in context
(rich_4006) and large reads taken just under the compaction line (fastapi_14306); out-8k moves the wall, intervention 1 reduces the load.

Stub replay is a **proxy**: it re-implements the loop of `split_graphemes` as printed in the trace (step 5 `read_file` of cells.py) with a
stub width function (0 for ESC/ZWJ/VS16, 2 above U+1F000, else 1). It stands for the real function and Unicode tables only for control flow
and cannot say anything about real widths or about the hidden tests' other parameter sets.

## 6. Uncertainties

- **One run, 16 tasks.** Repeated runs of the same tasks are not independent. The four kept tasks failed identically across 6 runs; the five
  new tasks have a single run each, so "the failure is the same every time" is established only for the four. rich_3454 is the likeliest source of an
  A/A flip on v2 (it flipped across arms on v1; see section 4).
- **Class I/B is a judgement** from reading `test_patch` against the statement. It is firmest for rich_3942, rich_3930, fastapi_15800
  (high), softest for rich_4006 and fastapi_14986 (medium: the natural choices for span values and for `<` happen to match the tests).
- **Nothing was run.** "Unimportable `console.py`", "the flip fails 2 tests", "escape is a no-op" are readings of diffs and the tool's own
  `diff` output; the no-op is also seen in the agent's own test output (step 25). Hidden-test pass/fail per test is unknown: `tasks.jsonl` has no
  FAIL_TO_PASS list, and the verifier runs whole files.
- **Compaction detection** is a drop of more than 2,000 prompt tokens between consecutive calls (15 events in 16 runs, prompt before the drop 14,341-15,824).
  The cause of repeated calls after it (lost tool results) is inferred from the behaviour and from the forum claim in `notes/landscape-2026-10-03.md`; the
  summary text itself is not in the traces.
- **Resolved-versus-unresolved contrasts are confounded** by task difficulty and run length (long runs compact more, re-read more, generate more
  long thoughts). They locate where the time went; they do not show the behaviours cause the failures.
- **Chars-per-token for the overflow estimate** (3.61) is measured from the same traces but is an average, and I did not compute its spread. The margins over
  the wall (~430 tokens for fastapi_14306, ~980 for rich_4006) may be inside that error for fastapi_14306; the vLLM error ("at least 16,385") is what
  confirms the overflow in both. The out-8k headroom (7k+) is far outside it.
- **Prevalence on the scorer is unknown.** The scored tasks come from private repositories; fraction class I there, and whether those
  repositories have docs trees that flood `grep -r`, is not measured. The interventions are written without reference to rich or fastapi
  on purpose; the evidence for them is still from these two repositories.

## 7. Suggested next steps (not run)

1. Second baseline on split v2 (A/A flip count on the new split) before any arm comparison.
2. A single arm bundling interventions 1 and 2 (prompt text only; no sampling change), with the prediction recorded first: it can change the verdict of
   at most rich_4006, fastapi_14986, fastapi_15589 and rich_4070 among the 9, not the class-I five.
3. Log whether `edit_file` used a fallback strategy and flag backslash-containing edits (harness/instrumentation, not the bundle).
