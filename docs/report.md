# Findings report: UK construction regulations assistant

*Status as of 6 December 2026, `main` at commit `174357a`.*

## Summary

The assistant answers construction safety and building-regulations questions from three official documents, and cites the passage behind each claim. We now measure both halves of the system: whether it finds the right passages, and whether its answers state the right facts without making things up.

- **It finds the right material.** On 20 test questions with known answers, 92.5% of the expected source passages are in the five passages we retrieve.
- **It does not invent or contradict.** No answer contradicted its sources, and 88% of cited claims are fully backed by the passage they cite.
- **It knows when to say no.** All 5 questions outside the documents' scope (US OSHA rules, the 1966 World Cup and others) were refused, and no answerable question was refused.
- **It is not yet complete.** Answers state 45 of the 61 facts an expert would expect (74%), and 11 of 20 answers are fully correct. The gap is now mostly the model leaving out facts it was given, not missing documents.

**Recommendation:** the assistant is fit as a cited research aid for people who check the source, not as a sole authority. Over the next round we should improve completeness with the experiments in [Next steps](#next-steps), each checked against the quality gates already built into the evaluation scripts.

## What we built

A user asks a question in plain English. The system:

1. **Searches** the three documents, combining keyword search (good for exact figures and clause numbers) with meaning-based search (good for paraphrase, such as "110 V tools" and "reduced low voltage").
2. **Picks five passages,** at most three from any one document, so one large document cannot crowd out the others.
3. **Widens each passage** to the paragraphs either side when they are in the same section, because the key figure often sits one paragraph away from the best match.
4. **Writes an answer** with an open model (`gpt-oss-20b`, via Groq). The model sees only those passages, must mark each claim `[n]`, and must say so when the passages do not cover the question. The source list is built from the passages themselves, so document names cannot be invented.

| Document | Role |
|---|---|
| The Merged Approved Documents (Oct 2024) | Building regulations guidance, cited by clause |
| HSG141, Electrical safety on construction sites | HSE guidance, cited by paragraph |
| HSG150, Health and safety in construction (2006) | HSE guidance, cited by paragraph |

The live demo is at [priscilla-buildregs-assistant.streamlit.app](https://priscilla-buildregs-assistant.streamlit.app/).

## How we measured it

- **Test set:** 25 questions written like site questions. Twenty have known answers: the expected passage, plus 61 required facts. Five are deliberately out of scope.
- **Retrieval score (recall@5):** the share of expected passages found in the five retrieved.
- **Answer score:** a second AI model from a different family (Qwen) acts as the judge. For each required fact, it checks whether the answer states it and whether the passages contained it. That tells us whether a miss is a search problem or a writing problem. It also grades each cited sentence against its passage, and checks refusals.
- **Checking the judge:** we sampled 103 of the judge's verdicts and labelled them independently. The labels were made by Claude acting as a domain expert, restricted to the three source documents, not by a person. We then measured agreement with Cohen's kappa, where 1.0 is perfect agreement and 0 is chance.

## Findings

### 1. Search is strong, and widening passages fixed most search failures

| | Before widening | Now |
|---|---|---|
| Expected passages found (recall@5) | 0.925 | 0.925 |
| Required facts missing because they were never retrieved | 20 | 7 |
| Required facts stated | 38/61 | **45/61** |
| Answerable questions wrongly refused | 1 (scaffold guard rails) | **0** |

The search found the right section, but often the wrong paragraph within it. For the scaffold guard-rail question, for example, it found paragraphs 150–151 while the rail heights were in paragraph 149. Including neighbouring paragraphs cut retrieval-caused misses by almost two-thirds at no cost to recall.

Two other designs were tested and rejected. Searching each document separately and interleaving the results lowered recall from 0.80 to 0.75. Retrieving ten passages instead of five added no full hits, and it filled prompts with weakly related material.

### 2. The remaining gap is mostly the model leaving facts out

Of the 16 required facts still missed, **9 were in the passages the model was given**. Typical cases:

- **Scaffold guard rails:** the answer gives the 950 mm main rail, but omits the 470 mm maximum gap and toe boards that were in the same passage.
- **First aid:** the staffing ratios for appointed persons are missing.
- **Smoke alarms:** the standby battery requirement is missing.

The other **7 misses are search failures**, concentrated in two questions:

- **Q20** asks about two topics at once: scaffold falls and stair guarding in houses. The search satisfies one topic and never reaches the other (0 of 4 facts).
- **Q19** asks about fire on a live site and alarms in the finished house. The Approved Document B facts are not retrieved.
- **Q7:** the guidance that cable locators must be used by trained people is not retrieved.

### 3. Answers are grounded, but one serious error slipped past the judge

- **No contradictions:** the judge found no answer that contradicted its sources.
- **Faithfulness is 0.883:** 83 of 94 cited claims are fully supported, 9 are partly supported and 2 are unsupported.
- **Uncited claims:** 9 claims had no `[n]` marker, though every answer cites at least once.

**The exception is Q10 (generators).** The answer says a generator in a confined space needs ventilation and air testing, but HSG141 says not to use generators in enclosed spaces at all. The judge marked it as correct; our independent labels marked it as a contradiction. The underlying cause is a garbled passage: HSG141 paragraphs 82–87 were extracted with two page columns interleaved, which confused both models.

### 4. The judge is trustworthy for facts and refusals, less so for sentence grades

| Judge check | Agreement with independent labels | Kappa |
|---|---|---|
| Was the question correctly refused? | 25/25 | 1.00 |
| Does the answer state the fact? | 38/40 | 0.90 |
| Was the fact in the passages? | 38/40 | 0.86 |
| How well does each sentence match its passage? | 29/38 | 0.67 |

Re-estimated from the independent labels, the judge is slightly generous. Faithfulness is closer to 0.86 than 0.883, and facts stated is somewhat lower. The headline numbers are best read as upper bounds.

### 5. A stricter answer prompt helped completeness but hurt grounding, so it is parked

We tested a rewritten instruction set that asks the model to give every figure and condition, answer each part of the question, state prohibitions plainly and refuse cleanly. It was compared on the 22 questions both runs completed:

| | Current prompt | Stricter prompt |
|---|---|---|
| Required facts stated | 40/53 | **42/53** |
| Fully correct answers | 10 | **13** |
| Facts in the passages but omitted | 8 | **6** |
| Faithfulness | **0.884** | 0.845 |
| Partly supported claims | **8** | 16 |
| Uncited claims | **4** | 9 |
| Empty answers | **0** | 2 |

It fixed the Q10 prohibition error, but it bundled several requirements per bullet, which loosened citations. It also left two answers empty, because the model spent its whole token allowance reasoning. It is kept on the `prompt-rework` branch, with its results in `eval/experiments/`, for the rework below.

### 6. Operational issues found and fixed

- **Request size limit.** On Groq's free tier a request is rejected when its prompt plus the answer allowance exceeds 8,000 tokens. The longer, widened passages made some requests too large. The answer allowance now shrinks to fit each request. This was also a live issue in the demo app, and it is fixed on `main`.
- **Empty answers.** These happen when the model's reasoning uses up its token allowance. The allowance was raised to 4,096 tokens, and empty answers are now recorded as errors rather than scored as blank answers.
- **Daily limit.** The free tier's daily token limit allows about one full test run a day, so interrupted runs can now be resumed (`--resume`).

## Limitations and risks

- **Small test set.** With 61 required facts, one fact moves the score by 1.6 points, and the judge varies slightly between runs. Differences of one or two facts are noise.
- **Labels are not from a human expert.** The judge was checked against Claude's labels, not a chartered professional's. A person should review a sample before any external claims are made.
- **Out-of-date sources.** HSG150 (2006) describes HSE notification rules that changed under CDM 2015, and the electrical standard cited in Approved Document P has been superseded. The assistant faithfully reports what the documents say, which may not be current law.
- **One garbled passage.** HSG141 paragraphs 82–87 are known to be misread. Re-processing the documents was deliberately deferred, because a re-chunk risks breaking passages that currently work.
- **Free-tier capacity.** About one full evaluation run a day limits how fast we can iterate.

## Next steps

Each experiment is checked against the existing quality gates before adoption. The command `judge_answers.py --baseline eval/judgments.json` fails a run if:

- required facts stated fall below 45/61
- any fact is contradicted
- any out-of-scope question is not refused
- any answerable question is refused

It also warns if faithfulness drops by more than 0.05. For retrieval changes, recall@5 must stay at or above 0.925 (`run_eval.py`).

### Experiment 1: rework the stricter prompt (highest value)

- **Hypothesis:** most of the completeness gain came from the rules on "answer every part", "state prohibitions" and "refuse cleanly". The grounding loss came from "one requirement per bullet".
- **Change:** on `prompt-rework`, keep the first three rules and drop the bullet rule.
- **Measure:** one full answer and judge run against the baseline.
- **Adopt if:** the hard gates pass, required facts stated reach at least 48/61, faithfulness stays at or above 0.86, uncited claims are 9 or fewer, there are no empty answers, and Q10 no longer misstates the generator rule.
- **Cost:** one day's free-tier budget.

### Experiment 2: lower the model's reasoning effort

- **Hypothesis:** `gpt-oss` spends most of its token allowance on hidden reasoning. A "low" or "medium" reasoning setting would remove empty answers and leave more room in each request, without losing facts.
- **Change:** add a `generation.reasoning_effort` setting and run it once at "low" and once at "medium", with the prompt from Experiment 1.
- **Adopt if:** there are no empty answers and the quality gates pass. It is a bonus if the request-size limit stops binding.
- **Cost:** two runs, so two days.

### Experiment 3: split two-part questions before searching

- **Hypothesis:** Q19 and Q20 fail because one search query cannot serve two topics.
- **Change:** split a question into sub-questions, search for each, and merge the passages under the same five-passage and per-document limits. A simple rule-based split on "and how…" or "and what…" comes first, and a model-based split only if that is not enough.
- **Measure:** `run_eval.py` first, which is free and quick, then one answer run.
- **Adopt if:** recall@5 stays at or above 0.925, Q20's retrieval misses go from 4 to 2 or fewer, and no other question loses a fact.

### Experiment 4: diagnose the cable-locator miss (Q7)

- **Change:** check where the relevant HSG141 paragraph ranks, and test a wider neighbour window with `run_eval.py --neighbour-window 2`. This needs no model calls.
- **Adopt if:** recall@5 does not drop and passages stay inside the request-size limit.

### Experiment 5: strengthen the evaluation

- **Run the judge three times** on the same answers to measure its own variation, and set the noise band for future comparisons.
- **Add a check** that catches dropped or reversed prohibitions ("do not", "must not") in the judge prompt, using Q10 as the test case.
- **Grow the test set** from 20 to about 40 answerable questions. Favour multi-part and prohibition questions, which are the weak spots.
- **Have a qualified person** review a sample of the labelled verdicts, to confirm or correct the Claude-made labels.

### Decisions needed from stakeholders

1. **Garbled passage:** do we accept the risk of a targeted re-processing fix for HSG141 paragraphs 82–87, or leave it until a wider re-processing pass?
2. **Out-of-date sources:** do we show a "check current regulations" notice in the app, or add current CDM 2015 material to the documents?
3. **Capacity:** do we move to a paid Groq tier? That removes the one-run-a-day limit and the request-size workaround.

## Where the evidence lives

| What | File |
|---|---|
| Test questions and expected answers | `eval/eval_set.json` |
| Retrieval baseline | `eval/results-k5-max-per-source.json` |
| Baseline answers and judge verdicts | `eval/answers.json`, `eval/judgments.json` |
| Independent labels for the judge check | `eval/hand_labels.csv` (analysed by `scripts/analyse_labels.py`) |
| Stricter-prompt experiment | `prompt-rework` branch, `eval/experiments/prompt-v2-*.json` |
| Design details | [architecture.md](architecture.md) |
