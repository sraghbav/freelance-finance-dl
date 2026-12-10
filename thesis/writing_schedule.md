# Thesis writing schedule: from scratch, 1 hour a day (made Wed 2026-12-09)

**The plan:** write the whole thesis yourself, from a blank page, starting **Sun 12/13**. Every session is **one hour and no more**. Saturdays are rest days, and 12/24, 12/25, 12/31 and 1/1 are off. That gives 51 one-hour sessions plus 4 buffer days, finishing with **full draft v2 to your advisor on Thu 2/18**. Chapters go to your advisor one at a time as they are finished (see the table below), so she can review at a slower pace.

**Pace assumed:** about 350 finished words per hour. Aim for about 14,000 words, with the tables carrying most of the numbers.

| Chapter | Your target |
|---|---|
| Methods | ~4,000 |
| Results (+ tables) | ~4,500 |
| Discussion | ~2,000 |
| Background | ~1,500 |
| Introduction | ~1,200 |
| Conclusion | ~500 |
| Abstract | ~300 |

---

## How each session works

- **Where to write:** new files in `thesis/mine/` (`03_methods.md`, `04_results.md`, and so on). The AI-drafted chapters were deleted on 12/9; the facts come from the results files (`docs/sweeps/`, `docs/context_models.md`, `docs/figures/`) and the README.
- **Outline sessions** (one before each big chapter): you and Claude make a short fact sheet in `thesis/mine/notes/` for that chapter, with the key numbers, tables, figures and the point of each section. You write from your fact sheet.
- **Stop at 60 minutes**, even mid-sentence. Before you stop, write one line at the bottom of the file: `NEXT: ...`. That's how you start the next day without warming up.
- **Check-in:** after a writing session (or the next day), you can paste it to Claude: *"Check today's 3.2."* Claude checks numbers against `docs/sweeps/`, flags unclear or overclaimed sentences, and won't rewrite your prose. This doesn't count toward your hour.
- **Stuck on what something means?** Ask *"Explain 3.6"* or *"Quiz me on the injection"* before your hour starts.

---

## Before Sunday (10 minutes, not a writing session)
- [ ] Send the advisor email (question shift, coding done, chapters coming one at a time)

## Chapters to your advisor, one at a time
| Send on | What |
|---|---|
| Mon 1/4 | Methods (done 12/29; sent after the holidays) |
| Tue 1/19 | Results |
| Thu 1/28 | Discussion |
| Fri 2/12 | Background, Introduction, Conclusion, Abstract |
| Thu 2/18 | Full assembled draft (for reference; she has already seen every part) |

## Methods (Sun 12/13 to Wed 12/30)
- [ ] **Sun 12/13.** Methods outline session with Claude: fact sheet for Ch. 3
- [ ] **Mon 12/14.** 3.1 Dataset (what BudgetWise is, rows, users, rupees)
- [ ] **Tue 12/15.** 3.1 Data quality (parsing loss, duplicates, corrupt amounts)
- [ ] **Wed 12/16.** 3.2 Sequences and features (windows, log-ratio, variability-aware)
- [ ] **Thu 12/17.** 3.3 to 3.5 Model, user-level split, threshold
- [ ] **Fri 12/18.** 3.6 Anomaly evaluation (injection, recall, cross-validation, rules)
- *Sat 12/19 rest*
- [ ] **Sun 12/20.** 3.7 Explanation layer (facts, template, local LLM, grounding check)
- [ ] **Mon 12/21.** 3.8 Explanation evaluation + 3.9 Tax note
- [ ] **Tue 12/22.** 3.10 Software + 3.11 Berka
- [ ] **Wed 12/23.** 3.12 Simulation study
- *Thu 12/24 to Sat 12/26 off*
- [ ] **Sun 12/27.** 3.13 Context models, part 1 (what forecast and masked models are)
- [ ] **Mon 12/28.** 3.13 Context models, part 2 (timing anomalies, how they're scored)
- [ ] **Tue 12/29.** Methods read-through + Claude number check; fix what it finds
- [ ] **Wed 12/30.** *Buffer:* catch up, or rest if on track
- *Thu 12/31 to Sat 1/2 off*

## Results (Sun 1/3 to Wed 1/20)
- [ ] **Sun 1/3.** Results outline session: pick the tables and figures, and write the one-line point of each section
- [ ] **Mon 1/4.** 4.1 Four problems in the course-project pipeline. **Also email Methods to your advisor** (outside the hour)
- [ ] **Tue 1/5.** 4.2 Old detector re-evaluated + start 4.3
- [ ] **Wed 1/6.** 4.3 BudgetWise cross-validation vs one-line rules
- [ ] **Thu 1/7.** 4.4 Expenses vs income
- [ ] **Fri 1/8.** 4.5 What the data look like (no per-user/time structure)
- *Sat 1/9 rest*
- [ ] **Sun 1/10.** 4.6 Berka, part 1 (structure, setup)
- [ ] **Mon 1/11.** 4.6 Berka, part 2 (detection results)
- [ ] **Tue 1/12.** 4.7 Simulation, part 1 (habit levels, overall results)
- [ ] **Wed 1/13.** 4.7 Simulation, part 2 (by anomaly type, by category)
- [ ] **Thu 1/14.** 4.8 Context models, part 1 (simulation: seasonal)
- [ ] **Fri 1/15.** 4.8 Context models, part 2 (Berka income)
- *Sat 1/16 rest*
- [ ] **Sun 1/17.** 4.8 Context models, part 3 (timing anomalies, hybrid, what nothing finds)
- [ ] **Mon 1/18.** 4.9 to 4.10 Explanation evaluation + how far the judge can be trusted
- [ ] **Tue 1/19.** 4.11 + Results number check with Claude → **send Results to your advisor**
- [ ] **Wed 1/20.** *Buffer*

## Discussion (Thu 1/21 to Thu 1/28)
- [ ] **Thu 1/21.** Discussion outline session: your 3 to 4 main takeaways in your own words
- [ ] **Fri 1/22.** 5.1 What the results show, part 1 (scaling matters more than the model)
- *Sat 1/23 rest*
- [ ] **Sun 1/24.** 5.1 part 2 (when a deep model does help: context-dependent anomalies)
- [ ] **Mon 1/25.** 5.2 Grounding check + 5.3 Template vs LLM
- [ ] **Tue 1/26.** 5.4 Limitations
- [ ] **Wed 1/27.** 5.5 Ethics + 5.6 Future work
- [ ] **Thu 1/28.** *Buffer* (or start applying advisor comments). **Send Discussion to your advisor**

## Background (Fri 1/29 to Thu 2/4)
- [ ] **Fri 1/29.** Find your own sources for 2.1 to 2.3 (library databases, Google Scholar); start reading the 2.1 ones. Claude can explain a paper or confirm a citation is real, but you choose them
- *Sat 1/30 rest*
- [ ] **Sun 1/31.** Read the 2.2 and 2.3 sources (skim and take notes; don't read cover to cover)
- [ ] **Mon 2/1.** 2.1 Autoencoders for anomaly detection
- [ ] **Tue 2/2.** 2.2 Evaluating detectors without labels / simple baselines
- [ ] **Wed 2/3.** 2.3 Faithfulness and grounding in generated text
- [ ] **Thu 2/4.** 2.4 Small open models + 2.5 Freelancer finances and tax

## Introduction, Conclusion, Abstract (Fri 2/5 to Fri 2/12)
- [ ] **Fri 2/5.** 1.1 Motivation + 1.2 Research questions
- *Sat 2/6 rest*
- [ ] **Sun 2/7.** 1.3 What counts as unusual + 1.4 Approach
- [ ] **Mon 2/8.** 1.5 Findings and contributions + 1.6 Scope + 1.7 Outline
- [ ] **Tue 2/9.** Conclusion
- [ ] **Wed 2/10.** Abstract (written last) + **Appendix A**: say honestly that you wrote the text yourself, that Claude wrote most of the code and checked your numbers, and that an earlier AI-drafted version was discarded
- [ ] **Thu 2/11.** Appendices B to D (reproducibility, table locations, glossary)
- [ ] **Fri 2/12.** *Buffer*. **Send Background, Introduction, Conclusion and Abstract to your advisor**

## Assembly and send (Sun 2/14 to Thu 2/18)
- [ ] **Sun 2/14.** Full check with Claude: every number, section/table/figure reference, overclaims
- [ ] **Mon 2/15.** Claude builds the Word file from `thesis/mine/`; you fix the title page, acknowledgments, table of contents and lists of figures/tables
- [ ] **Tue 2/16.** Read Ch. 1 to 3 out loud; fix anything that sounds wrong
- [ ] **Wed 2/17.** Read Ch. 4 to 6 out loud; fix anything that sounds wrong
- [ ] **Thu 2/18.** **Send full draft v2 to your advisor** (+ second reader if they want it)

## After 2/18 (still 1 hour a day)
- **2/19 to 3/5, while the advisor reads:** references in one consistent style, figure and table captions, confirm the defense date and CHC deadlines (the reviewer needs the draft at least 10 days before the defense).
- **3/7 to spring break:** revise from feedback, one comment group per session.
- **Spring term:** code walkthrough + quizzes with Claude (you must be able to explain every module), slides + speaker notes (20 to 30 min), two practice talks, the defense, final corrections, Scholars' Bank.

---

## Rules for when things slip

- **Never more than an hour.** If a session runs short of its goal, the rest moves to the next session; don't make the hour longer.
- **A bad day still counts:** 15 minutes on that day's section is better than skipping, because the `NEXT:` line keeps you moving.
- **Behind by 1 session:** use the next buffer day (12/30, 1/20, 1/28, 2/12).
- **Behind by 2+ sessions:** tell Claude *"re-plan from today"*, and shorten in this order:
  1. 4.11 Course-project results (two sentences)
  2. Background (about 2 pages, 6 to 8 sources)
  3. 3.9 Tax note (one paragraph)
  4. The hybrid and double-charge parts of 4.8 (one paragraph)
  5. Appendices B and C (shorten)
- **Never cut:** the data audit (3.1 / 4.1), the evaluation method (3.6), the three dataset results (4.3 to 4.7), the context models (3.13 / 4.8), Limitations (5.4).

## Coming back to Claude

Start with something like: *"It's 12/14, outline's done, here's my 3.1"*, or *"I'm 3 sessions behind, re-plan."* Claude checks the date and this file, and helps with that day's session.
