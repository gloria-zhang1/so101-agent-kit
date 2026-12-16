---
name: so101-diagnose-run
description: Work out why an SO-101 run or trial failed, classify the failure, fix it in the right layer, and add the case to the evaluation set. Use after a failed task on the arms or the twin, or when the person asks "why did that fail?".
---

# Diagnose a failed run

1. **Gather the evidence.** A bench run folder (`runs/real/<time>-...-run/`) has `log.json` (every call, its result and reason code) and the photos. A trial folder (`runs/trials/<id>/`) adds `events.jsonl` (every bench command), the agent's transcript, `final.md` and the grades. Look at the photos yourself. Don't trust the log alone.
2. **Find the first thing that went wrong**, not the last error. Often a later failure follows from an earlier `ok` that wasn't true (a hold that slipped, a box bumped aside).
3. **Classify it** (the builder contract in `AGENTS.md`):
   - **missing capability**: no tool could have done it (a thin pouch, a pivot);
   - **faulty skill**: a skill claimed `ok` wrongly, or failed where it should succeed;
   - **perception error**: `locate`, `changes` or the grip check gave a wrong answer;
   - **planning error**: the model had what it needed and chose badly;
   - **safety stop**: a limit or keep-out stopped it, rightly or not.
4. **Fix it in its layer.** A planning error is fixed by better information or more options for the model (a clearer reason, a query it can make), never by scripting the answer. A faulty skill gets a twin test that reproduces the failure before the fix (see the `so101-add-robot-skill` skill). A safety stop that looks wrong goes to the person who owns the arms: don't change safety values yourself.
5. **Add the case to the evaluation set** (`eval/tasks.py`, `eval/real_tasks.py`, or a scene in `eval/real_scenes/`) and re-run the evaluation, not only the unit tests.
6. **Report** in plain words: what failed, which class, the fix, and the stage the run reached.
