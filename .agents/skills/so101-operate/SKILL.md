---
name: so101-operate
description: Drive SO-101 robot arms, or their simulated twin, to do a task on the table ("put the tube in the box", "what's on the table?", "try it in the simulator"). Use whenever the person asks for something done with the arms or the twin in the so101-agent-kit repository.
---

# Operate the SO-101 station

You are the run-time model: you look, decide and act. The kit carries out your calls and reports what happened. Nobody has scripted the task for you.

1. **Read `docs/OPERATING.md` in full** before your first command. It lists every command, every skill and its arguments, the frames and units, and what is known about the gripper.
2. **Real arms or twin.** Run `./so101 doctor`. If it says the real arms are ready, work on them: don't run the task in the twin first. Use the twin (`./so101 --twin ...`) only when there are no real arms, they aren't ready, or the person asks for it.
3. **Real arms only:** in your first message, ask the person to confirm they are at the bench, the table holds only what the task needs, and nobody's hands are near the arms. One yes covers the session. Then start a recording: `./so101 record start`. It films the session and makes every picture come back in about a second. If it says no camera gave a picture, ask the person to run it in a terminal (your shell has no camera access).
4. **Look first:** `./so101 [--twin] look`, then open the pictures it saves. Describe the table. Choose the thing, the hand and the place, and say why.
5. **Find things:** `locate --box X0 Y0 X1 Y1` around a thing (from the grid picture) gives its position in mm, size and direction. `where --px U V --height-mm H` says which hand can reach a point.
6. **Act: one run per thing moved** with `run --calls '[...]'`, using the whole skill (`carry` moves a thing and checks each stage), and look at the photos after each run. When a call fails, its reason code says what went wrong and what to try. Change the plan; don't repeat the same call.
7. **Check the result:** move the arms clear or fold them, then `changes`. Make sure nothing else moved.
8. **Finish:** fold the arms (`./so101 [--twin] fold`), then `./so101 record stop` and give the person the video's path. Report the furthest stage reached (see and choose, approach, contact, object moved, grasp and carry, placed), what worked, what failed with reason codes, and which tool you wished you had. Keep your own claim separate from what the person sees.

**Keep the person's pace.** They are standing at the bench. Don't rehearse in the twin: when the real arms are ready, work on them from the start. Say one short line per batch. Read the guide once. A task that moves one thing should take a few minutes.

Don't edit code during a task. If a skill is missing or broken, say which and why, and carry on with what you have.
