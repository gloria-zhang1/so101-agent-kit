"""Evaluation layer: sampled tasks, an independent truth reader, the stage ladder and a runner.

The actor (a policy or the run-time model) sees only the instruction, noisy
oracle perception and LiveSim's control surface. The grader reads MjData
directly through eval.truth and never shares state with the actor.
Scripted baselines live in eval.baselines; no other layer imports eval.
"""
