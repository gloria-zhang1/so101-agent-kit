"""Box-constrained damped least squares for small arm Jacobians.

Moved unchanged from live_sim.py so skills, IK and the live simulator share
one solver. live_sim re-exports both names for existing callers.
"""

import numpy as np


def consistent_bounds(lower, upper):
    """Collapse roundoff-sized inversions, reject genuinely empty intervals."""
    inverted = lower > upper
    if not np.any(inverted):
        return lower, upper
    if np.any(lower-upper > 1e-10):
        raise RuntimeError("No joint increment satisfies the range, speed and reference-lead bounds.")
    lower, upper = lower.copy(), upper.copy()
    midpoint = (lower[inverted]+upper[inverted])*.5
    lower[inverted] = upper[inverted] = midpoint
    return lower, upper


def bounded_dls(jac, velocity, lower, upper, damping=.012):
    """Tiny box-constrained damped least squares, with at most five variables.

    A joint at its bound stays in the solve: the remaining joints compensate
    for the velocity it cannot supply. Active-set steps only solve small dense
    linear systems. No nonlinear optimizer or trajectory search is involved.
    """
    lower, upper = consistent_bounds(lower, upper)
    count = jac.shape[1]
    if not count:
        return np.empty(0)
    hessian = jac.T @ jac + damping**2 * np.eye(count)
    target = jac.T @ velocity
    unconstrained = np.linalg.solve(hessian, target)
    if np.all(unconstrained >= lower) and np.all(unconstrained <= upper):
        return unconstrained
    value = np.clip(unconstrained, lower, upper)
    active = np.where(unconstrained < lower, -1, np.where(unconstrained > upper, 1, 0))
    fixed = upper-lower <= 1e-12
    active[fixed] = 2
    value[fixed] = lower[fixed]
    for _ in range(64):
        free = np.flatnonzero(active == 0)
        bound = np.flatnonzero(active != 0)
        candidate = value.copy()
        if len(free):
            candidate[free] = np.linalg.solve(
                hessian[np.ix_(free, free)],
                target[free] - hessian[np.ix_(free, bound)] @ value[bound])
            direction = candidate-value
            violated = np.flatnonzero((candidate < lower-1e-12) | (candidate > upper+1e-12))
            if len(violated):
                edge = np.where(direction[violated] > 0, upper[violated], lower[violated])
                fractions = (edge-value[violated])/direction[violated]
                first = int(np.argmin(fractions))
                index = violated[first]
                value += float(np.clip(fractions[first], 0, 1))*direction
                active[index] = 1 if direction[index] > 0 else -1
                value[index] = upper[index] if active[index] == 1 else lower[index]
                continue
            value = np.clip(candidate, lower, upper)
        gradient = hessian @ value-target
        # At a lower bound the gradient must be nonnegative; at an upper
        # bound it must be nonpositive. Release a wrongly held joint.
        violation = np.where(active == -1, -gradient, np.where(active == 1, gradient, 0.))
        release = int(np.argmax(violation))
        if violation[release] <= 1e-10:
            return value
        active[release] = 0
    raise RuntimeError("Bounded joint-velocity solve did not converge.")
