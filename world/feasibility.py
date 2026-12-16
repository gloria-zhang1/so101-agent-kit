"""Facts about one object and one goal, then a verdict that informs the planner.

assess(objects, target_id, goal, card, reach_map) checks what the robot's
self-model can say before anything moves: which hands can reach the object,
which can take it from above, whether it fits the jaw, which hands can reach
the goal region, which way each hand could push it, and what rests on it.
It then gives one verdict from VERDICTS with a one-sentence reason.

The facts come first because they are what the run-time model should reason
with. The verdict is a summary, not a decision: the planner still chooses the
hand, the strategy and the order of steps.

Goals (JSON-ready dicts):
  {"kind": "pick"}                                   take it off the table
  {"kind": "place", "region": Region}                put it inside a region
  {"kind": "place", "to_mm": [x, y]}                 put it at a point
  {"kind": "push", "to_mm": [x, y]} or with "region" slide it along the table
"""

import math

import numpy as np

from harness.contracts import HANDS, VERDICTS
from world.reach_map import ReachMap, other_hand


PUSH_DIRECTIONS = {"+x": (1., 0.), "-x": (-1., 0.), "+y": (0., 1.), "-y": (0., -1.)}
JAW_CLEARANCE_MM = 10.     # spare opening beyond the object's width
GRASP_DEPTH_MM = 15.       # fingertips this far below the top (at most half the height)
TIP_CLEARANCE_MM = 5.      # fingertips stay this far above the table
CARRY_CLEARANCE_MM = 10.   # object bottom this far above the table while placing
PUSH_STANDOFF_MM = 15.     # where a push starts, back from the object's face
PUSH_TRAVEL_MM = 50.       # the test push used for push_dirs_by_hand
PUSH_HEIGHT_MM = 15.       # fingertip height above the table while pushing (at most half the height)
HANDOVER_HEIGHTS_MM = (60., 120., 180.)
STACK_GAP_MM = 15.         # how close a bottom face must be to a top face to count as resting on it
SOURCE = "self-model (sim estimate); the planner decides"


def _goal(goal):
    goal = {"kind": "pick"} if goal is None else dict(goal)
    if goal.get("kind") not in ("pick", "place", "push"):
        raise ValueError("A goal kind is 'pick', 'place' or 'push'.")
    if goal["kind"] != "pick" and goal.get("region") is None and goal.get("to_mm") is None:
        raise ValueError(f"A {goal['kind']} goal needs a region or to_mm.")
    return goal


def _goal_xy(goal):
    if goal.get("region") is not None:
        return [float(v) for v in goal["region"]["center_mm"][:2]]
    return [float(v) for v in goal["to_mm"][:2]]


def _axes(obj):
    yaw = math.radians(obj.get("yaw_deg", 0.))
    return np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])


def _extent_along(obj, direction):
    """Half the object's footprint length along a unit direction on the table."""
    ax, ay = _axes(obj)
    sx, sy = obj["size_mm"][:2]
    return abs(direction @ ax)*sx/2 + abs(direction @ ay)*sy/2


def _footprints_overlap(a, b):
    """Separating-axis test for two yawed rectangles on the table."""
    ca, cb = np.array(a["center_mm"][:2], float), np.array(b["center_mm"][:2], float)
    for axis in (*_axes(a), *_axes(b)):
        if abs((cb-ca) @ axis) > _extent_along(a, axis) + _extent_along(b, axis):
            return False
    return True


def _rests_on(upper, lower):
    if upper.get("resting_on") is not None:
        return upper["resting_on"] == lower["id"]
    top = lower["center_mm"][2] + lower["size_mm"][2]/2
    bottom = upper["center_mm"][2] - upper["size_mm"][2]/2
    slack = STACK_GAP_MM + upper.get("uncertainty_mm", 0.) + lower.get("uncertainty_mm", 0.)
    return abs(bottom-top) <= slack and _footprints_overlap(upper, lower)


class _Geometry:
    """Heights and offsets shared by the checks, from the embodiment card."""

    def __init__(self, card, obj):
        hands = card["hands"]
        self.table = float(card["table_top_z_mm"])
        # A grasp from above can use only the usable opening, when the card gives one.
        self.jaw_open = min(hands[h]["jaw_gap_mm"].get("usable_from_above", hands[h]["jaw_gap_mm"]["open"])
                            for h in hands)
        self.jaw_closed = max(hands[h]["jaw_gap_mm"]["closed"] for h in hands)
        # Pointing down, the fingertips sit this far below the site.
        self.tip_below_site = max(hands[h]["site_to_fingertips"]["ready"]["forward_mm"] for h in hands)
        self.height = float(obj["size_mm"][2])
        self.center = [float(v) for v in obj["center_mm"]]
        self.bottom = self.center[2] - self.height/2
        self.top = self.center[2] + self.height/2
        tip = max(self.table+TIP_CLEARANCE_MM, self.top-min(GRASP_DEPTH_MM, self.height/2))
        self.grip_above_bottom = tip - self.bottom
        self.grasp_site = [self.center[0], self.center[1], tip+self.tip_below_site]
        push_tip = self.table + max(TIP_CLEARANCE_MM, min(PUSH_HEIGHT_MM, self.height/2))
        self.push_z = push_tip + self.tip_below_site

    def place_site(self, xy):
        return [xy[0], xy[1], self.table+CARRY_CLEARANCE_MM+self.grip_above_bottom+self.tip_below_site]


def _fits_jaw(obj, geometry):
    clearance = max(JAW_CLEARANCE_MM, 2*float(obj.get("uncertainty_mm", 0.)))
    fits = {axis: bool(geometry.jaw_closed < size and size+clearance <= geometry.jaw_open)
            for axis, size in zip("xyz", obj["size_mm"])}
    return dict(fits, open_mm=geometry.jaw_open, clearance_mm=clearance)


def _push_ends(obj, geometry, direction, travel):
    """Hand start and end points (mm) to push the object `travel` mm along `direction`."""
    d = np.asarray(direction, float)
    extent = _extent_along(obj, d)
    center = np.array(geometry.center[:2])
    start = center - d*(extent+PUSH_STANDOFF_MM)
    end = center + d*(travel-extent)
    return [*start.round(1).tolist(), geometry.push_z], [*end.round(1).tolist(), geometry.push_z]


def _push_approaches(name):
    return ("down", f"{name}-z", name)


def _can_push(reach_map, hand, start, end, name):
    """True when one approach reaches both ends of the push for this hand."""
    for approach in _push_approaches(name):
        if reach_map.can_reach(hand, start, approach)["ok"] and reach_map.can_reach(hand, end, approach)["ok"]:
            return True
    return False


def _handover(reach_map, a, b):
    """A point both hands reach, on the way from a to b, or None."""
    for height in HANDOVER_HEIGHTS_MM:
        for t in np.linspace(0, 1, 11):
            point = [a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), height]
            if len(reach_map.reachable_by(point)) == len(HANDS):
                return [round(float(v), 1) for v in point]
    return None


def _direction_toward(start_xy, goal_xy):
    delta = np.subtract(goal_xy, start_xy)
    if not np.any(delta):
        return None, 0.
    name = max(PUSH_DIRECTIONS, key=lambda n: np.dot(PUSH_DIRECTIONS[n], delta))
    return name, float(np.dot(PUSH_DIRECTIONS[name], delta))


def assess(objects, target_id, goal, card, reach_map: ReachMap):
    """Facts about target_id and goal, then one verdict with a reason. Informs; does not decide."""
    goal = _goal(goal)
    by_id = {o["id"]: o for o in objects}
    if target_id not in by_id:
        return dict(target_id=target_id, goal=goal, facts={}, verdict="not_doable",
                    reason=f"No perceived object has the id {target_id!r}; look again before planning.",
                    source=SOURCE)
    obj = by_id[target_id]
    geometry = _Geometry(card, obj)
    grasp_site = geometry.grasp_site
    fits = _fits_jaw(obj, geometry)
    fits_across = fits["x"] or fits["y"]
    reachable = reach_map.reachable_by(grasp_site)
    top_reach = reach_map.reachable_by(grasp_site, "down")
    top_grasp = [h for h in top_reach if fits_across]

    facts = dict(
        target=dict(id=target_id, center_mm=geometry.center, size_mm=list(obj["size_mm"]),
                    yaw_deg=obj.get("yaw_deg", 0.)),
        grasp_point_mm=[round(v, 1) for v in grasp_site],
        reachable_by=reachable,
        top_reach_by=top_reach,
        fits_jaw=fits,
        top_grasp_by=top_grasp,
    )
    place_hands = None
    if goal["kind"] == "place":
        place_site = geometry.place_site(_goal_xy(goal))
        place_hands = reach_map.reachable_by(place_site, "down")
        facts["place_point_mm"] = [round(v, 1) for v in place_site]
        if top_grasp and place_hands and not set(top_grasp) & set(place_hands):
            facts["handover_mm"] = _handover(reach_map, facts["grasp_point_mm"], facts["place_point_mm"])
    if goal["kind"] != "pick":
        facts["region_reachable_by"] = place_hands if place_hands is not None else \
            reach_map.reachable_by([*_goal_xy(goal), geometry.push_z])
    pushes = {}
    for hand in HANDS:
        pushes[hand] = [name for name, d in PUSH_DIRECTIONS.items()
                        if _can_push(reach_map, hand, *_push_ends(obj, geometry, d, PUSH_TRAVEL_MM), name)]
    facts["push_dirs_by_hand"] = pushes
    facts["push_test_mm"] = PUSH_TRAVEL_MM
    facts["blocked_by"] = sorted(o["id"] for o in objects if o["id"] != target_id and _rests_on(o, obj))

    verdict, reason = _verdict(goal, facts, obj, geometry, reach_map)
    if verdict not in VERDICTS:
        raise AssertionError(verdict)
    return dict(target_id=target_id, goal=goal, facts=facts, verdict=verdict, reason=reason, source=SOURCE)


def _pushes_that_help(facts, obj, geometry, reach_map, both=False):
    """(hand, direction) pairs whose test push leaves the object where a hand can take it from
    above (or, with both, where both hands can reach it)."""
    helpful = []
    for hand, names in facts["push_dirs_by_hand"].items():
        for name in names:
            shift = np.array(PUSH_DIRECTIONS[name])*PUSH_TRAVEL_MM
            moved = [geometry.grasp_site[0]+shift[0], geometry.grasp_site[1]+shift[1], geometry.grasp_site[2]]
            hands = reach_map.reachable_by(moved) if both else reach_map.reachable_by(moved, "down")
            if (len(hands) == len(HANDS)) if both else bool(hands):
                helpful.append((hand, name))
    return helpful


def _push_first(helpful, purpose):
    hand, name = helpful[0]
    return "needs_first_move", f"The {hand} hand can push it {name} by {PUSH_TRAVEL_MM:.0f} mm first, {purpose}."


def _verdict(goal, facts, obj, geometry, reach_map):
    blocked = facts["blocked_by"]
    if blocked:
        return "needs_first_move", f"{', '.join(blocked)} rests on it, so that has to be moved off first."
    kind = goal["kind"]
    grasp, reach, fits = facts["top_grasp_by"], facts["reachable_by"], facts["fits_jaw"]
    fits_across = fits["x"] or fits["y"]
    both_reach = len(reach) == len(HANDS)
    too_wide = (f"It is wider than the jaw opens ({fits['open_mm']:.0f} mm, less "
                f"{fits['clearance_mm']:.0f} mm clearance) both ways")

    if kind == "push":
        name, distance = _direction_toward(geometry.center[:2], _goal_xy(goal))
        if name is None:
            return "doable", "It is already at the goal point."
        start, end = _push_ends(obj, geometry, PUSH_DIRECTIONS[name], distance)
        whole = [h for h in HANDS if _can_push(reach_map, h, start, end, name)]
        if whole:
            return "doable", f"The {whole[0]} hand can push it {name} the {distance:.0f} mm to the goal."
        starts = [h for h in HANDS if any(reach_map.can_reach(h, start, a)["ok"] for a in _push_approaches(name))]
        ends = [h for h in HANDS if any(reach_map.can_reach(h, end, a)["ok"] for a in _push_approaches(name))]
        relay = [(a, b) for a in starts for b in ends if a != b]
        if relay:
            first, last = relay[0]
            return "two_hands", (f"The {first} hand can start the push {name} and the {last} hand can "
                                 f"finish it; no single hand covers all {distance:.0f} mm.")
        return "not_doable", f"Neither hand can reach both ends of a {distance:.0f} mm push {name}."

    if kind == "pick":
        if grasp:
            return "doable", f"The {grasp[0]} hand can take it from above."
        if not fits_across:
            if both_reach:
                return "two_hands", f"{too_wide}, but both hands can reach it to hold it between them."
            helpful = _pushes_that_help(facts, obj, geometry, reach_map, both=True)
            if helpful:
                return _push_first(helpful, "so both hands can reach it to hold it between them")
            return "not_doable", f"{too_wide}, and the two hands cannot both reach it."
        helpful = _pushes_that_help(facts, obj, geometry, reach_map)
        if helpful:
            return _push_first(helpful, "so a hand can take it from above")
        return "not_doable", "No hand can take it from above, and a short push does not bring it into reach."

    # place
    place = facts["region_reachable_by"]
    same = [h for h in grasp if h in place]
    if same:
        return "doable", f"The {same[0]} hand can take it from above and reach the goal."
    if not place:
        return "not_doable", "Neither hand can reach the goal from above."
    if grasp:
        if facts.get("handover_mm") is not None:
            return "two_hands", (f"The {grasp[0]} hand can take it and the {place[0]} hand can reach the "
                                 "goal; they can pass it between them on the way.")
        return "not_doable", "The hand that can take it cannot reach the goal, and the hands have no shared point between."
    if not fits_across:
        if both_reach and len(place) == len(HANDS):
            return "two_hands", f"{too_wide}, but both hands can reach it and the goal to carry it between them."
        return "not_doable", f"{too_wide}, and the two hands cannot both reach it and the goal."
    helpful = _pushes_that_help(facts, obj, geometry, reach_map)
    if helpful:
        return _push_first(helpful, "so a hand can take it from above")
    return "not_doable", "No hand can take it from above, and a short push does not bring it into reach."
