"""What this machine can run, and what is missing: `./so101 doctor`.

Checks, without moving anything or opening a camera:
  - Python and the packages for each part (twin, real arms, `locate`'s SAM outlines, tests);
  - the station folder in use, and what stops it from running the real arms;
  - each arm's serial port (that the device exists; nothing is opened);
  - the agent apps on the PATH (any of them can drive the bench).

Ends with one line per mode: twin, real arms. `--json` prints the same as data.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

PACKAGES = (   # module, pip name, what it is for, needed for
    ("numpy", "numpy", "maths", "twin"),
    ("cv2", "opencv-python-headless", "pictures", "twin"),
    ("mujoco", "mujoco", "the twin's physics", "twin"),
    ("lerobot", "-r requirements-real.txt", "the real arms' motor bus", "real"),
    ("serial", "-r requirements-real.txt", "the arms' serial ports (LeRobot's SO-101 motor support)", "real"),
    ("sam2", "-r requirements-locate.txt", "sharper outlines in `locate` (else GrabCut, which merges things that touch)", None),
    ("pytest", "pytest", "the tests", None),
)
AGENT_APPS = ("codex", "claude", "gemini", "cursor-agent")


def _version(module):
    try:
        found = importlib.import_module(module)
    except Exception as error:  # noqa: BLE001 - an import that fails is what we report
        return None, f"{type(error).__name__}: {error}"
    return getattr(found, "__version__", "installed"), None


def _sam_checkpoint():
    try:
        from huggingface_hub import hf_hub_download
        from perception.locate import SAM_CHECKPOINT
        return bool(hf_hub_download(*SAM_CHECKPOINT, local_files_only=True))
    except Exception:  # noqa: BLE001
        return False


def check():
    report = dict(python=sys.version.split()[0], packages={}, station={}, ports={}, agent_apps={}, ready={})
    if sys.version_info < (3, 11):
        report["python_problem"] = "Python 3.11 or newer is needed (3.12 is tested)."
    for module, pip_name, purpose, needed_for in PACKAGES:
        version, error = _version(module)
        report["packages"][module] = dict(version=version, purpose=purpose, needed_for=needed_for,
                                          install=None if version else f"pip install {pip_name}",
                                          error=error if not version else None)
    if report["packages"]["sam2"]["version"]:
        report["sam_checkpoint"] = _sam_checkpoint()

    from world import station as stations
    try:
        here = stations.current()
    except stations.StationError as error:
        report["station"] = dict(error=str(error))
        here = None
    if here is not None:
        report["station"] = dict(folder=str(here.folder), name=here.name, example=Path(here.folder).resolve() == stations.EXAMPLE.resolve(),
                                 arms=list(here.hands), cameras={n: c.device for n, c in here.cameras.items()},
                                 problems_for_real_arms=here.problems(real=True))
        for arm in here.arms.values():
            report["ports"][arm.name] = dict(port=arm.port, exists=os.path.exists(arm.port))
    for app in AGENT_APPS:
        report["agent_apps"][app] = shutil.which(app)

    twin_missing = [m for m, p in report["packages"].items() if p["needed_for"] == "twin" and not p["version"]]
    twin_why = [f"install {', '.join(twin_missing)} (pip install -r requirements.txt)"] if twin_missing else []
    if here is None:
        twin_why.append(report["station"]["error"])
    elif len(here.hands) != 2:
        twin_why.append("the twin is built for two arms so far; a one-arm twin is planned")
    report["ready"]["twin"] = dict(ok=not twin_why and "python_problem" not in report, why=twin_why)

    real_why = []
    if not report["packages"]["lerobot"]["version"]:
        real_why.append("install LeRobot (pip install -r requirements-real.txt)")
    elif not report["packages"]["serial"]["version"]:
        real_why.append("LeRobot is installed without its SO-101 motor support (pip install -r requirements-real.txt "
                        "adds it)")
    if here is not None:
        if report["station"]["example"]:
            real_why.append("no station of your own yet: copy stations/example-bimanual-rack to station/ "
                            "and fill in your ports (see stations/README.md)")
        real_why += here.problems(real=True)
        real_why += [f"the {hand} arm's port {p['port']} is not connected" for hand, p in report["ports"].items()
                     if not p["exists"] and "XXXX" not in p["port"]]
    report["ready"]["real_arms"] = dict(ok=not real_why, why=list(dict.fromkeys(real_why)))
    # Before the station is measured, hello can still dance the arms one at a time: LeRobot, the ports and ids.
    dance_why = [w for w in real_why if w.startswith(("install LeRobot", "LeRobot is installed"))]
    if here is not None:
        if report["station"]["example"]:
            dance_why.append("no station of your own yet: copy stations/example-bimanual-rack to station/")
        dance_why += here.motor_problems()
        dance_why += [w for w in real_why if w.endswith("is not connected")]
    report["ready"]["dance"] = dict(ok=not dance_why, why=list(dict.fromkeys(dance_why)))
    return report


def show(report):
    yes, no = "ok ", "-- "
    print(f"Python {report['python']}" + (f"  ({report['python_problem']})" if "python_problem" in report else ""))
    print("\nPackages")
    for module, p in report["packages"].items():
        mark = yes if p["version"] else no
        detail = p["version"] if p["version"] else f"missing: {p['install']}"
        print(f"  {mark}{module:<9} {detail:<46} {p['purpose']}")
    if "sam_checkpoint" in report and not report["sam_checkpoint"]:
        print("     The SAM 2.1 checkpoint is not downloaded yet. Get it once (about 180 MB):\n"
              "     .venv/bin/python -c \"from huggingface_hub import hf_hub_download as d; "
              "d('facebook/sam2.1-hiera-small', 'sam2.1_hiera_small.pt')\"")
    s = report["station"]
    print("\nStation")
    if "error" in s:
        print(f"  {no}{s['error']}")
    else:
        print(f"  folder   {s['folder']}" + ("  (the example; the twin uses it)" if s["example"] else ""))
        print(f"  arms     {', '.join(s['arms'])}")
        print(f"  cameras  " + ", ".join(f"{n} = device {d}" for n, d in s["cameras"].items()))
        for hand, p in report["ports"].items():
            print(f"  {yes if p['exists'] else no}{hand} arm port {p['port']}" + ("" if p["exists"] else " (not found)"))
    print("\nAgent apps on the PATH (any one can drive the bench)")
    found = {app: path for app, path in report["agent_apps"].items() if path}
    print("  " + (", ".join(found) if found else "none found: install Codex, Claude Code, Gemini CLI or another agent app"))
    print("\nReady for")
    ready = report["ready"]
    rows = [("twin", "the twin (./so101 --twin ...)"), ("real_arms", "the real arms (./so101 ...)")]
    if not ready["real_arms"]["ok"]:
        rows.append(("dance", "the arms' first dance, one at a time (./so101 hello), before the station is measured"))
    for mode, label in rows:
        r = ready[mode]
        print(f"  {yes if r['ok'] else no}{label}")
        for why in r["why"]:
            print(f"       - {why}")
    if ready["real_arms"]["ok"]:
        print("\nNext: ./so101 hello   both arms dance and draw a heart (it asks you first)")
    elif ready["dance"]["ok"]:
        print("\nNext: ./so101 hello   each arm dances in turn (it asks you first). Then measure the station "
              "(docs/SETUP.md)")
    elif ready["twin"]["ok"]:
        print("\nNext: ./so101 hello --twin   the twin's arms dance and draw a heart, so you can see everything works")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    report = check()
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        show(report)
    return report


if __name__ == "__main__":
    main()
