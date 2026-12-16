# Example stations

Each folder here is a complete station description: `station.toml` (the hardware) and
`calibration.json` (the geometry). See `world/station.py` for the format.

To start, copy the example closest to your setup into `station/` at the top of the kit and put in
your own serial ports and camera indices ([docs/SETUP.md](../docs/SETUP.md)). Your `station/` folder is
never committed.

An example's `calibration.json` was measured on another station, so it is marked as an example: the
twin uses it, and the real arms refuse it until your own station is measured.

| Folder | Hardware |
| --- | --- |
| `example-bimanual-rack` | Two SO-101 follower arms on a rack about 285 mm apart, an overhead camera on a tower between them, and a wrist camera on each arm. The geometry was measured on the station this kit was built on. The serial ports are placeholders. |
