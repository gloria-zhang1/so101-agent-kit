# SO-101 simulation assets

The MJCF, 18 STL meshes and Apache-2.0 license in `robotstudio_so101/` come from commit `0059d4335f8156206f63a35662313385f7ad6d74` of MuJoCo Menagerie. The model uses The Robot Studio's calibrated SO-101 follower convention. Its source includes link inertias, joint limits, collision shapes, servo gains and force limits. [Pinned model and attribution](https://github.com/google-deepmind/mujoco_menagerie/tree/0059d4335f8156206f63a35662313385f7ad6d74/robotstudio_so101) · [Bundled license](robotstudio_so101/LICENSE)

`scene.py` instantiates two copies sharing one set of meshes. It replaces the upstream camera mount with a side bracket and rolled sensor, then adds the base plate, tower, table and movable inspection card. The wrist cameras are fixed to their gripper links. MuJoCo renders the red disk and the black “K7” strokes as geometry on the same card. The overview camera records the workcell for the operator.

World coordinates use meters. Positive X points to the arms' right, positive Y points forward, and positive Z points up. The base centers are 0.21 m apart. The optical centers, 58° wrist field of view, tower geometry and table dimensions are virtual installation estimates. Actual station extrinsics, servo response under load and cable clearance require physical measurements.
