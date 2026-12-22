# UMI + VT01 in MuJoCo 4

This is a free-wrist simulation of the team's UMI gripper with two inline VT01 tips. It tests jaw control, contact observations and pick-and-place logic. There is no arm, robot driver, physical force calibration or optical tactile image generation. The gripper moves under six virtual wrist servos. The block is a free body held by friction.

## Run in a fresh Python 3.12 environment

Extract the entire folder, open a terminal in it and run

```sh
python -m pip install -r requirements.txt
python demo.py
python demo.py --weak
python demo.py --tip L20
python verify.py
```

The four verification runs also pass with mujoco-core==4.0.1. To inspect the models interactively, use a matching installation of the full mujoco package with MuJoCo Studio and open sim/L10.xml or sim/L20.xml. Leave the assets folder beside the XML. The XML loads at rest. The Python script drives the movement and writes results without opening a window.

## What the test shows

Both versions close on a 30 × 24 × 24 mm, 40 g block, attempt a 40 mm lift, traverse 80 mm and release. The nominal target is 27 mm. Contact prevents the jaws reaching that command. The weak target is 29.8 mm. Only this setpoint changes. The weak run fails to lift. This is a smoke test for contact and controller code. These simulated openings have no validated mapping to a physical motor.

The supplied verification reports check four jaw gaps, contact and taxel activation on both sides, two grip settings and both tip lengths. A placement needs over 30 mm lift, final horizontal error below 3 mm, block center within 1 mm of the resting height, no remaining pad force and no unexpected object contacts. The test covers this particular setup only. It gives no estimate of physical success rates or improvements from feedback.

## Interface for the team

- **Simulation** — Start with demo.load('L10'). Step at 1 ms. Use demo.command(data, gap_m, x_m, z_m) for an absolute neutral gap and world-frame x and z displacements from the start. Use mj_forward before reading an edited state. The named wrist servos accept three absolute translation coordinates and three ordered hinge targets in radians. The gripper actuator sets mean slide displacement. Joint equality couples the two slides.
- **Controller** — Read the actual separation between face_L and face_R. The unloaded reference gap in metres is 0.083444 minus both positive slide displacements. A smaller target increases the load in contact. For the team's incremental pose interface, compose the requested local motion with the current mount site pose, then solve for wrist targets. Do not copy a seven-value pose action directly into ctrl. The sample exercises translation only.
- **Tactile sensing** — Load runs/L10_nominal/depth.npz. depth_m has shape [time, side, vertex], with left then right. xyz_m[side, vertex] gives each vertex in the corresponding sensor frame. Local +Z points along the tube from the gel shoulder toward the apex. The nominal inward direction is +X on the left and −X on the right. Native tactile depth is geometric penetration in metres. These vertices sample the curved surface, not a camera pixel grid. L10 has 1,665 vertices per tip and L20 has 2,305. Only the depth block is used from this custom mesh. When swapping in mesh objects, check MuJoCo's SDF requirements for tactile sampling.
- **Evaluation** — trace.csv is sampled at 100 Hz and aligned with time_s in the depth file. The normal_N columns sum compressive solver forces on the object per pad from mj_contactForce. sum_tangent_N sums magnitudes, so opposing tangential forces do not cancel. peak_slide_m_s is the largest relative tangential speed at a loaded contact, computed with point Jacobians. Zero may also mean no contact. Gate it with contact load. These values and the object pose are privileged simulation labels. Keep them out of a policy intended to receive only camera images. result.json summarizes the trial. Choose another --out directory to retain prior runs.
- **Pilot** — For a feedback comparison, hold the initial opening, path, physical parameters and object fixed across conditions. Use the same simulated observations in each. Only one condition should act on the slip flag. The weak and nominal demonstrations here are fixed commands and do not make that comparison.

## Geometry and assumptions

The base, holders, wrist camera and mount reference come from UMI_Team_Starter. The mount uses the Trial CAD proximal section cut at 125.5 mm. The orange 14 × 16 mm tang is a proposed connector. It fills the VT01 socket to the nominal stop. The socket halves and collar are taken from VT01_Inline_CAD Rev B with print-bed transformations undone. Centerlines at ±54.522 mm and shoulder at Y = 166 mm in the holder frame preserve the earlier nominal opening. There is no verified UMI clip or cable routing. Do not fabricate from the collision shapes.

The tube radius is 10 mm with 2.5 mm gel and a 0.3 mm coating. A capsule approximates the exterior, including a small artificial rear cap overlapping the collar region. Socket and collar have separate rigid contact proxies. The collar radius is only 0.15 mm smaller than the skin. The demo places the top of the block below the shoulder. Taller shapes can contact the collar. Check the reported unexpected contacts after changing geometry. The fingertip apex starts 5.2 mm above the support plane for both lengths. The longer variant raises the wrist by 10 mm.

The extra 26 g per sensor, inherited holder inertia, friction, actuator gains, contact compliance and gravity compensation are illustrative. No gel strain field, hysteresis, marker motion, LEDs, refraction, camera latency or soft-tissue force calibration are modeled. The lens sites are pose references. The gripper camera is the external wrist camera. Contact depth cannot be converted to pressure by the solver alone.

## Calibration before interpreting lab results

1. Measure the assembled centerlines, shoulder and tip poses, and the actual gap at several commands before and after remounting. Update the hard-coded gap constant in build.py and demo.py together if it changes. Recheck jaw limits and stop clearance.
2. Press one mounted tip against a flat instrumented target. Log synchronized normal force from an independent calibrated load cell, displacement, timestamps and both loading and unloading frames. Repeat on the side and apex. Use the real contact fixture orientation in simulation.
3. Fit the normal response first. Then measure tangential load and slip onset under known normal loads using a suitable force sensor and independent motion tracking. Validate on held-out loads, speeds and remounts. A single load cell gives a resultant load, not per-vertex pressure.
4. If the policy needs RGB, collect paired images for a calibrated optical renderer or learned mapping. Keep that layer separate from the contact controller and evaluate it on unseen presses and sliding trajectories.

## Editing and provenance

Run python build.py to regenerate both XML files from sim/trial.xml and the supplied assets. Then run python verify.py. Optional cut_mount.py recreates the clipped mounting meshes from Trial_L/R using trimesh, networkx, shapely and mapbox-earcut. It is unnecessary for normal use. The stock UMI assets retain the original MIT notice in sim/LICENSE. See the [MuJoCo tactile reference](https://mujoco.readthedocs.io/en/4.0.1/XMLreference.html#sensor-tactile) and [contact force API](https://mujoco.readthedocs.io/en/4.0.1/APIreference/APIfunctions.html#mj-contactforce).
