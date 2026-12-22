# Exploratory observation substitutions after the main study

Decided after finding a release confound in the full-duration freeze. Neither
the primary estimands nor the frozen results will change. No optimization,
new weights or policy selection. Only the already trained C policies are used.

For each of 900 paired C disturbances, recompute the same controller, simulation
and noise schedule. Only observations at 0.94, 0.96, ..., 1.22 s are modified.
After 1.22 s all new images and measurements are live. The four-step history
flushes naturally. Test the last pre-onset tactile frame (hold), or all eight
subsets of three streams (including a live repeat) with the specified streams
replaced by the contemporaneous signal from the *same policy's paired clean
trajectory*. R is wrist RGB, T is both tactile images and P is measured x,z,gap.
The actual world always receives the disturbance. No forces, labels or reference
commands are supplied to the policy.

Report scheduled recovery, drop, non-lift, final hold among non-drop lifted
failures, and tightening above 0.6 mm. Check that an unchanged repeat matches
the main records. Report paired object intervals against the live repeat. This
is a sensitivity test under manipulated, potentially inconsistent inputs,
not training a vision-only recovery model or identifying a unique causal
channel. No replacement of results or removal of failed cases.
