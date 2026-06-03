"""Branch C — active engagement (turret brief 2.1, restored as an opt-in branch).

This package adds the *weapon half* of the original paintball-turret brief on top
of the shared core, **without touching** the passive observer (branch A,
``skyeye.platform``) or the swift analysis (branch B, ``skyeye.swifts``):

* ``ballistics``    — projectile time-of-flight, gravity drop, intercept solve.
* ``error_budget``  — RSS error budget (brief §7) and single-shot hit probability.
* ``calibration``   — fit systematic offset + dispersion sigma from shot groups (§8).
* ``fire_control``  — fail-safe state machine SAFE/IDLE/SEARCH/TRACK/AIM/FIRE (§5).
* ``telemetry``     — firing telemetry columns + per-run JSON metadata (§10).
* ``engagement``    — the real-time engagement loop and the hit-probability matrix (§11).

The sim trigger (``skyeye.simulation.trigger_sim``) is the world model for where a
shot actually lands. Everything here is **simulation** for research on a closed
range (brief §19); the state machine carries a hard ``person-in-zone -> ABORT``
fail-safe by design.
"""
