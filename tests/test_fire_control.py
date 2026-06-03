"""Fail-safe fire-control state machine (brief §5)."""

from skyeye.core.datatypes import Detection
from skyeye.firing.fire_control import FireControlMachine, FireState

DT = 0.1


def _det(conf=0.9):
    return Detection(bbox=(0.0, 0.0, 10.0, 10.0), confidence=conf, class_name="drone")


def _fcm(**kw):
    return FireControlMachine(DT, **kw)


def _to_aim(fcm):
    """Drive enable->start->SEARCH->TRACK->AIM with a clean target."""
    fcm.enable()
    fcm.start()
    fcm.update(detection=_det(), range_m=20.0, aim_error_deg=0.0, fire_time_reached=False)
    fcm.update(detection=_det(), range_m=20.0, aim_error_deg=0.0, fire_time_reached=False)
    assert fcm.state == FireState.AIM
    return fcm


def test_safe_until_enabled_then_started():
    fcm = _fcm()
    assert fcm.state == FireState.SAFE
    fcm.update(detection=_det(), range_m=20.0, aim_error_deg=0.0, fire_time_reached=True)
    assert fcm.state == FireState.SAFE          # disarmed: cannot fire
    fcm.enable()
    assert fcm.state == FireState.IDLE
    fcm.start()
    assert fcm.state == FireState.SEARCH


def test_progression_to_fire_and_back():
    fcm = _to_aim(_fcm())
    # in tolerance and fire time reached -> FIRE, exactly one shot
    s = fcm.update(detection=_det(), range_m=20.0, aim_error_deg=1.0, fire_time_reached=True)
    assert s == FireState.FIRE
    assert fcm.should_fire
    s = fcm.update(detection=_det(), range_m=20.0, aim_error_deg=1.0, fire_time_reached=True)
    assert s == FireState.TRACK
    assert not fcm.should_fire


def test_fire_requires_tolerance_and_time_and_convergence():
    # outside the cone: no fire
    fcm = _to_aim(_fcm())
    assert fcm.update(detection=_det(), range_m=20.0, aim_error_deg=3.0,
                      fire_time_reached=True) == FireState.AIM
    # in the cone but fire time not reached: no fire
    fcm = _to_aim(_fcm())
    assert fcm.update(detection=_det(), range_m=20.0, aim_error_deg=1.0,
                      fire_time_reached=False) == FireState.AIM
    # in the cone, fire time reached, but solution not converged: no fire
    fcm = _to_aim(_fcm())
    assert fcm.update(detection=_det(), range_m=20.0, aim_error_deg=1.0,
                      fire_time_reached=True, solution_converged=False) == FireState.AIM


def test_abort_guards_go_to_safe():
    guards = [
        dict(person_in_zone=True),
        dict(hardware_safe=True),
        dict(comms_ok=False),
        dict(range_m=100.0),         # beyond max_range_m (50)
        dict(range_m=None),          # range unknown
        dict(target_bearing_deg=80.0),  # outside the ±40 sector
    ]
    for guard in guards:
        fcm = _to_aim(_fcm())
        kw = dict(detection=_det(), range_m=20.0, aim_error_deg=1.0, fire_time_reached=True)
        kw.update(guard)
        assert fcm.update(**kw) == FireState.SAFE, guard


def test_brief_dropout_coasts_then_aborts():
    fcm = _to_aim(_fcm(abort_low_conf_s=0.5))  # 0.5 s -> 5 frames at dt=0.1
    # short dropout (<=0.5 s) coasts, stays AIM
    for _ in range(5):
        s = fcm.update(detection=None, range_m=20.0, aim_error_deg=1.0, fire_time_reached=True)
        assert s == FireState.AIM
    # sustained loss past the timeout aborts to SAFE
    s = fcm.update(detection=None, range_m=20.0, aim_error_deg=1.0, fire_time_reached=True)
    assert s == FireState.SAFE


def test_abort_is_sticky():
    fcm = _to_aim(_fcm())
    fcm.update(detection=_det(), range_m=20.0, aim_error_deg=1.0, fire_time_reached=True,
               hardware_safe=True)
    assert fcm.state == FireState.SAFE
    # a clean frame does not auto-recover; only enable() re-arms
    fcm.update(detection=_det(), range_m=20.0, aim_error_deg=1.0, fire_time_reached=True)
    assert fcm.state == FireState.SAFE
