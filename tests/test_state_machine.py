"""Tracking state machine transitions (iteration S5a)."""


from skyeye.core.datatypes import Detection
from skyeye.platform.state_machine import StateMachine, TrackState

DT = 1.0 / 60.0


def _det(conf=0.9, cls="drone"):
    return Detection(bbox=(900.0, 500.0, 30.0, 28.0), confidence=conf, class_name=cls)


def _sm(**kw):
    return StateMachine(DT, **kw)


def test_starts_in_standby_until_start():
    sm = _sm()
    assert sm.state == TrackState.STANDBY
    sm.update(_det())  # ignored before start
    assert sm.state == TrackState.STANDBY
    sm.start()
    assert sm.state == TrackState.SEARCH


def test_search_to_track_on_good_detection():
    sm = _sm(alert_classes=())  # nothing is "of interest" -> TRACK not ALERT
    sm.start()
    assert sm.update(_det()) == TrackState.TRACK


def test_search_to_alert_on_interesting_class():
    sm = _sm(alert_classes=("drone",))
    sm.start()
    assert sm.update(_det(cls="drone")) == TrackState.ALERT
    assert sm.alert_raised


def test_low_confidence_is_not_a_detection():
    sm = _sm(confidence_threshold=0.5)
    sm.start()
    assert sm.update(_det(conf=0.3)) == TrackState.SEARCH


def test_track_coasts_through_brief_dropout():
    sm = _sm(alert_classes=(), lost_timeout_s=2.0)
    sm.start()
    sm.update(_det())  # -> TRACK
    # 1 s of dropout (< 2 s timeout) -> still TRACK
    for _ in range(60):
        assert sm.update(None) == TrackState.TRACK


def test_track_to_lost_then_search_after_timeout():
    sm = _sm(alert_classes=(), lost_timeout_s=1.0)
    sm.start()
    sm.update(_det())  # TRACK
    states = [sm.update(None) for _ in range(70)]  # >1 s of nothing
    assert TrackState.LOST in states
    # LOST is transient: the frame after LOST re-enters SEARCH
    assert sm.state in (TrackState.SEARCH, TrackState.LOST)
    sm.update(None)
    assert sm.state == TrackState.SEARCH


def test_reacquire_after_loss():
    sm = _sm(alert_classes=(), lost_timeout_s=0.5)
    sm.start()
    sm.update(_det())
    for _ in range(40):
        sm.update(None)  # force loss -> SEARCH
    assert sm.state in (TrackState.SEARCH, TrackState.LOST)
    # detection returns -> back to TRACK
    assert sm.update(_det()) == TrackState.TRACK


def test_lost_with_immediate_redetection_reacquires_same_frame():
    sm = _sm(alert_classes=(), lost_timeout_s=0.2)
    sm.start()
    sm.update(_det())
    for _ in range(20):
        sm.update(None)
    # whatever the exact state, a present detection should land us in TRACK
    assert sm.update(_det()) == TrackState.TRACK


def test_alert_clears_when_class_changes():
    sm = _sm(alert_classes=("drone",))
    sm.start()
    assert sm.update(_det(cls="drone")) == TrackState.ALERT
    assert sm.update(_det(cls="bird")) == TrackState.TRACK
    assert not sm.alert_raised
