"""The stub implementations must satisfy the interface Protocols (plan 0.2).

``runtime_checkable`` isinstance only checks method presence, not signatures —
but that is enough to catch a stub (or, later, a sim/hardware class) drifting
off the contract that the control code depends on.
"""

from skyeye.core.geometry import CameraModel
from skyeye.core.interfaces import Actuator, Detector, RangeFinder, Sensor
from skyeye.core.stubs import StubActuator, StubDetector, StubRangeFinder, StubSensor

CAM = CameraModel.from_fov(1920, 1080, hfov_deg=66.0)


def test_stubs_satisfy_protocols():
    assert isinstance(StubSensor(CAM, fps=60.0), Sensor)
    assert isinstance(StubDetector(CAM), Detector)
    assert isinstance(StubRangeFinder(), RangeFinder)
    assert isinstance(StubActuator(), Actuator)
