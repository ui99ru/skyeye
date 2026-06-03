"""Branch-A telemetry extension columns (change-order v2 section 6).

Appended to the shared base schema (``skyeye.core.telemetry.BASE_COLUMNS``) via
``TelemetryWriter(extra_columns=PLATFORM_EXTRA_COLUMNS)``: the camera-pointing
state the live observer adds on top of the per-track rows.
"""

PLATFORM_EXTRA_COLUMNS = [
    "pan_cmd",
    "pan_actual",
    "tilt_cmd",
    "tilt_actual",
    "range_m",
    "range_source",
    "state",
]
