"""An inspectable, local consumer LiDAR workbench."""

from .analysis import Run, analyze, content_id, published
from .calibration import Calibration, calibrate
from .catalog import demo
from .consensus import Tracker, replay
from .guided import Instrument
from .offline import reconstruct
from .parallax import confirm, contrast, plan
from .predictive import PredictiveTracker
from .recording import Frame, Geometry, Recording, Settings, load, loads
from .reference import Reference, evaluate_reference, read_csv
from .sensor import capture, inspect_probe, ports, probe
from .simulate import simulate
from .tracker import Observation

__version__ = "0.1.0"
__all__ = [
    "plan",
    "confirm",
    "contrast",
    "content_id",
    "Instrument",
    "Calibration",
    "Frame",
    "Geometry",
    "Observation",
    "Recording",
    "Run",
    "Settings",
    "Tracker",
    "PredictiveTracker",
    "analyze",
    "calibrate",
    "capture",
    "demo",
    "Reference",
    "evaluate_reference",
    "load",
    "loads",
    "ports",
    "probe",
    "inspect_probe",
    "published",
    "read_csv",
    "reconstruct",
    "replay",
    "simulate",
]
