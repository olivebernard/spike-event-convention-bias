"""Fixed-trajectory spike-event convention benchmark."""

from .events import CONVENTION_IDS, detect_events
from .trajectory import Trajectory

__version__ = "1.1.0rc1"

__all__ = ["CONVENTION_IDS", "Trajectory", "__version__", "detect_events"]
