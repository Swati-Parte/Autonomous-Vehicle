from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class EnvironmentState:
    lane_detected: bool
    road_clear: bool
    safe_path_confirmed: bool
    hazard_in_path: bool
    detected_objects: list[str]


@dataclass
class Decision:
    action: str
    reason: str
    detected_objects: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
