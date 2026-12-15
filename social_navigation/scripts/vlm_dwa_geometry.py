"""Pure VLM-DWA parsing and waypoint geometry helpers."""

from typing import Optional, Sequence, Tuple


def parse_direction(raw_response: str) -> Optional[str]:
    """Accept the VLM's plain ``left`` or ``right`` response."""
    direction = str(raw_response).strip().lower()
    return direction if direction in ('left', 'right') else None


def side_waypoints(
    person_x: float, person_y: float, lateral_offset_m: float,
    longitudinal_offset_m: float, direction: str,
) -> Sequence[Tuple[float, float]]:
    """Make three forward-order points on the requested side of a person."""
    if direction not in ('left', 'right'):
        raise ValueError("direction must be 'left' or 'right'")
    y = (person_y + lateral_offset_m if direction == 'left'
         else person_y - lateral_offset_m)
    return (
        (person_x - longitudinal_offset_m, y),
        (person_x, y),
        (person_x + longitudinal_offset_m, y),
    )


def right_side_waypoints(
    person_x: float, person_y: float, lateral_offset_m: float,
    longitudinal_offset_m: float,
) -> Sequence[Tuple[float, float]]:
    """Keep the original right-side helper for existing callers."""
    return side_waypoints(
        person_x, person_y, lateral_offset_m, longitudinal_offset_m, 'right')
