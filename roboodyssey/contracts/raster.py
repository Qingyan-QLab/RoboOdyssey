"""Frozen-data runtime helpers. Adapted from MIT-licensed sources; see LICENSE."""
from __future__ import annotations

from copy import deepcopy

import math

def _point_in_polygon(x: float, y: float, polygon: list[list[float]]) -> bool:
    inside = False
    for i, point in enumerate(polygon):
        x1, y1 = point
        x2, y2 = polygon[i - 1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1:
            inside = not inside
    return inside

def _aabb(obj: dict) -> tuple[list[float], list[float]] | None:
    value = obj.get("geometry", {}).get("world_aabb") or obj.get("world_aabb")
    if not value or not value.get("min") or not value.get("max"):
        return None
    return list(value["min"]), list(value["max"])

def _mark_aabb(grid: list[list[int]], bounds: tuple[list[float], list[float]], origin: list[float], resolution: float, inflate: int) -> None:
    minimum, maximum = bounds
    height, width = len(grid), len(grid[0])
    x0 = max(0, int(math.floor((minimum[0] - origin[0]) / resolution)) - inflate)
    x1 = min(width - 1, int(math.ceil((maximum[0] - origin[0]) / resolution)) + inflate)
    y0 = max(0, int(math.floor((minimum[1] - origin[1]) / resolution)) - inflate)
    y1 = min(height - 1, int(math.ceil((maximum[1] - origin[1]) / resolution)) + inflate)
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            grid[y][x] = 1

def _clear_aabb(grid: list[list[int]], bounds: tuple[list[float], list[float]], origin: list[float], resolution: float) -> None:
    """Clear only the panel footprint, leaving the surrounding frame/wall."""
    minimum, maximum = bounds
    height, width = len(grid), len(grid[0])
    x0 = max(0, int(math.floor((minimum[0] - origin[0]) / resolution)))
    x1 = min(width - 1, int(math.ceil((maximum[0] - origin[0]) / resolution)))
    y0 = max(0, int(math.floor((minimum[1] - origin[1]) / resolution)))
    y1 = min(height - 1, int(math.ceil((maximum[1] - origin[1]) / resolution)))
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            grid[y][x] = 0

def _inflate_occupancy(grid: list[list[int]], cells: int) -> list[list[int]]:
    if cells <= 0:
        return [list(row) for row in grid]
    height, width = len(grid), len(grid[0])
    result = [list(row) for row in grid]
    for y, row in enumerate(grid):
        for x, occupied in enumerate(row):
            if not occupied:
                continue
            for dy in range(-cells, cells + 1):
                for dx in range(-cells, cells + 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < width and 0 <= ny < height:
                        result[ny][nx] = 1
    return result

def derive_navigation(rooms: list[dict], objects: list[dict], *, resolution: float = .05,
                      robot_radius: float | None = None, environment_setup: dict | None = None,
                      excluded_object_ids=()) -> dict:
    profile = None
    if robot_radius is None:
        from ..scenes.robot_body import default_robot_identity
        profile = default_robot_identity()
        robot_radius = profile['robot_radius_m']
    if resolution <= 0 or robot_radius < 0:
        raise ValueError('navigation dimensions must be positive')
    points = [point for room in rooms for point in room.get("boundary_polygon", [])]
    if not points:
        raise ValueError("scene metadata contains no room boundary polygons")
    origin = [min(point[i] for point in points) - resolution for i in (0, 1)]
    maximum = [max(point[i] for point in points) + resolution for i in (0, 1)]
    width = int(math.ceil((maximum[0] - origin[0]) / resolution)) + 1
    height = int(math.ceil((maximum[1] - origin[1]) / resolution)) + 1
    room_ids = [str(room["room_id"]) for room in rooms]
    labels = [[0] * width for _ in range(height)]
    for y in range(height):
        for x in range(width):
            wx = origin[0] + (x + .5) * resolution
            wy = origin[1] + (y + .5) * resolution
            for index, room in enumerate(rooms, 1):
                if room.get("navigable", True) and _point_in_polygon(wx, wy, room.get("boundary_polygon", [])):
                    labels[y][x] = index
                    break
    inflate = max(0, int(math.ceil(robot_radius / resolution)))
    # Keep the uninflated grid as the authoritative geometric occupancy.  The
    # inflated copy is still useful to the offline planner, but the runtime
    # collision checker must apply the circular agent footprint exactly once.
    static_base = [[int(label == 0) for label in row] for row in labels]
    static = static_base
    dynamic = [[0] * width for _ in range(height)]
    open_doors = {d['object_id']: d for d in (environment_setup or {}).get('doors', [])}
    if environment_setup:
        from .doors import POLICY
        if environment_setup.get('policy') != POLICY:
            raise ValueError('unsupported navigation door policy')
        expected = {o['object_id'] for o in objects if str(o.get('category', '')).lower() == 'door'}
        if set(open_doors) != expected:
            raise ValueError('open-door geometry must match all doors in navigation')
        # First open just the authored portals in the room-polygon wall mask.
        # All frame parts, open leaves and other obstacles are then added back.
        for door in open_doors.values():
            portal = door['portal_aabb']
            _clear_aabb(static_base, (portal['min'], portal['max']), origin, resolution)
    for obj in objects:
        category = str(obj.get("category", "")).lower()
        if obj['object_id'] in open_doors:
            if obj['object_id'] in excluded_object_ids:
                continue
            floor = next((r.get('floor_height', 0.) for r in rooms if r['room_id'] == obj.get('room_id')), 0.)
            for collider in open_doors[obj['object_id']]['colliders']:
                box = collider['world_aabb']
                if box['max'][2] > floor + .05 and box['min'][2] < floor + 1.5:
                    _mark_aabb(static_base, (box['min'], box['max']), origin, resolution, 0)
            continue
        bodies = obj.get("physics", {}).get("rigid_bodies", [])
        movable = category == "door" or any(item.get("enabled") and not item.get("kinematic", False) for item in bodies)
        bounds = _aabb(obj)
        if bounds:
            # Dynamic bodies remain uninflated.  The runtime applies the
            # agent's circular footprint while sweeping, so inflating a door
            # here would double-count the robot radius and narrow the doorway.
            if obj['object_id'] not in excluded_object_ids:
                _mark_aabb(dynamic if movable else static_base, bounds, origin, resolution, 0)
            if movable and category == "door":
                # Room polygons can rasterize the wall behind a closed door as
                # outside-room cells.  Reserve the panel footprint as the
                # doorway; the closed panel remains the dynamic blocker.
                _clear_aabb(static_base, bounds, origin, resolution)
    static = _inflate_occupancy(static_base, inflate)
    return {"format_version": 1, "method": "room_polygon_aabb_grid", "scene_id": None,
            "resolution": resolution, "origin_xy": origin, "floor_height": 0.0,
            "robot_radius": robot_radius, "connectivity": 8,
            "static_occupancy": static, "static_base_occupancy": static_base,
            "dynamic_occupancy": dynamic,
            "room_labels": labels, "room_ids": room_ids,
            **({'environment_setup': deepcopy(environment_setup)} if environment_setup else {}),
            **({'robot_profile': profile} if profile is not None else {})}


def derive_arrival_navigation(rooms, objects, target_object_ids, *, resolution=.05,
                              robot_radius=.29, environment_setup=None, cabinet_slices=None):
    """Build standing occupancy and target-height approach evidence.

    Exclusions remove object contributions before rasterization; they never
    erase cells from a combined map, where a target can overlap a wall.
    The robot still stands/moves on the complete collision map. The approach
    layer tests geometry at the target's centre height, not camera visibility.
    Structural room walls and non-target doors are always retained.
    """
    import numpy as np

    def raster(excluded=()):
        return derive_navigation(rooms, objects, resolution=resolution, robot_radius=0,
                                 environment_setup=environment_setup,
                                 excluded_object_ids=excluded)

    def blocked(grid):
        return (np.asarray(grid['static_base_occupancy'], dtype=bool)
                | np.asarray(grid['dynamic_occupancy'], dtype=bool))

    full = raster()
    entities = {obj['object_id']: obj for obj in objects}
    targets = {}
    for oid in sorted(set(target_object_ids)):
        if oid not in entities or _aabb(entities[oid]) is None:
            raise ValueError('arrival target has no actual collision geometry: '+oid)
        low, high = _aabb(entities[oid])
        height = (low[2]+high[2])/2
        excluded = {oid}
        for other_id, obj in entities.items():
            if str(obj.get('category', '')).lower() in {'door', 'wall'}:
                continue
            bounds = _aabb(obj)
            if bounds and not bounds[0][2] <= height <= bounds[1][2]:
                excluded.add(other_id)
        slices = cabinet_slices(height) if cabinet_slices is not None else {}
        slices = {key: cells for key, cells in slices.items() if key in entities and key not in excluded}
        layer = blocked(raster(excluded | slices.keys()))
        for cells in slices.values():
            layer.flat[cells] = True
        targets[oid] = layer
    return {'blocked': blocked(full), 'origin': full['origin_xy'],
            'resolution': float(resolution), 'radius': float(robot_radius),
            'target_blocked': targets}


class ArchivedCollision:
    """Rebuild a verified PhysX raster using independent object contributions."""

    def __init__(self, navigation, metadata, evidence):
        import numpy as np

        self.origin = list(navigation['origin_xy'])
        self.resolution = float(navigation['resolution'])
        self.radius = float(navigation['robot_radius'])
        from json import loads
        setup = loads(str(navigation['environment_setup_json']))
        self.open_doors = {door['object_id'] for door in setup['doors']}
        self.bounds = {o['object_id']: _aabb(o) for o in metadata['objects']}
        self.objects = evidence['object_cells']
        self.base = [np.array(navigation[k], dtype=bool, copy=True)
                     for k in ('static_base_occupancy', 'dynamic_occupancy')]
        known = [np.zeros_like(layer) for layer in self.base]
        for contribution in self.objects.values():
            for layer, key in zip(known, ('static', 'dynamic')):
                self._mark(layer, contribution[key])
        for layer, marked in zip(self.base, known):
            if np.any(marked & ~layer):
                raise ValueError('PhysX object cells disagree with archived occupancy')
            layer &= ~marked
        self._mark(self.base[0], evidence['static_cells'])

    @staticmethod
    def _mark(layer, cells):
        import numpy as np
        if cells:
            x, y = np.asarray(cells, dtype=int).T
            if np.any((x < 0) | (x >= layer.shape[1]) | (y < 0) | (y >= layer.shape[0])):
                raise ValueError('PhysX occupancy cells outside the navigation grid')
            layer[y, x] = True

    def layers(self, objects):
        import numpy as np

        static, dynamic = (layer.copy() for layer in self.base)
        for obj in objects:
            oid = obj['object_id']
            bounds = _aabb(obj)
            original = self.bounds.get(oid)
            contribution = self.objects.get(oid)
            if oid in self.open_doors or (original is not None and bounds is not None
                    and np.allclose(original, bounds, atol=1e-5, rtol=0)):
                if contribution is not None:
                    self._mark(static, contribution['static'])
                    self._mark(dynamic, contribution['dynamic'])
            elif bounds is not None:
                _mark_aabb(dynamic, bounds, self.origin, self.resolution, 0)
        return static, dynamic
