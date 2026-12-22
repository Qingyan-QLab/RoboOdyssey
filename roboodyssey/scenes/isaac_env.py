"""Self-contained Isaac Sim environment for the scene-package benchmark.

The benchmark intentionally controls a high-level avatar rather than a robot
arm.  Pick/place are logical interactions backed by USD transforms: a picked
object is attached to the camera's lower-right view space until it is placed.
All Isaac/pxr imports are delayed until the environment is constructed so
dataset validation and dry-runs remain usable on CPU-only machines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any
from .robot_body import RobotBodyConfig, default_robot_body
from .lighting import LightingConfig


AVATAR_INTERACTION = {
    'version': 'avatar_fixed_offset_v1',
    'pick_radius_m': 1.5, 'place_offset_m': .8,
    'held_offset': [.30, 0.0, -.22],
}


@dataclass(frozen=True)
class EnvConfig:
    camera_prim_path: str = "/World/LongTermBenchmark/Camera"
    resolution: tuple[int, int] = (256, 256)
    horizontal_fov_degrees: float = 90.0
    focal_length_mm: float = 24.0
    camera_height: float = 1.5
    step_seconds: float = 1.0 / 30.0
    move_step: float = 0.25
    turn_step_degrees: float = 15.0
    robot_radius: float | None = None
    max_move_distance: float = 10.0
    max_turn_degrees: float = 720.0
    collision_backoff: float = 0.1
    collision_sample_step: float = 0.05
    door_open_angle_degrees: float = 90.0
    cabinet_interaction_distance_m: float = .8
    robot_body: RobotBodyConfig | None = field(default_factory=default_robot_body)
    lighting: LightingConfig = field(default_factory=LightingConfig)

    def __post_init__(self) -> None:
        if not math.isfinite(self.cabinet_interaction_distance_m) or self.cabinet_interaction_distance_m <= 0:
            raise ValueError("cabinet_interaction_distance_m must be finite and positive")
        if not isinstance(self.lighting, LightingConfig):
            raise TypeError('lighting must be a LightingConfig')
        if self.robot_body is not None:
            if self.robot_radius is not None and not math.isclose(self.robot_radius, self.robot_body.robot_radius_m, rel_tol=0, abs_tol=1e-9):
                raise ValueError("robot_radius conflicts with robot_body; use a complete custom profile or robot_body=None")
            object.__setattr__(self, "robot_radius", self.robot_body.robot_radius_m)
            object.__setattr__(self, "camera_height", self.robot_body.camera_height_m)
        elif self.robot_radius is None:
            object.__setattr__(self, "robot_radius", .1)


def _quat_to_yaw(quaternion: list[float]) -> float:
    x, y, z, w = (float(value) for value in quaternion)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _yaw_quaternion(yaw: float) -> list[float]:
    return [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)]


def _camera_quaternion(yaw: float, pitch: float) -> list[float]:
    """Return WXYZ for +X forward/+Z up; positive pitch looks upward."""
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    cp, sp = math.cos(pitch / 2.0), -math.sin(pitch / 2.0)
    return [cy * cp, -sy * sp, cy * sp, sy * cp]


class IsaacVLNEnv:
    """A deterministic high-level avatar environment backed by Isaac Sim."""

    def __init__(self, scene_asset: str | Path, config: EnvConfig | None = None,
                 sensor_bridge_factory: Any | None = None, sensor_contract: Any | None = None):
        import numpy as np
        import omni.usd
        from isaacsim.sensors.camera import Camera

        self._np = np
        self.config = config or EnvConfig()
        self.scene_asset = Path(scene_asset).resolve()
        if not self.scene_asset.is_file():
            raise FileNotFoundError(self.scene_asset)
        # open_stage schedules USD/RTX loading asynchronously. Mutating prims
        # while the loader thread is still populating the stage can crash in
        # librtx.scenedb rather than raising a Python exception.
        from .camera import open_scene_stage, create_camera
        self.stage, app = open_scene_stage(self.scene_asset)

        self._metadata: dict[str, Any] = {}
        self._objects: dict[str, dict[str, Any]] = {}
        self._prim_paths: dict[str, str] = {}
        self._pickable: set[str] = set()
        self._navigation: dict[str, Any] | None = None
        self._room_ids: list[str] = []
        self._room_labels = None
        self._static = None
        self._static_base = None
        self._dynamic = None
        self._dynamic_base = None
        self._door_cells: dict[str, set[tuple[int, int]]] = {}
        self._door_open: set[str] = set()
        self._door_passable: dict[str, bool] = {}
        # Per-leaf visual state.  Each entry stores the original local
        # transform and a world-space hinge pivot so open/close is reversible.
        self._door_visual_rest: dict[str, dict[str, Any]] = {}
        self._origin = None
        self._resolution = 0.25
        self._floor_height = 0.0
        self._held_object: str | None = None
        self._active_task: dict[str, Any] = {}
        self._agent_position = np.array([0.0, 0.0, self.config.camera_height], dtype=float)
        self._initial_state: dict[str, Any] = {}
        self._safe_position = self._agent_position.copy()
        self._safe_yaw = 0.0
        self._safe_pitch = 0.0
        self._reset_applied = False
        self._yaw = 0.0
        self._pitch = 0.0
        self._last_rgb = None
        self._last_depth = None
        self._last_action_feedback: dict[str, Any] | None = None
        self._sensor_bridge = None
        self._overview_camera_path = "/World/LongTermBenchmark/OverviewCamera"
        self._overview_marker_path = "/World/LongTermBenchmark/OverviewAgent"
        self._overview_camera = None
        self._review_overview_sensor = None
        self._overview_marker = None
        self._overview_window = None
        self._metadata_bounds = None
        # Isaac Sim's Camera initializes an RGB annotator by default.  The
        # optional sensor bridge creates its own RGB-D render product, so
        # the benchmark observation protocol does not need to carry depth.
        self.camera = create_camera(self.config.camera_prim_path, self.config.resolution)
        try:
            self.camera.add_distance_to_image_plane_to_frame()
        except (AttributeError, RuntimeError):
            pass
        self._configure_camera_intrinsics()
        self._configure_scene_rendering()
        self._robot_body = None
        if self.config.robot_body is not None:
            from .robot_body import KinematicRobotBody
            self._robot_body = KinematicRobotBody(self.stage, self.config.robot_body)
        if sensor_bridge_factory is not None:
            self._sensor_bridge = sensor_bridge_factory(
                self.camera, self.config.resolution, sensor_contract)

    def attach_overview_window(self, window: Any) -> None:
        """Keep a strong reference so Kit does not garbage-collect the viewport."""
        self._overview_window = window

    def _configure_camera_intrinsics(self) -> None:
        """Set an explicit horizontal FOV instead of relying on Kit defaults."""
        fov = float(self.config.horizontal_fov_degrees)
        if not 1.0 < fov < 179.0:
            raise ValueError("horizontal_fov_degrees must be between 1 and 179")
        focal = float(self.config.focal_length_mm)
        aperture = 2.0 * focal * math.tan(math.radians(fov) / 2.0)
        try:
            self.camera.set_focal_length(focal)
            self.camera.set_horizontal_aperture(aperture, maintain_square_pixels=True)
            if hasattr(self.camera, "set_vertical_aperture"):
                self.camera.set_vertical_aperture(aperture)
        except (AttributeError, TypeError):
            # Keep compatibility with Camera wrappers that expose only the USD
            # prim.  This is still one explicit configuration path, not a
            # fallback to the implicit default FOV.
            from pxr import UsdGeom
            prim = UsdGeom.Camera.Get(self.stage, self.config.camera_prim_path)
            prim.GetFocalLengthAttr().Set(focal)
            prim.GetHorizontalApertureAttr().Set(aperture)
            prim.GetVerticalApertureAttr().Set(aperture * self.config.resolution[1] / self.config.resolution[0])

        # Keep the near plane in front of the agent camera and the far plane
        # large enough for the complete indoor scene.  This does not affect
        # navigation collision checks; it only controls camera rendering.
        try:
            self.camera.set_clipping_range(near_distance=0.05, far_distance=1000.0)
        except (AttributeError, TypeError):
            from pxr import UsdGeom
            prim = UsdGeom.Camera.Get(self.stage, self.config.camera_prim_path)
            prim.GetClippingRangeAttr().Set((0.05, 1000.0))

    def _configure_scene_rendering(self) -> None:
        """Make imported architectural meshes visible from both sides.

        Some USDZ exports store room walls as single-sided meshes with normals
        facing the exterior.  RTX then culls the interior-facing wall surface,
        which makes the first-person view appear to see through walls.  The
        scene remains unchanged geometrically; this only authors a render-time
        double-sided override on the session layer.
        """
        from pxr import UsdGeom
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            attribute = mesh.GetDoubleSidedAttr()
            if not attribute:
                attribute = mesh.CreateDoubleSidedAttr()
            attribute.Set(True)

    @property
    def camera_parameters(self) -> dict[str, Any]:
        return {
            "resolution": list(self.config.resolution),
            "horizontal_fov_degrees": float(self.config.horizontal_fov_degrees),
            "focal_length_mm": float(self.config.focal_length_mm),
        }

    def begin_frame_profile(self):
        self._frame_profile = dict(render_count=0, render_s=0., kit_update_s=0.,
                                   geometry_reads=0, geometry_s=0., navigation_s=0.)

    def end_frame_profile(self):
        return self.__dict__.pop('_frame_profile', {})

    def render_once(self):
        """Force one Replicator render for cameras on Kit versions where
        ``app.update()`` alone does not advance the render product."""
        try:
            import omni.replicator.core as rep
            # This environment applies high-level actions through authored USD
            # transforms. Observation must not advance gravity/contact solving:
            # that drifts unrelated objects and corrupts failure-cause snapshots.
            import time
            started = time.monotonic()
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0, pause_timeline=True, wait_for_render=True)
            if hasattr(self, '_frame_profile'):
                self._frame_profile['render_count'] += 1
                self._frame_profile['render_s'] += time.monotonic() - started
            self._completed_render_sequence = getattr(self, '_completed_render_sequence', 0) + 1
            return self._completed_render_sequence
        except Exception:
            # The normal Kit update path remains valid on versions that do not
            # expose the orchestrator or when a viewer drives rendering.
            return

    def configure_scene(
        self, metadata: dict[str, Any], navigation: dict[str, Any],
        manipulation: dict[str, Any], state: dict[str, Any],
    ) -> None:
        encoded_profile = navigation.get("robot_profile_json")
        declared_profile = (json.loads(str(encoded_profile)) if encoded_profile is not None
                            else navigation.get("robot_profile"))
        if declared_profile is not None:
            from .robot_body import robot_identity_for_config, validate_scene_robot
            validate_scene_robot({"robot_profile": declared_profile}, robot_identity_for_config(self.config))
            if not math.isclose(float(navigation["robot_radius"]), declared_profile["robot_radius_m"],
                                rel_tol=0, abs_tol=1e-9):
                raise ValueError("navigation robot_radius differs from declared robot_profile")
        self._cabinet_slices = None
        self._metadata = metadata
        self._objects = {str(key): dict(value) for key, value in state.get("objects", {}).items()}
        self._prim_paths = {str(raw["object_id"]): str(raw["prim_path"])
                            for raw in metadata.get("objects", []) if raw.get("object_id") and raw.get("prim_path")}
        self._pickable = {str(item["object_id"]) for item in manipulation.get("pick_place_candidates", [])}
        self._navigation = navigation
        evidence = navigation.get('verified_physx_occupancy')
        self._archived_collision = None
        if evidence is not None:
            from ..contracts.raster import ArchivedCollision
            self._archived_collision = ArchivedCollision(navigation, metadata, evidence)
        setup = navigation.get('environment_setup_json')
        self._environment_setup = json.loads(str(setup)) if setup is not None else None
        self._room_ids = [str(value) for value in navigation["room_ids"].tolist()]
        self._room_labels = navigation["room_labels"]
        self._static = navigation["static_occupancy"]
        self._static_base = navigation.get("static_base_occupancy", self._static)
        self._dynamic = navigation["dynamic_occupancy"]
        self._dynamic_base = self._dynamic.copy()
        self._origin = navigation["origin_xy"]
        self._resolution = float(navigation["resolution"])
        self._floor_height = float(navigation["floor_height"])
        self._door_cells = {} if self._environment_setup else self._build_door_cells(metadata)
        # Some cached navigation files rasterize the wall behind a door as
        # static occupancy.  Keep the opening reserved for the dynamic panel;
        # otherwise opening the door clears the panel but leaves a three-cell
        # wall plug and ``passable`` remains false.  The door-cell margin
        # already includes the avatar radius, so this does not widen unrelated
        # wall segments.
        self._static_base = self._static_base.copy()
        for cells in self._door_cells.values():
            for cell_x, cell_y in cells:
                self._static_base[cell_y, cell_x] = 0
        self._door_open = set()
        self._door_passable = {}
        self._door_visual_rest = {}
        self._metadata_bounds = self._bounds_from_metadata(metadata)
        self._initial_state = {"objects": {key: dict(value) for key, value in self._objects.items()}}
        free = self._np.argwhere((self._static == 0) & (self._dynamic == 0))
        if len(free):
            y, x = free[len(free) // 2]
            self._safe_position = self._np.array([
                self._origin[0] + (int(x) + .5) * self._resolution,
                self._origin[1] + (int(y) + .5) * self._resolution,
                self._floor_height + self.config.camera_height,
            ], dtype=float)
            self._agent_position = self._safe_position.copy()
        self._set_all_object_positions()
        self._restore_cabinet_state()
        if self._environment_setup:
            self._restore_door_state()
            self._refresh_vlm_navigation()
        self._author_camera_pose()
        self._last_action_feedback = None

    def _build_door_cells(self, metadata: dict[str, Any]) -> dict[str, set[tuple[int, int]]]:
        """Map door AABBs to dynamic-grid cells for open/close updates."""
        result: dict[str, set[tuple[int, int]]] = {}
        for entity in metadata.get("objects", []):
            object_id = str(entity.get("object_id", ""))
            if str(entity.get("category", "")).lower() != "door" or not object_id:
                continue
            bounds = entity.get("geometry", {}).get("world_aabb", {})
            minimum, maximum = bounds.get("min"), bounds.get("max")
            if not minimum or not maximum:
                continue
            margin = max(float(self.config.robot_radius),
                         float(self._navigation.get("robot_radius", 0.0)))
            x0 = int(math.floor((float(minimum[0]) - margin - float(self._origin[0])) / self._resolution))
            x1 = int(math.ceil((float(maximum[0]) + margin - float(self._origin[0])) / self._resolution))
            y0 = int(math.floor((float(minimum[1]) - margin - float(self._origin[1])) / self._resolution))
            y1 = int(math.ceil((float(maximum[1]) + margin - float(self._origin[1])) / self._resolution))
            result[object_id] = {(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)
                                 if 0 <= y < self._dynamic.shape[0] and 0 <= x < self._dynamic.shape[1]}
        return result

    def setup_overview(self) -> str:
        """Create a full-scene top-down camera and an agent direction marker."""
        from pxr import Gf, UsdGeom
        camera = UsdGeom.Camera.Define(self.stage, self._overview_camera_path)
        min_x, min_y, min_z, max_x, max_y, max_z = self._scene_xy_bounds()
        extent_x = max(1.0, max_x - min_x)
        extent_y = max(1.0, max_y - min_y)
        aspect = 420.0 / 300.0
        vertical_size = max(extent_y, extent_x / aspect) * 1.15
        camera.GetProjectionAttr().Set("orthographic")
        # In USD's Camera schema, orthographic framing uses the aperture
        # attributes (there is no GetOrthographicVerticalSizeAttr in Isaac
        # Sim 6.0's generated Python wrapper).
        # USD camera apertures are expressed in tenths of a scene unit.
        camera.GetVerticalApertureAttr().Set(vertical_size * 10.0)
        camera.GetHorizontalApertureAttr().Set(vertical_size * aspect * 10.0)
        camera.GetClippingRangeAttr().Set((0.1, max(1000.0, max_z - min_z + 100.0)))
        center = Gf.Vec3d(
            (min_x + max_x) / 2.0,
            (min_y + max_y) / 2.0,
            max_z + max(8.0, vertical_size),
        )
        xform = UsdGeom.Xformable(camera.GetPrim())
        xform.ClearXformOpOrder()
        translate = xform.AddTranslateOp()
        orient = xform.AddOrientOp()
        translate.Set(center)
        # USD cameras look along local -Z, so identity orientation is a true
        # top-down view when the camera is above the XY floor plane.
        orient.Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        self._overview_camera = camera

        root = UsdGeom.Xform.Define(self.stage, self._overview_marker_path)
        arrow = UsdGeom.Mesh.Define(self.stage, self._overview_marker_path + "/Arrow")
        # A flat plan-view arrow: +X is the agent forward direction.
        arrow.CreatePointsAttr().Set([Gf.Vec3f(0.9, 0.0, 0.0), Gf.Vec3f(0.15, 0.38, 0.0),
                                      Gf.Vec3f(0.15, 0.14, 0.0), Gf.Vec3f(-0.7, 0.14, 0.0),
                                      Gf.Vec3f(-0.7, -0.14, 0.0), Gf.Vec3f(0.15, -0.14, 0.0),
                                      Gf.Vec3f(0.15, -0.38, 0.0)])
        arrow.CreateFaceVertexCountsAttr().Set([7])
        arrow.CreateFaceVertexIndicesAttr().Set([0, 1, 2, 3, 4, 5, 6])
        arrow.CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.02, 0.02)])
        arrow.CreateDoubleSidedAttr().Set(True)
        arrow_scale = max(0.5, min(5.0, vertical_size * 0.035))
        UsdGeom.Xformable(arrow.GetPrim()).AddScaleOp().Set(
            Gf.Vec3f(arrow_scale, arrow_scale, arrow_scale))
        self._overview_marker = root
        self._update_overview_marker()
        return self._overview_camera_path

    def setup_review_capture(self, layout: str) -> None:
        """Attach private RGB capture only when recording was explicitly enabled."""
        if layout == 'front_overview' and self._review_overview_sensor is None:
            from isaacsim.sensors.camera import Camera
            if self._overview_camera is None:
                self.setup_overview()
            self._review_overview_sensor = Camera(prim_path=self._overview_camera_path, resolution=(620, 420), frequency=-1)
            self._review_overview_sensor.initialize(attach_rgb_annotator=True)

    def capture_review_frames(self, layout: str) -> dict:
        """Read rendered pixels without actions, teleportation or Agent exposure."""
        front = self.camera.get_rgb()
        if front is None or not getattr(front, 'size', 0):
            raise RuntimeError('front review RGB frame unavailable')
        result = {'front': front.copy()}
        if layout == 'front_overview':
            if self._review_overview_sensor is None:
                raise RuntimeError('private overview capture was not initialized')
            overview = self._review_overview_sensor.get_rgb()
            if overview is None or not getattr(overview, 'size', 0):
                raise RuntimeError('overview review RGB frame unavailable')
            result['overview'] = overview.copy()
        return result

    def _scene_xy_bounds(self) -> tuple[float, float, float, float, float, float]:
        """Return complete scene bounds from metadata, then USD, then grid."""
        from pxr import Usd, UsdGeom

        if self._metadata_bounds is not None:
            return self._metadata_bounds

        try:
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                                      useExtentsHint=True)
            bounds = cache.ComputeWorldBound(self.stage.GetPseudoRoot()).GetRange()
            minimum, maximum = bounds.GetMin(), bounds.GetMax()
            values = tuple(float(v) for v in (*minimum, *maximum))
            if all(math.isfinite(v) for v in values) and values[3] > values[0] and values[4] > values[1]:
                return values
        except Exception:
            pass
        extent_x = float(self._static.shape[1] * self._resolution) if self._static is not None else 10.0
        extent_y = float(self._static.shape[0] * self._resolution) if self._static is not None else 10.0
        origin_x, origin_y = (float(v) for v in (self._origin or [0.0, 0.0]))
        return (origin_x, origin_y, float(self._floor_height), origin_x + extent_x,
                origin_y + extent_y, float(self._floor_height + 3.0))

    @staticmethod
    def _bounds_from_metadata(metadata: dict[str, Any]):
        """Union every authored object AABB and room boundary polygon."""
        points: list[list[float]] = []
        for entity in metadata.get("objects", []):
            aabb = entity.get("geometry", {}).get("world_aabb", {})
            if aabb.get("min") and aabb.get("max"):
                points.extend([aabb["min"], aabb["max"]])
        for room in metadata.get("rooms", []):
            points.extend([[point[0], point[1], room.get("floor_height", 0.0)]
                           for point in room.get("boundary_polygon", [])])
        if not points:
            return None
        values = [[float(value) for value in point[:3]] for point in points]
        return (min(point[0] for point in values), min(point[1] for point in values),
                min(point[2] for point in values), max(point[0] for point in values),
                max(point[1] for point in values), max(point[2] for point in values))

    def _update_overview_marker(self) -> None:
        if self._overview_marker is None:
            return
        from pxr import Gf
        position = Gf.Vec3d(float(self._agent_position[0]), float(self._agent_position[1]),
                            float(self._floor_height + 0.12))
        api = __import__("pxr.UsdGeom", fromlist=["XformCommonAPI"]).XformCommonAPI(
            self._overview_marker.GetPrim())
        api.SetTranslate(position)
        api.SetRotate(Gf.Vec3f(0.0, 0.0, math.degrees(self._yaw)))

    def apply_state(self, state: dict[str, Any]) -> None:
        """Apply a composed session state without recreating the stage."""
        self._objects = deepcopy(state.get("objects", {}))
        self._initial_state = deepcopy(state)
        self._set_all_object_positions()
        self._restore_cabinet_state()
        self._restore_door_state()

    def runtime_snapshot(self) -> dict[str, Any]:
        """Return mutable runtime state that must survive session boundaries."""
        return {
            "objects": deepcopy(self._objects),
            "agent_pose": self.get_agent_pose(),
            "held_object": self._held_object,
            "door_open": sorted(self._door_open),
            "yaw": float(self._yaw),
            "pitch": float(self._pitch),
            "reset_position": self._safe_position.tolist(),
            "reset_yaw": float(self._safe_yaw),
            "reset_pitch": float(self._safe_pitch),
        }

    def restore_navigation_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore a navigation transaction, including doors, occupancy and pose.

        Manipulation checkpoints require physics/joint state and are deliberately
        unsupported here; the Builder admits only visit and cabinet access tasks.
        """
        if snapshot.get('held_object'):
            raise ValueError('navigation checkpoint cannot contain a held object')
        self.apply_world_state(snapshot, preserve_runtime=False)
        self._pitch = float(snapshot['pitch'])
        self.set_agent_pose(snapshot['agent_pose'], update_reset_pose=False)
        self._safe_position = self._np.array(snapshot.get('reset_position', self._safe_position), dtype=float)
        self._safe_yaw = float(snapshot.get('reset_yaw', self._safe_yaw))
        self._safe_pitch = float(snapshot.get('reset_pitch', self._safe_pitch))
        self._last_action_feedback = None
        self._cabinet_slices = None

    def apply_world_state(self, state: dict[str, Any], *, preserve_runtime: bool = True) -> None:
        """Apply logical state while preserving continuous runtime details."""
        snapshot = self.runtime_snapshot() if preserve_runtime else {}
        self._objects = deepcopy(state.get("objects", {}))
        if preserve_runtime:
            for object_id, previous in snapshot.get('objects', {}).items():
                if object_id in self._objects and 'cabinet_open' in previous:
                    self._objects[object_id]['cabinet_open'] = previous['cabinet_open']
            for object_id in snapshot.get("door_open", []):
                if object_id in self._objects:
                    self._objects[object_id]["door_open"] = True
        self._initial_state = deepcopy(state)
        self._set_all_object_positions()
        self._restore_cabinet_state()
        self._restore_door_state()
        held = snapshot.get("held_object") if preserve_runtime else None
        if held in self._objects and self._objects[held].get('held', True):
            self._held_object = str(held)
            self._objects[self._held_object]["held"] = True
            self._set_kinematic(self._held_object, True)
            self._follow_held_object()
        else:
            self._held_object = None
        self._refresh_vlm_navigation()

    def _refresh_vlm_navigation(self, *, measured_state=None) -> None:
        """Keep occupancy consistent with actual moved/held objects in VLM runs."""
        if not getattr(self, '_environment_setup', None):
            return

        from roboodyssey.contracts.raster import derive_navigation
        # Collision and scoring must rasterize the same measured geometry.
        # Authored metadata can differ at a cell boundary even after an exact
        # USD placement (float mesh extents versus double transforms).
        measured = (measured_state if measured_state is not None else self.runtime_state_v5())['objects']
        self._collision_geometry = {oid: obj['geometry'] for oid, obj in measured.items()}
        objects = [obj for obj in measured.values()
                   if not obj.get('held') and obj['object_id'] != self._held_object]
        if getattr(self, '_archived_collision', None) is None:
            grid = derive_navigation(self._metadata['rooms'], objects, resolution=self._resolution,
                                     robot_radius=float(self._navigation['robot_radius']),
                                     environment_setup=self._environment_setup)
        else:
            from ..contracts.raster import _inflate_occupancy
            articulated = {obj['object_id'] for obj in objects if obj.get('cabinet_open')}
            static, dynamic = self._archived_collision.layers(
                [obj for obj in objects if obj['object_id'] not in articulated])
            if articulated:
                from pxr import Usd, UsdGeom, UsdPhysics
                from ..contracts.raster import _mark_aabb
                boxes = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
                for oid in articulated:
                    for prim in Usd.PrimRange(self._prim(oid)):
                        if (not prim.HasAPI(UsdPhysics.CollisionAPI)
                                or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False):
                            continue
                        bounds = boxes.ComputeWorldBound(prim).ComputeAlignedRange()
                        low, high = list(bounds.GetMin()), list(bounds.GetMax())
                        if high[2] <= self._floor_height + .05 or low[2] >= self._floor_height + self.config.camera_height:
                            continue
                        _mark_aabb(dynamic, (low, high), self._origin, self._resolution, 0)
            grid = dict(static_base_occupancy=static, dynamic_occupancy=dynamic,
                        static_occupancy=_inflate_occupancy(static,
                            self._archived_collision.radius, self._resolution))
        for key in ('static_occupancy', 'static_base_occupancy', 'dynamic_occupancy'):
            self._navigation[key] = self._np.asarray(grid[key], dtype=self._np.uint8)
        self._static = self._navigation['static_occupancy']
        self._static_base = self._navigation['static_base_occupancy']
        self._dynamic = self._navigation['dynamic_occupancy']
        self._dynamic_base = self._dynamic.copy()

    def _restore_door_state(self) -> None:
        if getattr(self, '_environment_setup', None):

            from roboodyssey.contracts.doors import apply_open_doors, verify_open_doors
            apply_open_doors(self.stage, self._environment_setup)
            verify_open_doors(self.stage, self._environment_setup)
            self._door_open = {d['object_id'] for d in self._environment_setup['doors']}
            for oid in self._door_open:
                self._objects[oid]['door_open'] = True
            return
        desired = {str(object_id) for object_id, entity in self._objects.items()
                   if str(entity.get("category", "")).lower() == "door"
                   and bool(entity.get("door_open", False))}
        for object_id in list(self._door_open - desired):
            self._set_door_open(object_id, False)
        for object_id in sorted(desired - self._door_open):
            self._set_door_open(object_id, True)

    def runtime_state(self) -> dict[str, Any]:
        return {"schema_version": 1, "objects": deepcopy(self._objects),
                "held_object": self._held_object,
                "door_open": sorted(self._door_open),
                "agent_pose": self.get_agent_pose()}

    def runtime_state_v5(self):
        from .request_evidence import runtime_state
        return runtime_state(self)

    def observe_with_evidence(self, requirements):
        from .request_evidence import observe
        return observe(self, requirements)

    def apply_mutation_v5(self, prepared):
        from .request_evidence import apply_mutation
        apply_mutation(self, prepared)

    def set_task(self, task: dict[str, Any]) -> None:
        self._active_task = dict(task)

    def set_agent_pose(self, pose: dict[str, Any], *, update_reset_pose: bool = True) -> None:
        position = pose.get("position")
        if position is not None:
            self._agent_position = self._np.array(position, dtype=float)
            if update_reset_pose:
                self._safe_position = self._agent_position.copy()
        orientation = pose.get("orientation")
        if orientation is not None:
            self._yaw = _quat_to_yaw(orientation)
            if update_reset_pose:
                self._safe_yaw = self._yaw
                self._safe_pitch = self._pitch
        self._author_camera_pose()
        self._update_overview_marker()

    def _set_all_object_positions(self) -> None:
        for object_id, entity in self._objects.items():
            position = entity.get("pose", {}).get("position")
            if position is not None:
                self._set_object_world_position(object_id, position)

    def _prim(self, object_id: str):
        prim_path = self._prim_paths.get(object_id)
        if not prim_path:
            raise KeyError(f"object has no prim_path: {object_id}")
        prim = self.stage.GetPrimAtPath(prim_path)
        if not prim:
            raise KeyError(f"object prim not found: {object_id} ({prim_path})")
        return prim

    def _set_object_world_position(self, object_id: str, position: Any) -> None:
        from pxr import Gf, UsdGeom
        prim = self._prim(object_id)
        xform = UsdGeom.Xformable(prim)
        matrix = xform.ComputeLocalToWorldTransform(0)
        matrix.SetTranslateOnly(Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])))
        parent = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0) if prim.GetParent() else Gf.Matrix4d(1.0)
        xform.MakeMatrixXform().Set(matrix * parent.GetInverse())
        if object_id in self._objects:
            self._objects[object_id].setdefault("pose", {})["position"] = [float(v) for v in position]

    def _get_object_world_position(self, object_id: str):
        from pxr import UsdGeom
        matrix = UsdGeom.Xformable(self._prim(object_id)).ComputeLocalToWorldTransform(0)
        value = matrix.ExtractTranslation()
        return self._np.array([float(value[0]), float(value[1]), float(value[2])], dtype=float)

    def _author_camera_pose(self) -> None:
        self.camera.set_world_pose(
            position=self._agent_position,
            orientation=_camera_quaternion(self._yaw, self._pitch),
            camera_axes="world",
        )
        body = getattr(self, "_robot_body", None)
        if body is not None:
            body.sync(self._agent_position, self._yaw)

    def get_agent_pose(self) -> dict[str, Any]:
        return {"position": self._agent_position.tolist(), "orientation": _yaw_quaternion(self._yaw),
                "yaw_degrees": math.degrees(self._yaw), "pitch_degrees": math.degrees(self._pitch)}

    def get_camera_pose(self) -> dict[str, Any]:
        """Return the rendered camera pose in ROS quaternion order (x,y,z,w).

        The benchmark's public ``pose`` is a navigation/base pose and keeps a
        yaw-only quaternion for navigation. RGB-D consumers need the
        orientation of the actual render camera, including look pitch.
        """
        w, x, y, z = _camera_quaternion(self._yaw, self._pitch)
        return {
            "position": self._agent_position.tolist(),
            "orientation": [x, y, z, w],
            "yaw_degrees": math.degrees(self._yaw),
            "pitch_degrees": math.degrees(self._pitch),
        }

    def _cell(self, position: Any) -> tuple[int, int]:
        return (int(math.floor((float(position[0]) - float(self._origin[0])) / self._resolution)),
                int(math.floor((float(position[1]) - float(self._origin[1])) / self._resolution)))

    def evaluation_navigation(self) -> dict[str, Any]:
        """Private task-start map for reproducible CPU efficiency scoring."""
        static = self._static_base if self._static_base is not None else self._static
        dynamic = self._dynamic.copy()
        # Match _walkable: open doors mask dynamic occupancy, never static walls.
        for object_id in self._door_open:
            for x, y in self._door_cells.get(object_id, ()):
                dynamic[y, x] = 0
        blocked = (static != 0) | (dynamic != 0)
        snapshot = {'blocked': blocked.copy(), 'origin': self._origin.copy(),
                    'resolution': self._resolution, 'radius': float(self.config.robot_radius)}
        if self._held_object:
            # A carried object's larger footprint is checked only against
            # closed doors, separately from the avatar's wall clearance.
            doors = self._np.zeros_like(blocked)
            for object_id, cells in self._door_cells.items():
                if object_id not in self._door_open:
                    for x, y in cells:
                        doors[y, x] = True
            snapshot.update(door_blocked=doors, carried_radius=self._collision_radius())
        return snapshot

    def evaluation_arrival(self, goals) -> dict[str, Any]:
        """Private obstacle evidence for success, planning and CPU replay."""
        snapshot = self.evaluation_navigation()
        if not getattr(self, '_environment_setup', None):
            # Older backends provide only combined occupancy. Keep every
            # obstacle; never erase the target AABB from that combined map.
            return snapshot
        from roboodyssey.contracts.raster import derive_arrival_navigation
        state = self.runtime_state_v5()
        objects = [obj for obj in state['objects'].values()
                   if not obj.get('held') and obj['object_id'] != self._held_object]
        targets = [g['target']['object_ids'][0] for g in goals
                   if g['goal_kind'] in {'visit', 'establish_place'}]
        from .arrival_slices import CabinetSlices
        slices = getattr(self, '_cabinet_slices', None)
        if slices is None and getattr(self, 'stage', None) is not None:
            slices = self._cabinet_slices = CabinetSlices(self.stage, self._prim_paths, state['objects'], snapshot)
        arrival = derive_arrival_navigation(
            self._metadata['rooms'], objects, targets, resolution=self._resolution,
            robot_radius=float(self.config.robot_radius),
            environment_setup=self._environment_setup, cabinet_slices=slices.at if slices is not None else None)
        if (not self._np.allclose(arrival['origin'], snapshot['origin'])
                or (getattr(self, '_archived_collision', None) is None
                    and not self._np.array_equal(arrival['blocked'], snapshot['blocked']))):
            raise ValueError('arrival geometry differs from actual collision occupancy')
        for goal in goals:
            if goal['success_criteria'].get('cabinet_action'):
                oid = goal['target']['object_ids'][0]
                if getattr(self, '_archived_collision', None) is not None:
                    layers = self._archived_collision.layers([obj for obj in objects if obj['object_id'] != oid])
                    arrival['target_blocked'][oid] = self._np.logical_or(*layers)
        snapshot['target_blocked'] = arrival['target_blocked']
        return snapshot

    def evaluation_transfer(self, goals) -> dict[str, Any]:
        """Freeze actual interaction origins, room labels and removable occupancy."""
        from ..evaluation.transfer import TRANSFER_POLICY

        from roboodyssey.contracts.raster import derive_navigation
        if len(goals) != 1 or goals[0]['goal_kind'] != 'transfer':
            raise ValueError('transfer reference requires a single transfer request')
        if not getattr(self, '_environment_setup', None):
            raise ValueError('transfer reference requires the verified all-open-doors scene policy')
        state = self.runtime_state_v5()
        oid = goals[0]['target']['object_ids'][0]
        box = self._objects[oid]['geometry']['world_aabb']
        objects = [obj for key, obj in state['objects'].items() if key != oid and not obj.get('held')]
        base = derive_navigation(self._metadata['rooms'], objects, resolution=self._resolution,
            robot_radius=float(self.config.robot_radius), environment_setup=self._environment_setup)
        if (not self._np.array_equal(base['room_labels'], self._room_labels)
                or base['room_ids'] != self._room_ids or not self._np.allclose(base['origin_xy'], self._origin)):
            raise ValueError('transfer room raster does not match the actual environment')
        layers = (self._archived_collision.layers(objects)
                  if getattr(self, '_archived_collision', None) is not None
                  else (base['static_base_occupancy'], base['dynamic_occupancy']))
        return {'navigation': self.evaluation_navigation(),
            'base_blocked': self._np.logical_or(*layers),
            'room_labels': self._room_labels.copy(),
            'metadata': {'reference_version': TRANSFER_POLICY['reference_version'],
                **deepcopy(AVATAR_INTERACTION), 'move_step_m': float(self.config.move_step),
                'placement_height_m': float(box['max'][2]-box['min'][2]),
                'placement_floor_m': float(self._floor_height), 'floor_heights': state['floor_heights'],
                'room_ids': list(self._room_ids), 'pickable_ids': sorted(self._pickable),
                'target_id': oid, 'initial_state': state}}

    def _collision_radius(self) -> float:
        """Return the footprint radius for the avatar and any carried object.

        Pick/place is represented by a kinematic object that follows the
        avatar. Treating only the avatar as the swept body lets a large item
        (for example a computer) clip through a closed doorway even though the
        avatar itself is collision checked. A conservative circular radius
        from the carried object's world AABB keeps the high-level sweep
        physically consistent without depending on PhysX contact callbacks.
        """
        radius = max(0.0, float(self.config.robot_radius))
        if self._held_object:
            measured = getattr(self, '_collision_geometry', {}).get(self._held_object)
            bounds = (measured or self._objects.get(self._held_object, {}).get("geometry", {})).get("world_aabb", {})
            minimum, maximum = bounds.get("min"), bounds.get("max")
            if minimum and maximum and len(minimum) >= 2 and len(maximum) >= 2:
                extent_x = max(0.0, float(maximum[0]) - float(minimum[0]))
                extent_y = max(0.0, float(maximum[1]) - float(minimum[1]))
                radius = max(radius, 0.5 * math.hypot(extent_x, extent_y))
        return radius

    def _walkable(self, position: Any) -> bool:
        """Return whether the agent's 2-D circular footprint is collision-free."""
        static = self._static_base if self._static_base is not None else self._static
        if static is None or self._dynamic is None:
            return False
        radius = max(0.0, float(self.config.robot_radius))
        center_x, center_y = float(position[0]), float(position[1])
        min_x = int(math.floor((center_x - radius - float(self._origin[0])) / self._resolution))
        max_x = int(math.floor((center_x + radius - float(self._origin[0])) / self._resolution))
        min_y = int(math.floor((center_y - radius - float(self._origin[1])) / self._resolution))
        max_y = int(math.floor((center_y + radius - float(self._origin[1])) / self._resolution))
        height, width = static.shape
        for cell_y in range(min_y, max_y + 1):
            for cell_x in range(min_x, max_x + 1):
                if cell_x < 0 or cell_y < 0 or cell_x >= width or cell_y >= height:
                    return False
                door_cell_open = any(
                    object_id in self._door_open and (cell_x, cell_y) in cells
                    for object_id, cells in self._door_cells.items())
                if not bool(static[cell_y, cell_x] or
                            (self._dynamic[cell_y, cell_x] and not door_cell_open)):
                    continue
                left = float(self._origin[0]) + cell_x * self._resolution
                right = left + self._resolution
                bottom = float(self._origin[1]) + cell_y * self._resolution
                top = bottom + self._resolution
                dx = max(left - center_x, 0.0, center_x - right)
                dy = max(bottom - center_y, 0.0, center_y - top)
                if dx * dx + dy * dy <= radius * radius:
                    return False
        return True

    def _carried_door_clear(self, position: Any) -> bool:
        """Check the carried item's footprint against closed door panels.

        The avatar's normal sweep remains responsible for static furniture and
        walls.  The carried item is checked separately against door cells so a
        pickup next to a desk does not become an impossible starting overlap,
        while a computer still cannot be swept through a closed doorway.
        """
        if not self._held_object:
            return True
        radius = self._collision_radius()
        center_x, center_y = float(position[0]), float(position[1])
        for object_id, cells in self._door_cells.items():
            if object_id in self._door_open:
                continue
            for cell_x, cell_y in cells:
                left = float(self._origin[0]) + cell_x * self._resolution
                right = left + self._resolution
                bottom = float(self._origin[1]) + cell_y * self._resolution
                top = bottom + self._resolution
                dx = max(left - center_x, 0.0, center_x - right)
                dy = max(bottom - center_y, 0.0, center_y - top)
                if dx * dx + dy * dy <= radius * radius:
                    return False
        return True

    def _nearest_walkable_position(self, position: Any, max_distance: float = 2.0) -> Any:
        """Snap an invalid authored start to the nearest collision-free cell center."""
        center_x, center_y = self._cell(position)
        limit = max(1, int(math.ceil(max_distance / self._resolution)))
        candidates = []
        for dy in range(-limit, limit + 1):
            for dx in range(-limit, limit + 1):
                cell_x, cell_y = center_x + dx, center_y + dy
                candidate = self._np.array([
                    float(self._origin[0]) + (cell_x + 0.5) * self._resolution,
                    float(self._origin[1]) + (cell_y + 0.5) * self._resolution,
                    float(position[2]),
                ], dtype=float)
                distance = float(self._np.linalg.norm(candidate[:2] - self._np.asarray(position)[:2]))
                if distance <= max_distance and self._walkable(candidate):
                    candidates.append((distance, cell_y, cell_x, candidate))
        if not candidates:
            raise RuntimeError(
                f"no collision-free agent start within {max_distance:.2f} m of "
                f"{self._np.asarray(position).tolist()}"
            )
        return min(candidates, key=lambda item: item[:3])[3]

    def _nearest_door(self, max_distance: float = 1.25) -> tuple[str, float] | None:
        candidates = []
        for object_id in self._door_cells:
            entity = self._objects.get(object_id, {})
            bounds = entity.get("geometry", {}).get("world_aabb", {})
            minimum, maximum = bounds.get("min"), bounds.get("max")
            if not minimum or not maximum:
                continue
            x, y = self._agent_position[:2]
            dx = max(float(minimum[0]) - x, 0.0, x - float(maximum[0]))
            dy = max(float(minimum[1]) - y, 0.0, y - float(maximum[1]))
            distance = math.hypot(dx, dy)
            if distance <= max_distance:
                candidates.append((distance, object_id))
        if not candidates:
            return None
        distance, object_id = min(candidates)
        return object_id, distance

    def _door_passage_connected(self, object_id: str) -> bool:
        """Check that a circular footprint can cross an opened doorway locally."""
        entity = self._objects.get(object_id, {})
        bounds = entity.get("geometry", {}).get("world_aabb", {})
        minimum, maximum = bounds.get("min"), bounds.get("max")
        if not minimum or not maximum or self._resolution <= 0:
            return False
        # The thin AABB axis is the direction through the doorway.  Search a
        # padded local window and connect free cell centres with 4-neighbour
        # motion; _walkable applies the exact circular footprint test.
        extents = [float(maximum[i]) - float(minimum[i]) for i in (0, 1)]
        axis = 0 if extents[0] <= extents[1] else 1
        padding = max(1.0, 8.0 * self._resolution)
        x0 = max(0, int(math.floor((float(minimum[0]) - padding - self._origin[0]) / self._resolution)))
        x1 = min(self._static_base.shape[1] - 1,
                 int(math.ceil((float(maximum[0]) + padding - self._origin[0]) / self._resolution)))
        y0 = max(0, int(math.floor((float(minimum[1]) - padding - self._origin[1]) / self._resolution)))
        y1 = min(self._static_base.shape[0] - 1,
                 int(math.ceil((float(maximum[1]) + padding - self._origin[1]) / self._resolution)))
        if x0 > x1 or y0 > y1:
            return False
        free: set[tuple[int, int]] = set()
        for cell_y in range(y0, y1 + 1):
            for cell_x in range(x0, x1 + 1):
                position = [self._origin[0] + (cell_x + .5) * self._resolution,
                            self._origin[1] + (cell_y + .5) * self._resolution,
                            self._agent_position[2]]
                if self._walkable(position):
                    free.add((cell_x, cell_y))
        if not free:
            return False
        low = min(cell[axis] for cell in free)
        high = max(cell[axis] for cell in free)
        starts = {cell for cell in free if cell[axis] == low}
        goals = {cell for cell in free if cell[axis] == high}
        frontier = list(starts)
        visited = set(starts)
        while frontier:
            cell = frontier.pop()
            if cell in goals:
                return True
            for delta in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbour = (cell[0] + delta[0], cell[1] + delta[1])
                if neighbour in free and neighbour not in visited:
                    visited.add(neighbour)
                    frontier.append(neighbour)
        return False

    def _author_cabinet_state(self, object_id, opened):
        """Restore door transforms without performing an agent interaction."""
        from pxr import Usd, UsdGeom, UsdPhysics
        from ..contracts.doors import cabinet_open_transforms
        entity = self._objects[object_id]
        records = entity.get('physics', {}).get('joints', [])
        root = str(self._prim(object_id).GetPath())
        rest = getattr(self, '_cabinet_rest', {})
        if object_id not in rest:
            poses = cabinet_open_transforms(self.stage, root, records)
            if not poses:
                return False
            cache = UsdGeom.XformCache()
            rest[object_id] = {
                path: (cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path)), matrix)
                for path, matrix in poses.items()
            }
            self._cabinet_rest = rest
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for record in records:
                if record['prim_path'].startswith(root + '/doors/'):
                    joint = UsdPhysics.Joint(self.stage.GetPrimAtPath(record['prim_path']))
                    if joint:
                        joint.CreateJointEnabledAttr(False)
            for path, matrices in rest[object_id].items():
                prim = self.stage.GetPrimAtPath(path)
                body = UsdPhysics.RigidBodyAPI(prim)
                if body:
                    body.CreateKinematicEnabledAttr(True)
                xform = UsdGeom.Xformable(prim)
                parent_world = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0)
                xform.MakeMatrixXform().Set(matrices[int(opened)] * parent_world.GetInverse())
                xform.SetResetXformStack(False)
        self._cabinet_slices = None
        return True

    def _restore_cabinet_state(self):
        for oid, entity in self._objects.items():
            if entity.get('cabinet_open') or oid in getattr(self, '_cabinet_rest', {}):
                if not self._author_cabinet_state(oid, bool(entity.get('cabinet_open'))):
                    raise ValueError('cannot restore cabinet door geometry: ' + oid)

    def _cabinet_interaction_reachable(self, object_id, goal):
        from ..evaluation.navigation import GoalRegion, GridDistance
        grid = GridDistance(**self.evaluation_arrival([goal]))
        return GoalRegion(grid, goal).reached(self._agent_position)

    def _set_cabinet_open(self, object_id, opened):
        entity = self._objects[object_id]
        action = 'open' if opened else 'close'
        bounds = entity['geometry']['world_aabb']
        point = self._agent_position[:2]
        nearest = self._np.clip(point, bounds['min'][:2], bounds['max'][:2])
        if self._np.linalg.norm(point-nearest) > self.config.cabinet_interaction_distance_m:
            return dict(success=False, action=action, reason='cabinet_out_of_reach')
        # Distance alone would allow interacting through an adjacent wall.
        interaction_goal = {
            'goal_kind': 'visit', 'target': {'object_ids': [object_id]},
            'success_criteria': {'cabinet_action': action,
                                 'position_tolerance_m': self.config.cabinet_interaction_distance_m},
            'expected_outcome': {'target_geometry': {'world_aabb_xy': bounds}},
        }
        if not self._cabinet_interaction_reachable(object_id, interaction_goal):
            return dict(success=False, action=action, reason='cabinet_approach_blocked',
                        object_id=object_id)
        if bool(entity.get('cabinet_open', False)) == opened:
            return dict(success=True, action=action, reason='already_open' if opened else 'already_closed',
                        object_id=object_id, cabinet_open=opened, interaction_reachable=True)
        saved_layer = self.stage.GetSessionLayer().ExportToString()
        old_state = entity.get('cabinet_open', False)
        had_state = 'cabinet_open' in entity
        if not self._author_cabinet_state(object_id, opened):
            return dict(success=False, action=action, reason='cabinet_has_no_supported_doors')
        entity['cabinet_open'] = opened
        self._cabinet_slices = None
        try:
            self._refresh_vlm_navigation()
            if not self._walkable(self._agent_position):
                raise ValueError('cabinet_motion_blocks_robot')
            from ..evaluation.navigation import GridDistance
            if not getattr(self, 'native_navigation_enabled', False) and not GridDistance(**self.evaluation_navigation()).walkable(self._agent_position):
                raise ValueError('cabinet_motion_blocks_scoring_pose')
        except Exception as error:
            self.stage.GetSessionLayer().ImportFromString(saved_layer)
            if had_state:
                entity['cabinet_open'] = old_state
            else:
                entity.pop('cabinet_open', None)
            self._cabinet_slices = None
            self._refresh_vlm_navigation()
            return dict(success=False, action=action, reason='cabinet_motion_or_map_update_failed',
                        object_id=object_id, cabinet_open=old_state, detail=str(error))
        return dict(success=True, action=action, reason='opened' if opened else 'closed',
                    object_id=object_id, cabinet_open=opened, interaction_reachable=True)

    def _set_door_open(self, object_id: str, opened: bool) -> dict[str, Any]:
        if object_id not in self._door_cells:
            return {"success": False, "action": "open" if opened else "close",
                    "reason": "unknown_door", "object_id": object_id, "collision": False}
        if opened and object_id in self._door_open:
            return {"success": True, "action": "open", "reason": "already_open",
                    "object_id": object_id, "collision": False, "door_open": True,
                    "passable": self._door_passable.get(object_id, False)}
        if not opened and object_id not in self._door_open:
            return {"success": True, "action": "close", "reason": "already_closed",
                    "object_id": object_id, "collision": False, "door_open": False}
        self._door_open = (self._door_open | {object_id}) if opened else (self._door_open - {object_id})
        self._dynamic = self._dynamic_base.copy()
        for door_id in self._door_open:
            for x, y in self._door_cells.get(door_id, set()):
                self._dynamic[y, x] = 0
        self._door_passable[object_id] = self._door_passage_connected(object_id) if opened else False
        entity = self._objects.get(object_id)
        if entity is not None:
            entity["door_open"] = opened
        # Rotate each leaf around its own vertical hinge.  The leaf prim is
        # rotated as a whole, so all attached panels/handles follow it; the
        # frame/body remains fixed.  Existing revolute-joint metadata is used
        # when available.  Some assets incorrectly encode a double hinged door
        # as two prismatic joints, so those leaves receive a geometric hinge
        # inferred from their outer edge.
        try:
            from pxr import Gf, Usd, UsdGeom
            root = self._prim(object_id)
            leaves = [prim for prim in root.GetChildren()
                      if str(prim.GetName()).lower() in {"door_1", "door_2"}]
            if not leaves:
                leaves = [prim for prim in root.GetChildren()
                          if str(prim.GetName()).lower().startswith("door_")]
            root_world = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0)
            root_range = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                                            [UsdGeom.Tokens.default_],
                                            useExtentsHint=True).ComputeWorldBound(root).GetRange()
            root_center = root_range.GetMidpoint()
            root_extent = root_range.GetSize()
            major_axis = 0 if root_extent[0] >= root_extent[1] else 1
            leaf_states: dict[str, dict[str, Any]] = {}
            for leaf in leaves:
                path = str(leaf.GetPath())
                xform = UsdGeom.Xformable(leaf)
                if path not in self._door_visual_rest:
                    local = xform.GetLocalTransformation()
                    local_matrix = local[0] if isinstance(local, tuple) else local
                    leaf_world = xform.ComputeLocalToWorldTransform(0)
                    leaf_range = UsdGeom.BBoxCache(
                        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_],
                        useExtentsHint=True).ComputeWorldBound(leaf).GetRange()
                    leaf_center = leaf_range.GetMidpoint()
                    hinge_world = None
                    for joint in leaf.GetChildren():
                        if "revolute" not in str(joint.GetName()).lower():
                            continue
                        value = joint.GetAttribute("physics:localPos0").Get()
                        if value is not None:
                            hinge_world = root_world.Transform(
                                Gf.Vec3d(float(value[0]), float(value[1]), float(value[2])))
                            break
                    if hinge_world is None:
                        # Infer the outer hinge edge for assets whose joints
                        # are authored as prismatic constraints.
                        hinge_coords = [float(leaf_center[0]), float(leaf_center[1]),
                                        float(leaf_center[2])]
                        if major_axis == 0:
                            hinge_coords[0] = (float(leaf_range.GetMin()[0])
                                               if leaf_center[0] < root_center[0]
                                               else float(leaf_range.GetMax()[0]))
                        else:
                            hinge_coords[1] = (float(leaf_range.GetMin()[1])
                                               if leaf_center[1] < root_center[1]
                                               else float(leaf_range.GetMax()[1]))
                        hinge_world = Gf.Vec3d(*hinge_coords)
                    side = -1.0 if (leaf_center[major_axis] >= root_center[major_axis]) else 1.0
                    self._door_visual_rest[path] = {
                        "local": local_matrix,
                        "world": leaf_world,
                        "hinge_world": hinge_world,
                        "open_degrees": float(self.config.door_open_angle_degrees) * side,
                    }
                state = self._door_visual_rest[path]
                leaf_states[path] = state
                if opened:
                    pivot = Gf.Matrix4d(1.0)
                    pivot.SetTranslate(state["hinge_world"])
                    inverse = Gf.Matrix4d(1.0)
                    hinge = state["hinge_world"]
                    inverse.SetTranslate(Gf.Vec3d(-float(hinge[0]), -float(hinge[1]),
                                                   -float(hinge[2])))
                    rotation = Gf.Matrix4d(1.0)
                    rotation.SetRotate(Gf.Rotation(
                        Gf.Vec3d(0.0, 0.0, 1.0), state["open_degrees"]))
                    parent = leaf.GetParent()
                    parent_world = (UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0)
                                    if parent and parent.IsValid() else Gf.Matrix4d(1.0))
                    opened_world = pivot * rotation * inverse * state["world"]
                    xform.MakeMatrixXform().Set(opened_world * parent_world.GetInverse())
                else:
                    xform.MakeMatrixXform().Set(state["local"])

            # Handles are often authored as sibling prims rather than children
            # of the moving door leaf.  Follow their physics fixed/revolute
            # joints (body0 -> door_N) and apply the same hinge transform to
            # the top-level attachment, preserving its own local geometry.
            leaf_paths = set(leaf_states)
            for candidate in root.GetChildren():
                candidate_path = str(candidate.GetPath())
                if candidate_path in leaf_paths or str(candidate.GetName()).lower() in {
                    "body", "looks", "meshs"
                }:
                    continue
                owner = None
                for descendant in Usd.PrimRange(candidate):
                    relationship = descendant.GetRelationship("physics:body0")
                    if not relationship:
                        continue
                    targets = {str(target) for target in relationship.GetTargets()}
                    owner = next((path for path in leaf_paths if path in targets), None)
                    if owner:
                        break
                if owner is None:
                    continue
                state = leaf_states[owner]
                xform = UsdGeom.Xformable(candidate)
                if candidate_path not in self._door_visual_rest:
                    local = xform.GetLocalTransformation()
                    local_matrix = local[0] if isinstance(local, tuple) else local
                    self._door_visual_rest[candidate_path] = {
                        "local": local_matrix,
                        "world": xform.ComputeLocalToWorldTransform(0),
                        "hinge_world": state["hinge_world"],
                        "open_degrees": state["open_degrees"],
                    }
                attachment = self._door_visual_rest[candidate_path]
                if opened:
                    pivot = Gf.Matrix4d(1.0)
                    pivot.SetTranslate(attachment["hinge_world"])
                    hinge = attachment["hinge_world"]
                    inverse = Gf.Matrix4d(1.0)
                    inverse.SetTranslate(Gf.Vec3d(-float(hinge[0]), -float(hinge[1]),
                                                   -float(hinge[2])))
                    rotation = Gf.Matrix4d(1.0)
                    rotation.SetRotate(Gf.Rotation(
                        Gf.Vec3d(0.0, 0.0, 1.0), attachment["open_degrees"]))
                    parent = candidate.GetParent()
                    parent_world = (UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(0)
                                    if parent and parent.IsValid() else Gf.Matrix4d(1.0))
                    opened_world = pivot * rotation * inverse * attachment["world"]
                    xform.MakeMatrixXform().Set(opened_world * parent_world.GetInverse())
                else:
                    xform.MakeMatrixXform().Set(attachment["local"])
        except Exception:
            pass
        return {"success": True, "action": "open" if opened else "close", "reason": "opened" if opened else "closed",
                "object_id": object_id, "collision": False, "door_open": opened,
                "passable": self._door_passable[object_id]}

    def _free_distance(self, start: Any, direction: Any, distance: float) -> float:
        """Find the first collision along a 2-D swept circular footprint."""
        distance = max(0.0, float(distance))
        if distance == 0.0:
            return 0.0
        sample = max(1e-3, min(float(self.config.collision_sample_step), self._resolution / 2.0))
        steps = max(1, int(math.ceil(distance / sample)))
        for index in range(1, steps + 1):
            travelled = min(distance, index * sample)
            candidate = self._np.asarray(start, dtype=float).copy()
            candidate[:2] += self._np.asarray(direction, dtype=float)[:2] * travelled
            if not self._walkable(candidate) or not self._carried_door_clear(candidate):
                return max(0.0, (index - 1) * sample)
        return distance

    def _room_at(self, position: Any) -> str | None:
        x, y = self._cell(position)
        if self._room_labels is None or y < 0 or x < 0 or y >= self._room_labels.shape[0] or x >= self._room_labels.shape[1]:
            return None
        label = int(self._room_labels[y, x])
        return self._room_ids[label - 1] if 1 <= label <= len(self._room_ids) else None

    def _follow_held_object(self) -> None:
        if not self._held_object:
            return
        forward = self._np.array([math.cos(self._yaw), math.sin(self._yaw), 0.0])
        right = self._np.array([-math.sin(self._yaw), math.cos(self._yaw), 0.0])
        offsets = AVATAR_INTERACTION['held_offset']
        position = self._agent_position + forward * offsets[0] + right * offsets[1] + self._np.array([0.0, 0.0, offsets[2]])
        self._set_object_world_position(self._held_object, position)
        self._objects[self._held_object]['room_id'] = self._room_at(position)
        self._objects[self._held_object]['support_object_id'] = None

    def _pick(self, action: dict[str, Any]) -> dict[str, Any]:
        object_id = str(action.get("object_id") or action.get("target") or "")
        if object_id not in self._objects and object_id:
            object_id = self._resolve_nearby_object(object_id, self._pickable) or object_id
        if not object_id:
            return {"success": False, "reason": "object_required", "object_id": ""}
        if object_id not in self._objects:
            return {"success": False, "reason": "unknown_object", "object_id": object_id}
        if object_id not in self._pickable:
            return {"success": False, "reason": "object_not_pickable", "object_id": object_id}
        if self._held_object is not None:
            return {"success": False, "reason": "already_holding", "object_id": self._held_object}
        distance = float(self._np.linalg.norm(self._get_object_world_position(object_id)[:2] - self._agent_position[:2]))
        if distance > AVATAR_INTERACTION['pick_radius_m']:
            return {"success": False, "reason": "object_out_of_reach", "object_id": object_id, "distance": distance}
        self._held_object = object_id
        self._objects[object_id]["held"] = True
        self._set_kinematic(object_id, True)
        for waypoint in action.get('_training_lift', ()):
            self._set_object_world_position(object_id, waypoint)
        self._follow_held_object()
        return {"success": True, "reason": "picked", "object_id": object_id, "held_object": object_id}

    def _resolve_nearby_object(self, query: str, allowed: set[str],
                               max_distance: float = 1.5) -> str | None:
        """Resolve an agent-supplied semantic label among physically reachable objects.

        This is an action affordance, not task supervision: it never consults
        the active task target or ground truth.
        """
        words = {part for part in __import__("re").split(r"[^a-z0-9]+", query.lower()) if part}
        if not words:
            return None
        candidates = []
        for object_id in allowed:
            entity = self._objects.get(object_id, {})
            category = str(entity.get("category", ""))
            label = f"{object_id} {category}".lower()
            score = sum(word in label for word in words)
            if score <= 0:
                continue
            distance = float(self._np.linalg.norm(
                self._get_object_world_position(object_id)[:2] - self._agent_position[:2]))
            if distance <= max_distance:
                candidates.append((-score, distance, object_id))
        return min(candidates)[2] if candidates else None

    def _place(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._held_object:
            return {"success": False, "reason": "not_holding"}
        object_id = self._held_object
        requested_room = str(action.get("room_id") or action.get("location") or "")
        room_id = self._room_at(self._agent_position)
        if room_id is None:
            return {"success": False, "reason": "agent_outside_room", "object_id": self._held_object}
        if requested_room and requested_room != room_id:
            return {"success": False, "reason": "agent_not_in_requested_room",
                    "object_id": self._held_object, "room_id": room_id}
        position = self._agent_position + self._np.array([math.cos(self._yaw), math.sin(self._yaw), 0.0]) * AVATAR_INTERACTION['place_offset_m']
        bounds = self._objects[object_id].get("geometry", {}).get("world_aabb", {})
        height = float(bounds.get("max", [0, 0, .1])[2]) - float(bounds.get("min", [0, 0, 0])[2])
        position[2] = self._floor_height + max(0.025, height / 2.0)
        self._set_object_world_position(object_id, position)
        self._objects[object_id]["room_id"] = room_id
        self._objects[object_id]['support_object_id'] = None
        self._objects[object_id]['placement_surface'] = 'floor'
        self._objects[object_id]["held"] = False
        self._set_kinematic(object_id, False)
        self._held_object = None
        return {"success": True, "reason": "placed", "object_id": object_id,
                "room_id": self._objects[object_id].get("room_id")}

    def step(self, action: dict[str, Any] | str):
        return self._apply_action(action, observe=True)

    def step_without_observation(self, action):
        # Preserve bridge callbacks when an external pose consumer is attached.
        return self._apply_action(action, observe=self._sensor_bridge is not None)

    def _apply_action(self, action, *, observe):
        action = {"action": action} if isinstance(action, str) else dict(action)
        name = str(action.get("action", "no_op"))
        info: dict[str, Any] = {"success": True, "action": name, "collision": False}
        before = self._agent_position.copy()
        if name in {"move_forward", "move_backward", "move_left", "move_right"}:
            requested_distance = max(0.0, float(action.get("distance", self.config.move_step)))
            distance = min(requested_distance, float(self.config.max_move_distance))
            forward = self._np.array([math.cos(self._yaw), math.sin(self._yaw), 0.0])
            right = self._np.array([-math.sin(self._yaw), math.cos(self._yaw), 0.0])
            if name == "move_forward":
                direction = forward
            elif name == "move_backward":
                direction = -forward
            elif name == "move_right":
                direction = right
            else:
                direction = -right
            free_distance = self._free_distance(self._agent_position, direction, distance)
            collision = free_distance + 1e-6 < distance
            executed_distance = distance
            if collision:
                # Never subtract more than the free travel before impact.  A
                # small collision distance must still leave the agent at the
                # last valid sample rather than collapsing to zero movement.
                backoff = min(float(self.config.collision_backoff),
                              max(0.0, free_distance - float(self.config.collision_sample_step)))
                executed_distance = max(0.0, free_distance - backoff)
                while executed_distance > 0.0:
                    candidate = self._agent_position + direction * executed_distance
                    if self._walkable(candidate):
                        break
                    executed_distance = max(0.0, executed_distance - float(self.config.collision_sample_step))
                if executed_distance > 0.0:
                    self._agent_position = self._agent_position + direction * executed_distance
                info.update(success=False, collision=True, reason="blocked",
                            partial=True, collision_distance=float(free_distance),
                            requested_distance=float(requested_distance))
            elif requested_distance > distance:
                self._agent_position = self._agent_position + direction * distance
                info.update(limited=True, reason="max_distance")
            else:
                self._agent_position = self._agent_position + direction * distance
            info["executed_distance"] = float(self._np.linalg.norm(self._agent_position[:2] - before[:2]))
        elif name in {"turn_left", "turn_right"}:
            requested_angle = float(action.get("angle_degrees", self.config.turn_step_degrees))
            angle = max(-float(self.config.max_turn_degrees),
                        min(float(self.config.max_turn_degrees), requested_angle))
            self._yaw += math.radians(angle) * (1.0 if name == "turn_left" else -1.0)
            info["angle_degrees"] = angle
        elif name in {"look_up", "look_down"}:
            angle = float(action.get("angle_degrees", self.config.turn_step_degrees))
            self._pitch += math.radians(angle) * (1.0 if name == "look_up" else -1.0)
            self._pitch = max(math.radians(-80), min(math.radians(80), self._pitch))
        elif name == "pick":
            info = self._pick(action)
        elif name == "place":
            info = self._place(action)
        elif name in {"open", "close"}:
            requested = str(action.get("object_id") or action.get("target") or "")
            if self._objects.get(requested, {}).get('category', '').casefold() == 'cabinet':
                info = self._set_cabinet_open(requested, name == "open")
            else:
                info = self._step_room_door(requested, name)
        elif name == "reset":
            self.reset()
            info.update(reason="reset", reset_applied=True, reset_pose=self.get_agent_pose())
        elif name != "no_op":
            info.update(success=False, reason=f"unsupported_action:{name}")
        self._author_camera_pose()
        self._update_overview_marker()
        self._follow_held_object()
        if name in {'pick', 'place'} and info.get('success'):
            self._refresh_vlm_navigation()
        if name != "reset":
            self._reset_applied = False
        self._last_action_feedback = deepcopy(info)
        import omni.kit.app
        import time
        started = time.monotonic()
        omni.kit.app.get_app().update()
        if hasattr(self, '_frame_profile'):
            self._frame_profile['kit_update_s'] += time.monotonic() - started
        return (self.observe() if observe else None), 0.0, False, False, info

    def _step_room_door(self, requested, name):
        if requested not in self._door_cells and requested:
            requested = self._resolve_nearby_object(
                requested, set(self._door_cells), max_distance=3.0) or requested
        if not requested:
            nearest = self._nearest_door()
            requested = nearest[0] if nearest else ""
        return self._set_door_open(requested, name == "open")

    def _set_kinematic(self, object_id: str, enabled: bool) -> None:
        from pxr import UsdPhysics
        body = UsdPhysics.RigidBodyAPI(self._prim(object_id))
        attribute = body.GetKinematicEnabledAttr()
        if not attribute:
            attribute = body.CreateKinematicEnabledAttr()
        attribute.Set(bool(enabled))

    def reset(self) -> None:
        self._agent_position = self._safe_position.copy()
        self._yaw = self._safe_yaw
        self._pitch = self._safe_pitch
        self._reset_applied = True
        self._author_camera_pose()
        self._update_overview_marker()

    def observe(self) -> dict[str, Any]:
        self._follow_held_object()
        images = {}
        rgb = self.camera.get_rgb()
        try:
            frame = self.camera.get_current_frame()
            depth = frame.get("distance_to_image_plane") if isinstance(frame, dict) else None
            if depth is not None:
                self._last_depth = depth
        except (AttributeError, RuntimeError):
            pass
        if rgb is not None:
            self._last_rgb = rgb
            images["front"] = rgb
        elif self._last_rgb is not None:
            images["front"] = self._last_rgb
        result: dict[str, Any] = {
            "images": images, "depth": self._last_depth, "pose": self.get_agent_pose(),
            "held_object": self._held_object,
            "action_feedback": deepcopy(self._last_action_feedback),
            "reset_applied": bool(self._reset_applied),
        }
        if self._sensor_bridge is not None:
            self._sensor_bridge.publish_pose(self.get_camera_pose())
        return result

    def capture_observation(self) -> dict[str, Any]:
        """Complete a fresh RGB-D render without advancing world physics.

        Called by the 2 Hz wall-clock sampler, always on Isaac's main thread.
        observe() alone may return the previous camera buffer after a move.
        """
        self._follow_held_object()
        if self.render_once() is None:
            raise RuntimeError('fresh observation render unavailable')
        frame = self.camera.get_current_frame()
        rgb = frame.get('rgba') if isinstance(frame, dict) else None
        if rgb is not None:
            rgb = rgb[..., :3]
        elif isinstance(frame, dict):
            rgb = frame.get('rgb')
        if rgb is None:
            raise RuntimeError('fresh observation has no corresponding RGB frame')
        observation = self.observe()
        observation['images'] = {'front': rgb}
        # Do not combine new RGB with depth cached from an earlier render.
        observation['depth'] = frame.get('distance_to_image_plane')
        self.observation_frame_id = getattr(self, 'observation_frame_id', 0) + 1
        return observation

    def try_observe(self) -> dict[str, Any] | None:
        try:
            value = self.observe()
        except Exception:
            return None
        return value if value.get("images") else None

    def state_changes(self, initial_state: dict[str, Any]) -> list[dict[str, Any]]:
        changes = []
        for object_id, before in initial_state.get("objects", {}).items():
            if object_id not in self._objects:
                continue
            after = self._objects[object_id]
            before_pos = before.get("pose", {}).get("position")
            after_pos = after.get("pose", {}).get("position")
            room_before = before.get("room_id")
            room_after = after.get("room_id")
            support_before = before.get("support_object_id")
            support_after = after.get("support_object_id")
            door_state_changed = before.get("door_open") != after.get("door_open")
            moved = before_pos and after_pos and any(abs(float(a) - float(b)) > 1e-3 for a, b in zip(before_pos, after_pos))
            if moved or room_before != room_after or support_before != support_after or door_state_changed:
                changes.append({"object_id": object_id,
                                "after": {"pose": dict(after.get("pose", {})), "room_id": room_after,
                                           "support_object_id": support_after,
                                           "door_open": after.get("door_open")},
                                "source": "high_level_action"})
        return changes

    def close(self) -> None:
        self._overview_window = None
        errors = []
        for attribute in ('_review_overview_sensor', '_sensor_bridge', 'camera'):
            resource = getattr(self, attribute, None)
            if resource is not None:
                try:
                    # Isaac Camera uses destroy(); bridges/wrappers use close().
                    release = getattr(resource, 'destroy', None) or resource.close
                    release()
                except Exception as exc:
                    errors.append(exc)
                finally:
                    setattr(self, attribute, None)
        if errors:
            raise RuntimeError('failed to close environment resources: ' + '; '.join(map(str, errors))) from errors[0]
