"""Isaac Sim application, scene setup and viewer integration for benchmark runs."""
from __future__ import annotations

from contextlib import suppress
from copy import deepcopy
from functools import partial
from inspect import signature
import hashlib
import json
import os
from pathlib import Path

from .dataset_loader import BenchmarkDataset
from ..viewer.viewport import _bind_viewport_camera, _place_viewport_window, _sync_viewer


def simulation_app(config=None, *, experience=None):
    """Start Kit using the launcher's app, cache and device contract when set.

    Imports stay lazy so CPU callers can validate inputs without loading Isaac.
    The ready pipe acknowledges the real constructor, never an elapsed timer.
    """
    settings = dict(config or {})
    threads = os.environ.get("BUILDER_ISAAC_CPU_THREADS")
    if threads is not None:
        if int(threads) < 1:
            raise ValueError("BUILDER_ISAAC_CPU_THREADS must be positive")
        settings["limit_cpu_threads"] = int(threads)
    extra = json.loads(os.environ.get("BUILDER_ISAAC_EXTRA_ARGS", "[]"))
    if not isinstance(extra, list) or any(not isinstance(value, str) for value in extra):
        raise ValueError("BUILDER_ISAAC_EXTRA_ARGS must be a JSON string array")
    if extra:
        settings["extra_args"] = [*settings.get("extra_args", []), *extra]
    selected = os.environ.get("BUILDER_PHYSICAL_GPU")
    if selected is not None:
        gpu = int(selected)
        if gpu < 0:
            raise ValueError("BUILDER_PHYSICAL_GPU must be nonnegative")
        # Vulkan uses the host index; a single-device CUDA mask uses local 0.
        physics = 0 if os.environ.get("CUDA_VISIBLE_DEVICES") == selected else gpu
        settings.update(active_gpu=gpu, physics_gpu=physics, multi_gpu=False)
    supplied = os.environ.get("BUILDER_ISAAC_EXPERIENCE")
    digest = os.environ.get("BUILDER_ISAAC_EXPERIENCE_SHA256")
    if supplied or digest or os.environ.get("SESSION_RUNTIME_PROVIDER") == "cpfs":
        if not supplied or not digest:
            raise ValueError("launcher experience path and SHA256 are required together")
        path = Path(supplied)
        if not path.is_absolute() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("launcher experience identity mismatch")
        experience = str(path)
    ready = os.environ.get("SESSION_ISAAC_READY_FD")
    fd = None if ready is None else int(ready)
    if fd is not None:
        if fd < 3:
            raise ValueError("Isaac ready descriptor must be dedicated")
        os.fstat(fd)
    from isaacsim import SimulationApp

    app = SimulationApp(settings, **({"experience": str(experience)} if experience is not None else {}))
    if fd is not None:
        os.environ.pop("SESSION_ISAAC_READY_FD", None)
        try:
            os.write(fd, b"R")
        except BaseException:
            with suppress(Exception):
                app.close()
            raise
        finally:
            os.close(fd)
    return app


def make_env_factory(
    dataset: BenchmarkDataset, app, viewer: bool = False, overview_holder: dict | None = None,
    camera_config=None, sensor_bridge_factory=None, sensor_contract=None, video_options=None,
):
    import numpy as np
    from .isaac_env import EnvConfig, IsaacVLNEnv
    from .robot_body import robot_identity_for_config, validate_scene_robot

    holder = {} if overview_holder is None else overview_holder
    camera_config = camera_config or EnvConfig(camera_prim_path="/World/LongTermBenchmark/Camera")
    validate_scene_robot(dataset, robot_identity_for_config(camera_config))

    def factory(scene_id: str, initial_state: dict, session_id: str):
        with np.load(dataset.navigation_path(scene_id), allow_pickle=False) as archive:
            navigation = {key: archive[key].copy() for key in archive.files}
        from .navigation_evidence import verify_navigation_evidence
        verify_navigation_evidence(navigation, dataset, scene_id, camera_config)
        env = IsaacVLNEnv(
            dataset.scene_asset(scene_id),
            camera_config or EnvConfig(camera_prim_path="/World/LongTermBenchmark/Camera"),
            sensor_bridge_factory=sensor_bridge_factory, sensor_contract=sensor_contract,
        )
        try:
            env.configure_scene(dataset.scene_metadata(scene_id), navigation,
                                dataset.manipulation(scene_id), initial_state)
            if viewer or (video_options and video_options['layout'] == 'front_overview'):
                overview_path = env.setup_overview()
            else:
                overview_path = None
            if video_options:
                env.setup_review_capture(video_options['layout'])
            start_pose = deepcopy(initial_state["robot_base_pose"])
            start_pose["position"][2] += env.config.camera_height
            env.set_agent_pose(start_pose)
            if env.config.robot_body is not None and not env._walkable(env._agent_position):
                raise ValueError("frozen robot start pose is blocked for the selected robot radius; "
                                 "choose compatible data or a different body profile")
            from .lighting import apply_scene_lighting
            env.lighting_state = apply_scene_lighting(env.stage, env.config.lighting)
            if viewer:
                from omni.kit.viewport.utility import get_active_viewport, get_viewport_from_window_name
                # Do not use only the focused viewport: creating/focusing the
                # Overview window can make it the active viewport.  The benchmark
                # main view must remain bound to the default Isaac Sim window.
                viewport = get_viewport_from_window_name() or get_active_viewport()
                if viewport is None:
                    raise RuntimeError("Isaac Sim main viewport is unavailable")
                holder["front_viewport"] = viewport
                holder["overview_camera_path"] = overview_path
                _bind_viewport_camera(viewport, env.config.camera_prim_path)
                # Recording already owns an overview render product. Keep one GUI
                # viewport to avoid duplicate overview products during warm-up.
                if overview_path and not video_options:
                    try:
                        try:
                            from isaacsim.core.rendering_manager import ViewportManager
                            overview = ViewportManager.create_viewport_window(
                                camera=overview_path, title="Overview", resolution=(420, 300))
                        except (ImportError, AttributeError):
                            from omni.kit.viewport.window import ViewportWindow
                            overview = ViewportWindow(name="Overview", width=420, height=300)
                        _bind_viewport_camera(
                            getattr(overview, "viewport_api", overview), overview_path)
                        previous = holder.get("window")
                        if previous is not None:
                            with suppress(Exception):
                                previous.destroy()
                        holder["window"] = overview
                        env.attach_overview_window(overview)
                        _place_viewport_window(overview)
                        print(
                            f"[viewer] main_viewport_camera={getattr(viewport, 'camera_path', None)} "
                            f"front_camera={env.config.camera_prim_path} overview={overview_path}"
                        )
                    except Exception as exc:
                        print(f"[viewer] warning: overview viewport unavailable: {exc}")
            ready = False
            capture_error = None
            for _ in range(120):
                app.update()
                ready = env.try_observe() is not None
                if ready and video_options:
                    try:
                        env.capture_review_frames(video_options['layout'])
                    except RuntimeError as exc:
                        ready, capture_error = False, exc
                if ready:
                    break
                # Some Kit versions do not advance a newly-created render product
                # from app.update() alone.  Force Replicator only during warm-up;
                # doing this on every action breaks viewer backbuffers.
                env.render_once()
            if not ready:
                raise RuntimeError(
                    "Isaac Sim requested cameras produced no RGB frame after initialization; "
                    "check viewer/GPU rendering and camera annotator setup"
                ) from capture_error
            if viewer:
                _bind_viewport_camera(viewport, env.config.camera_prim_path)
            if viewer and holder.get("window") is not None:
                _place_viewport_window(holder["window"])
        except BaseException:
            with suppress(Exception):
                env.close()
            raise
        return env

    return factory


class IsaacBackend:
    """Own Kit and its optional viewer for one evaluation run."""

    def __init__(self, *, viewer: bool, gpu: int | None):
        self.options = {"headless": not viewer}
        if gpu is not None:
            self.options.update(active_gpu=gpu, physics_gpu=gpu, multi_gpu=False)
        apps_dir = os.environ.get("EXP_PATH")
        experience = Path(apps_dir) / "isaacsim.exp.full.kit" if viewer and apps_dir else None
        if experience is not None and experience.is_file():
            self.app = simulation_app(self.options, experience=str(experience))
        else:
            self.app = simulation_app(self.options)
        self.viewer = viewer
        self.overview = {}
        self.overlay = None

    def configure_viewer(self) -> None:
        if self.viewer:
            from ..viewer.viewer_overlay import ViewerOverlay

            self.overlay = ViewerOverlay()

    def run_callbacks(self) -> dict:
        import omni.kit.app

        kit_app = omni.kit.app.get_app()
        callbacks = {"wait_callback": kit_app.update}
        if self.overlay is not None:
            callbacks.update(
                viewer_callback=self.update_overlay,
                transition_callback=partial(self.overlay.transition, 1.0, kit_app),
                reset_requested_callback=self.overlay.consume_reset,
                viewer_sync_callback=self.sync_viewer,
            )
        return callbacks

    def update_overlay(self, **values) -> None:
        self.overlay.update(**values)
        # Keep the UI in sync without repeatedly updating Kit's backbuffers.
        self.app.update()

    def sync_viewer(self, env) -> None:
        _sync_viewer(
            self.overview.get("front_viewport"),
            self.overview.get("window"),
            env.config.camera_prim_path,
            self.overview.get("overview_camera_path"),
            self.app,
        )

    def scene_factory(self, dataset, *, camera_config, sensor_bridge_factory=None, sensor_contract=None, video_options=None):
        return make_env_factory(
            dataset, self.app, viewer=self.viewer, overview_holder=self.overview,
            camera_config=camera_config, sensor_bridge_factory=sensor_bridge_factory,
            sensor_contract=sensor_contract,
            video_options=video_options,
        )

    def close(self, exit_code: int) -> None:
        try:
            if self.overlay is not None:
                self.overlay.close()
        finally:
            overview = self.overview.get("window")
            if overview is not None:
                with suppress(Exception):
                    overview.destroy()
            # Some Kit builds exit the interpreter during close.
            if "exit_code" in signature(self.app.close).parameters:
                self.app.close(exit_code=exit_code)
            else:
                self.app.close()
