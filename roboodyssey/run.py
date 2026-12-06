"""Run a protocol agent over an ordered multi-session benchmark dataset."""

from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
import logging
import math
import re
import shlex
import sys
from pathlib import Path
from .artifacts.layout import sha256_file as _digest
import traceback
from .interaction.agent_api import AgentProcess
from .interaction.protocol import PROTOCOL_VERSION
from .scenes.dataset_loader import BenchmarkDataset
from .evaluation.report import write_summary
from .runtime.session_runner import SessionRunner
from .runtime.wall_clock import DEFAULT_MAX_STEPS, DEFAULT_WALL_CLOCK, WallClock
from .runtime.observations import OBSERVATION_POLICY
from .evaluation.task_metrics import METRIC_POLICY
from importlib import import_module
from .artifacts.layout import initialize_run, update_status, write_json



def _agent_name(command: str) -> str:
    """Derive a filesystem-safe short name from an agent command."""
    parts = shlex.split(command)
    if "-m" in parts and parts.index("-m") + 1 < len(parts):
        module = parts[parts.index("-m") + 1].split(".")
        name = module[-2] if len(module) > 1 and module[-1] == "agent" else module[-1]
    else:
        name = Path(parts[0]).stem if parts else "agent"
    return re.sub("[^a-zA-Z0-9_.-]+", "_", name)[:48]


def _create_run_directory(base: Path, command: str) -> tuple[Path, str]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{timestamp}_{_agent_name(command)}"
    base.mkdir(parents=True, exist_ok=True)
    candidate = base / prefix
    suffix = 1
    while candidate.exists():
        candidate = base / f"{prefix}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=True)
    return (candidate, timestamp)


def _dataset_digest(root: Path) -> str:
    """Hash dataset paths and contents so task/GT edits change the run identity."""
    value = hashlib.sha256()
    for path in sorted((item for item in root.rglob("*") if item.is_file())):
        value.update(path.relative_to(root).as_posix().encode("utf-8") + b"\x00")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(block)
    return value.hexdigest()


def _inspect(dataset: BenchmarkDataset, scene_ids: list[str]) -> None:
    for scene_id in scene_ids:
        sessions = dataset.sessions(scene_id)
        if not sessions:
            raise RuntimeError(f"scene {scene_id} has no sessions")
        print(f"{scene_id}: {len(sessions)} sessions")
        for session in sessions:
            kinds = ",".join((str(task["task_type"]) for task in session.tasks))
            print(f"  {session.session_id}: [{kinds}]")


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="published dataset directory or tar")
    parser.add_argument("--scene-source", type=Path, help="standalone Scene directory or tar")
    parser.add_argument("--session-source", type=Path, action="append", help="standalone Session directory or tar; repeat to order Sessions")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--sequence",
        action="append",
        help="sequence_id in a scene collection; repeat for independent runs",
    )
    selection.add_argument(
        "--all-sequences",
        action="store_true",
        help="run every indexed sequence in fresh processes",
    )
    parser.add_argument(
        "--agent-cmd",
        required=False,
        help="command implementing the JSONL agent protocol",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path.cwd() / "results",
        help="base directory; each run is written to a timestamped child",
    )
    parser.add_argument(
        "--run-directory",
        type=Path,
        help="exact NEW run directory (used by the experiment manager)",
    )
    parser.add_argument(
        "--scene", action="append", help="scene id; repeat to select multiple scenes"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="inspect tasks without starting Isaac Sim",
    )
    parser.add_argument(
        "--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="maximum actions per embodied task"
    )
    for key, default in DEFAULT_WALL_CLOCK.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=default,
                            help=f"wall-clock seconds for {key.replace('_', ' ')} (default: {default:g})")
    parser.add_argument(
        "--agent-timeout",
        type=float,
        default=120.0,
        help="seconds to wait for each agent response",
    )
    parser.add_argument(
        "--viewer", action="store_true", help="show Isaac Sim and the task overlay"
    )
    parser.add_argument(
        "--gpu",
        type=int,
        help="Isaac/Vulkan device index; disables multi-GPU rendering",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="v5 private per-session CPU MP4 recording",
    )
    parser.add_argument(
        "--video-layout", choices=("front", "front_overview"), default="front_overview"
    )
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument(
        "--video-event-seconds",
        type=float,
        default=0.5,
        help="playback hold per event; wall time is preserved separately in the index",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg", help="CPU ffmpeg executable")
    parser.add_argument(
        "--step-delay", type=float, default=0.0, help="viewer delay after each action"
    )
    parser.add_argument(
        "--horizontal-fov-degrees",
        type=float,
        default=None,
        help="front camera horizontal FOV; defaults to 100 or the selected sensor plugin FOV",
    )
    from .scenes.robot_body import ROBOT_NAMES, resolve_robot
    embodiment = parser.add_mutually_exclusive_group()
    embodiment.add_argument("--robot", choices=ROBOT_NAMES,
                            help="body selection; defaults to the bundled Stretch3 profile")
    embodiment.add_argument("--robot-profile", type=Path,
                        help="local JSON profile for a USD body using high-level avatar controls")
    parser.add_argument("--robot-assets", type=Path,
                        help="robot asset directory containing profiles/ and usd/; alternatively BENCHMARK_ROBOT_ASSETS")
    parser.add_argument("--sensor-plugin", help="optional module providing sensor_contract() and create_bridge()")
    parser.add_argument(
        "--official",
        action="store_true",
        help="enforce the frozen, full-dataset evaluation profile",
    )
    args = parser.parse_args(argv)
    if bool(args.dataset) == bool(args.scene_source):
        parser.error("provide either --dataset or --scene-source with --session-source")
    if args.scene_source and not args.session_source:
        parser.error("--scene-source requires at least one --session-source")
    if args.dataset and args.session_source:
        parser.error("--session-source is only used with --scene-source")
    if args.scene_source and (args.sequence or args.all_sequences):
        parser.error("--sequence and --all-sequences apply to published datasets")
    if args.scene_source and args.official:
        parser.error("--official requires a frozen published dataset")
    if not args.dry_run and not args.agent_cmd:
        parser.error("real execution requires --agent-cmd")
    try:
        robot_selection = resolve_robot(args.robot, profile=args.robot_profile, assets=args.robot_assets)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    robot_body = robot_selection.body
    wall_clock_options = {key: getattr(args, key) for key in DEFAULT_WALL_CLOCK}
    if any(not math.isfinite(value) or value <= 0 for value in wall_clock_options.values()):
        parser.error("wall-clock settings must be positive finite seconds")
    if not math.isfinite(args.agent_timeout) or args.agent_timeout <= 0:
        parser.error("--agent-timeout must be positive")
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.gpu is not None and args.gpu < 0:
        parser.error("--gpu must be non-negative")
    video_options = None
    if args.record_video:
        from .runtime.recording import validate_video_options

        try:
            video_options = validate_video_options(
                {
                    "layout": args.video_layout,
                    "fps": args.video_fps,
                    "event_seconds": args.video_event_seconds,
                    "ffmpeg": args.ffmpeg,
                }
            )
        except ValueError as exc:
            parser.error(str(exc))
    if args.official:
        from .scenes.robot_body import validate_official_robot
        try:
            validate_official_robot(robot_selection)
        except ValueError as exc:
            parser.error(str(exc))
        if args.record_video:
            parser.error(
                "--record-video is a diagnostic profile; omit --official for review runs"
            )
        if args.scene:
            parser.error(
                "--official requires the complete dataset without selection filters"
            )
        if args.viewer or args.step_delay:
            parser.error("--official runs headless without artificial step delay")
        if (args.max_steps != DEFAULT_MAX_STEPS or args.agent_timeout != 120.0
                or wall_clock_options != DEFAULT_WALL_CLOCK):
            parser.error("--official requires --max-steps 400, --agent-timeout 120 and the default wall-clock budgets")
        if args.horizontal_fov_degrees not in (None, 100.0):
            parser.error("--official requires a 100 degree horizontal FOV")
        if args.sensor_plugin:
            parser.error("--official does not enable adapter-specific sensors")
    if args.all_sequences or (args.sequence and len(args.sequence) > 1):
        if args.run_directory:
            parser.error(
                "--run-directory applies to one run; use --output for a sequence collection"
            )
        from .launch.sequences import selected_paths, run_collection

        paths = selected_paths(
            args.dataset, None if args.all_sequences else args.sequence
        )
        return run_collection(paths, args.output, raw_argv, dry_run=args.dry_run)
    if args.scene_source:
        from .data.sources import BenchmarkSuite, load_scene, load_session

        dataset = BenchmarkSuite(load_scene(args.scene_source), [load_session(s) for s in args.session_source]).dataset
    else:
        dataset = BenchmarkDataset(
            args.dataset, sequence_id=args.sequence[0] if args.sequence else None
        )
    from .scenes.robot_body import validate_scene_robot
    if args.official:
        from .validation.dataset import main as validate_main

        validation_code = validate_main([str(dataset.root)])
        if validation_code:
            return validation_code
    validate_scene_robot(dataset, robot_selection.identity(), require_declared=args.official)
    scenes = args.scene or dataset.scene_ids()
    unknown = sorted(set(scenes) - set(dataset.scene_ids()))
    if unknown:
        raise ValueError(f"unknown scenes: {unknown}")
    _inspect(dataset, scenes)
    print("Robot: " + json.dumps(robot_selection.identity(), ensure_ascii=False))
    if args.dry_run:
        return 0
    if args.run_directory:
        output_root = args.run_directory.resolve()
        output_root.mkdir(parents=True, exist_ok=False)
        run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        output_root, run_timestamp = _create_run_directory(args.output, args.agent_cmd)
    initialize_run(output_root, dataset)
    write_json(
        output_root / "launch_config.json",
        {
            "schema_version": 1,
            "argv": raw_argv,
            "input_kind": "external_scene_session" if args.scene_source else "published_dataset",
            "scene_source": str(args.scene_source) if args.scene_source else None,
            "session_sources": [str(source) for source in args.session_source or []],
            "dataset_root": str(dataset.root),
            "sequence_identity": dataset.sequence_identity(),
            "python": sys.executable,
            "agent_command": args.agent_cmd,
        },
    )
    from .launch.provenance import capture_provenance

    if args.scene_source:
        capture_provenance(output_root / "provenance.json", scene_source=args.scene_source,
                           session_sources=args.session_source)
    else:
        capture_provenance(output_root / "provenance.json", dataset_root=dataset.root)
    from .scenes.isaac_backend import IsaacBackend

    wall_clock = WallClock(output_root, **wall_clock_options)
    wall_clock.__enter__()
    wall_clock.start_scene(scenes[0], dataset.sessions(scenes[0]))
    try:
        backend = IsaacBackend(viewer=args.viewer, gpu=args.gpu)
    except BaseException as exc:
        wall_clock.__exit__()
        update_status(
            output_root,
            phase="failed",
            execution="startup_failed",
            error=str(exc),
            cleanup="simulator_startup_failed",
        )
        raise
    import signal

    def interrupt_run(signum, frame):
        raise KeyboardInterrupt(f"benchmark interrupted by signal {signum}")

    signal.signal(signal.SIGINT, interrupt_run)
    signal.signal(signal.SIGTERM, interrupt_run)
    summary_written = False
    run_exit_code = 1
    try:
        logger = logging.getLogger("longterm_benchmark")
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        logger.propagate = False
        handler = logging.FileHandler(output_root / "logs/run.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("[benchmark] %(message)s"))
        logger.addHandler(console)
        logger.info(
            "benchmark_start dataset=%s scenes=%s agent=%s",
            dataset.root,
            scenes,
            args.agent_cmd,
        )
        from .scenes.isaac_env import EnvConfig

        sensor_contract = None
        sensor_bridge_factory = None
        if args.sensor_plugin:
            plugin = import_module(args.sensor_plugin)
            sensor_contract = plugin.sensor_contract()
            sensor_bridge_factory = plugin.create_bridge
        sensor_resolution = (
            (sensor_contract.width, sensor_contract.height)
            if sensor_contract is not None
            else (256, 256)
        )
        horizontal_fov = (
            args.horizontal_fov_degrees
            if args.horizontal_fov_degrees is not None
            else sensor_contract.horizontal_fov_degrees
            if sensor_contract is not None
            else 100.0
        )
        camera_config = EnvConfig(
            horizontal_fov_degrees=horizontal_fov, resolution=sensor_resolution, robot_body=robot_body
        )
        width, height = camera_config.resolution
        focal_pixels = width / (
            2.0 * math.tan(math.radians(camera_config.horizontal_fov_degrees) / 2.0)
        )
        source_manifest = (dataset.root / "dataset_manifest.json") if not args.scene_source else dataset.scene.manifest_path
        source_digest = _dataset_digest(dataset.root) if not args.scene_source else hashlib.sha256(
            "".join(sorted(_digest(path) for path in (
                [dataset.scene.asset, dataset.scene.manifest_path, *dataset.scene.resources.values()]
                + [p for session in dataset._sessions for p in (session.path, session.manifest_path, *session.resources.values())]
            ))).encode("ascii")
        ).hexdigest()
        from .scenes.isaac_env import AVATAR_INTERACTION
        from .evaluation.requests import SUCCESS_RULE_VERSION
        from .evaluation.navigation import NAVIGATION_REFERENCE_VERSION
        from .evaluation.transfer import TRANSFER_POLICY
        from .scenes.robot_body import OFFICIAL_EMBODIMENT_VERSION
        official_profile = {
            "embodiment_version": OFFICIAL_EMBODIMENT_VERSION if args.official else "experimental",
            'success_rule_version': SUCCESS_RULE_VERSION,
            'runtime_contract': dataset.manifest['runtime_contract'],
            'reference_models': {'navigation': NAVIGATION_REFERENCE_VERSION,
                                 'transfer': TRANSFER_POLICY['reference_version']},
            'interaction_model': AVATAR_INTERACTION,
            'lighting': camera_config.lighting.as_dict(),
            "dataset_manifest_sha256": _digest(source_manifest),
            "dataset_tree_sha256": source_digest,
            "scene_ids": scenes,
            "max_steps_per_task": args.max_steps,
            "wall_clock_seconds": wall_clock_options,
            "agent_timeout_seconds": args.agent_timeout,
            "camera_resolution": list(camera_config.resolution),
            "observation_policy": OBSERVATION_POLICY,
            "metric_policy": METRIC_POLICY,
            "horizontal_fov_degrees": camera_config.horizontal_fov_degrees,
            "protocol_version": PROTOCOL_VERSION,
            "sequence_identity": dataset.sequence_identity(),
            "robot_body": robot_selection.identity(),
            "robot_radius_m": camera_config.robot_radius,
            "camera_height_m": camera_config.camera_height,
        }
        official_profile_sha256 = hashlib.sha256(
            json.dumps(official_profile, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        run_config = {
            "schema_version": 1,
            "protocol_version": PROTOCOL_VERSION,
            "dataset_id": dataset.manifest.get("dataset_id"),
            "input_kind": "external_scene_session" if args.scene_source else "published_dataset",
            "scene_source": str(args.scene_source) if args.scene_source else None,
            "session_sources": [str(source) for source in args.session_source or []],
            "dataset_root": str(dataset.root),
            "runtime_scene_cache": str(dataset._requests.path("runtime_scene_cache")),
            "runtime_contract": dataset.manifest.get("runtime_contract"),
            "sequence_identity": dataset.sequence_identity(),
            "dataset_manifest_sha256": _digest(source_manifest),
            "dataset_tree_sha256": official_profile["dataset_tree_sha256"],
            "scene_ids": scenes,
            "agent_command": args.agent_cmd,
            "agent_timeout_seconds": args.agent_timeout,
            "max_steps_per_task": args.max_steps,
            "wall_clock_seconds": wall_clock_options,
            "step_delay_seconds": args.step_delay,
            "viewer": args.viewer,
            "simulation_options": backend.options,
            "recording": video_options,
            "overview_viewer": "Isaac Sim 3D top-down viewport"
            if args.viewer
            else None,
            "observation_views": ["front"],
            "observation_policy": OBSERVATION_POLICY,
            "sensor_plugin": args.sensor_plugin,
            "sensor_contract": None if sensor_contract is None else sensor_contract.as_dict(),
            "run_timestamp": run_timestamp,
            "run_directory": str(output_root),
            "agent_name": _agent_name(args.agent_cmd),
            "official": bool(args.official),
            "robot_body": official_profile["robot_body"],
            "robot_profile_path": str(robot_selection.profile_path) if robot_selection.profile_path else None,
            "evaluation_profile": official_profile,
            "metric_policy": official_profile["metric_policy"],
            "evaluation_profile_sha256": official_profile_sha256,
            "camera": {
                "height_m": camera_config.camera_height,
                "resolution": list(camera_config.resolution),
                "horizontal_fov_degrees": camera_config.horizontal_fov_degrees,
                "focal_length_mm": camera_config.focal_length_mm,
                "intrinsics": {
                    "fx": focal_pixels,
                    "fy": focal_pixels,
                    "cx": (width - 1) / 2.0,
                    "cy": (height - 1) / 2.0,
                },
            },
            "lighting": official_profile["lighting"],
            "motion": {
                "interaction_model": AVATAR_INTERACTION,
                "robot_radius_m": camera_config.robot_radius,
                "default_move_step_m": camera_config.move_step,
                "default_turn_step_degrees": camera_config.turn_step_degrees,
                "max_move_distance_m": camera_config.max_move_distance,
                "max_turn_degrees": camera_config.max_turn_degrees,
                "collision_backoff_m": camera_config.collision_backoff,
                "door_open_angle_degrees": camera_config.door_open_angle_degrees,
            },
            "results_schema": {
                "run_log": "logs/run.log",
                "agent_io": "traces/agent_io.jsonl",
            },
        }
        (output_root / "run_config.json").write_text(
            json.dumps(run_config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        update_status(output_root, phase="running", execution="running")
        backend.configure_viewer()
        callbacks = backend.run_callbacks()
        with AgentProcess(
            args.agent_cmd,
            timeout=args.agent_timeout,
            stderr_callback=lambda line: logger.info("agent %s", line.rstrip()),
        ) as agent:
            if getattr(agent, "owns_process_group", False):
                wall_clock.set_agent(agent.process.pid)
            runner = SessionRunner(
                output_root,
                agent,
                max_steps=args.max_steps,
                wall_clock=wall_clock,
                step_delay=args.step_delay,
                log_callback=lambda message: logger.info(message),
                video_options=video_options,
                **callbacks,
            )
            factory = backend.scene_factory(
                dataset,
                camera_config=camera_config,
                sensor_bridge_factory=sensor_bridge_factory,
                sensor_contract=sensor_contract,
                video_options=video_options,
            )
            for index, scene_id in enumerate(scenes):
                all_sessions = dataset.sessions(scene_id)
                if index:
                    wall_clock.start_scene(scene_id, all_sessions)
                initial_state = dataset.canonical_state(scene_id)
                runner.run_scene(scene_id, all_sessions, initial_state, factory)
                if index < len(scenes) - 1:
                    wall_clock.finish("scene")
            summary = write_summary(dataset, output_root)
            summary_written = True
            if summary.get("evaluation_valid") is False:
                raise RuntimeError(
                    "completed run has invalid evaluation evidence; see summary.json"
                )
            update_status(
                output_root,
                phase="finalizing",
                execution="completed",
                summary="completed",
            )
        wall_clock.set_agent(None)
        logger.info("benchmark_complete output=%s", output_root)
        run_exit_code = 0
    except BaseException as exc:
        update_status(output_root, phase="failed", execution="failed", error=str(exc))
        if "logger" in locals():
            logger.exception("benchmark_failed")
        traceback.print_exc()
        return 1
    finally:
        if not summary_written and "output_root" in locals():
            try:
                write_summary(dataset, output_root)
                update_status(output_root, summary="completed_after_failure")
            except Exception as exc:
                update_status(output_root, summary="failed", summary_error=str(exc))
                if "logger" in locals():
                    logger.exception("summary_write_failed")
        update_status(
            output_root,
            phase="completed" if run_exit_code == 0 else "failed",
            cleanup="simulator_close_requested",
            exit_code=run_exit_code,
        )
        try:
            backend.close(run_exit_code)
        finally:
            wall_clock.__exit__()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
