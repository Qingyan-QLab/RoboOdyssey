"""Run DataSynth's Oracle with RoboOdyssey's dual-camera review recorder."""
import argparse
import json
from pathlib import Path
import subprocess


def inspection_policy(base):
    """Drive the private Oracle to a real camera observation before answering."""
    import math
    import numpy as np
    from roboodyssey.evaluation.navigation import GridDistance

    class InspectingOracle(base):
        def reset(self):
            super().reset()
            self.inspection = None
            self.view_attempts = 0

        def decide(self, task, observation, context):
            goals = context['ground_truth']['goals']
            contract = goals[0].get('inspection_contract') if len(goals) == 1 else None
            if not contract:
                return super().decide(task, observation, context)
            if len(context['actions']) >= 200:
                return self._stop('inspection_action_budget_exhausted')
            oid = contract['object_id']
            if any(item['object_id'] == oid and item.get('current_frame') is True
                   and item['distance_m'] <= contract['max_distance_m']
                   and item['visible_pixels'] >= contract['min_visible_pixels']
                   for item in context['observations']):
                return super().decide(task, observation, context)

            key = context['session_id'], task['task_id']
            pose = context['state']['robot_pose']
            box = context['state']['objects'][oid]['geometry']['world_aabb']
            center = [(a + b) / 2 for a, b in zip(box['min'], box['max'])]
            point = pose['position'][:2]
            if self.inspection is None or self.inspection[0] != key:
                self.view_attempts = 0
                grid = GridDistance(**context['navigation_snapshot'])
                distance = np.hypot(grid.xx - center[0], grid.yy - center[1])
                candidates = (distance <= contract['max_distance_m']) & ~grid.blocked
                seeds = np.full(grid.blocked.shape, np.inf)
                for y, x, offset in grid.connectors(point):
                    seeds[y, x] = offset
                travel = grid.field(seeds)
                candidates &= np.isfinite(travel)
                # The occupancy grid is only a visibility heuristic. Keep
                # obstructed viewpoints as fallbacks for low furniture.
                costs = travel.copy()
                for y, x in np.argwhere(candidates):
                    start = (grid.xx[y, x], grid.yy[y, x])
                    ray = np.linspace(start, center[:2], max(2, math.ceil(distance[y, x] / grid.resolution)) + 1)
                    for location in ray[1:-2]:
                        cx, cy = grid.cell(location)
                        if 0 <= cx < grid.width and 0 <= cy < grid.height and grid.raw[cy, cx]:
                            costs[y, x] += contract['max_distance_m']
                            break
                self.inspection = key, grid, candidates, costs, None, None
            _, grid, candidates, costs, field, target = self.inspection
            while target is None or math.dist(point, target) <= 0.04:
                if target is not None:
                    yaw = math.degrees(math.atan2(center[1] - point[1], center[0] - point[0]))
                    turn = self._turn(pose, yaw)
                    if turn:
                        return turn
                    pitch = math.degrees(math.atan2(center[2] - pose['position'][2],
                                                     math.dist(point, center[:2])))
                    delta = max(-70, min(70, pitch)) - pose.get('pitch_degrees', 0)
                    if abs(delta) > 1:
                        return {'action': {'action': 'look_up' if delta > 0 else 'look_down',
                                           'angle_degrees': abs(delta)}}
                    self.view_attempts += 1
                    if self.view_attempts >= 6:
                        return self._stop('inspection_view_budget_exhausted')
                    x, y = grid.cell(target)
                    yy, xx = np.ogrid[:grid.height, :grid.width]
                    candidates[(xx-x)**2 + (yy-y)**2 < (0.25/grid.resolution)**2] = False
                locations = np.argwhere(candidates)
                if not len(locations):
                    return self._stop('inspection_target_not_visible')
                y, x = min(locations, key=lambda cell: costs[tuple(cell)])
                target = float(grid.xx[y, x]), float(grid.yy[y, x])
                seeds = np.full(grid.blocked.shape, np.inf)
                seeds[y, x] = 0
                field = grid.field(seeds)
                if not math.isfinite(grid.query(field, point)):
                    candidates[y, x] = False
                    target = None
                else:
                    self.inspection = key, grid, candidates, costs, field, target
            # Follow the field, but skip intermediate cells when the
            # simulator's collision model allows a straight segment.
            waypoint = grid.next_waypoint(field, point)
            while waypoint is not None:
                following = grid.next_waypoint(field, waypoint)
                if (following is None or following == waypoint
                        or grid.query(field, following) >= grid.query(field, waypoint) - 1e-9
                        or math.dist(point, following) > self.config.move_step_m
                        or not grid.connected_segment(point, following)):
                    break
                waypoint = following
            if waypoint is None:
                return self._stop('inspection_view_unreachable')
            heading = math.degrees(math.atan2(waypoint[1] - point[1], waypoint[0] - point[0]))
            return self._turn(pose, heading) or {
                'action': {'action': 'move_forward',
                           'distance': min(math.dist(point, waypoint), self.config.move_step_m)},
                'policy_reason': 'approach_inspection_viewpoint',
            }

    return InspectingOracle()


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, default=root / 'dataset/validation_6x3_20261114/scene000004/collection')
    parser.add_argument('--sequence', default='seq_0001')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--encode-only', action='store_true')
    args = parser.parse_args()

    from roboodyssey.artifacts.layout import session_dir, video_dir
    from roboodyssey.data import load_sequence
    from roboodyssey.scenes.dataset_loader import BenchmarkDataset

    frozen = load_sequence(args.dataset, sequence_id=args.sequence)
    dataset = BenchmarkDataset(frozen)
    scene, = dataset.scene_ids()
    run = args.run.resolve()
    if args.encode_only:
        sessions = dataset.sessions(scene)
        clips = [video_dir(session_dir(run, scene, s.session_id)) / 'review.mp4' for s in sessions]
        available = [clip for clip in clips if clip.is_file()]
        if not available:
            raise SystemExit('No finalized dual-camera clips found')
        summary = json.loads((run / 'summary.json').read_text())
        complete = len(available) == len(clips) and summary.get('evaluation_valid') is True and summary.get('task_success_rate') == 1
        suffix = '' if complete else '__diagnostic'
        playlist = run / 'sequence.ffconcat'
        playlist.write_text('ffconcat version 1.0\n' + ''.join(
            f"file '{clip.relative_to(run).as_posix()}'\n" for clip in available))
        output = run / f'{scene}__{args.sequence}{suffix}.mp4'
        subprocess.run([args.ffmpeg, '-nostdin', '-v', 'error', '-n', '-f', 'concat',
                        '-safe', '0', '-i', str(playlist), '-c', 'copy',
                        '-movflags', '+faststart', str(output)], check=True)
        print(output)
        return

    from synthesis.policies.oracle import AvatarOracle
    from roboodyssey.runtime.policy import run_sequence
    from roboodyssey.runtime.recording import validate_video_options
    from roboodyssey.scenes.isaac_backend import IsaacBackend, make_env_factory
    from roboodyssey.scenes.isaac_env import EnvConfig
    from roboodyssey.scenes.robot_body import resolve_robot

    options = validate_video_options({
        'layout': 'front_overview', 'fps': 10, 'event_seconds': 0.2, 'ffmpeg': args.ffmpeg,
    })
    backend = IsaacBackend(viewer=False, gpu=args.gpu)
    exit_code = 1
    try:
        config = EnvConfig(robot_body=resolve_robot('cylinder').body)
        factory = make_env_factory(dataset, backend.app, camera_config=config, video_options=options)
        run_sequence(frozen, inspection_policy(AvatarOracle), run, env_factory=factory,
                     capture=False, video_options=options)
        exit_code = 0
    finally:
        backend.close(exit_code)


if __name__ == '__main__':
    main()
