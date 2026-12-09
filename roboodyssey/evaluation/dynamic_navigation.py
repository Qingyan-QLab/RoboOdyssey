"""Action-indexed navigation evidence for cabinet access tasks."""
from copy import deepcopy
import math
from pathlib import Path

from .navigation import GoalRegion, GridDistance, OrderedRoute
from .transfer import collision_digest
from ..interaction.protocol import required_action_name
from ..artifacts.layout import sha256_file


class DynamicNavigation:
    def __init__(self, grid, goals):
        self.goals = deepcopy(goals)
        self.stages = [(0, grid)]

    @property
    def current(self):
        return self.stages[-1][1]

    def at(self, pose_index):
        return next(grid for start, grid in reversed(self.stages) if start <= pose_index)

    def append(self, action_index, grid):
        start = 2 * action_index + 1
        if start <= self.stages[-1][0]:
            raise ValueError('navigation stages must increase')
        self.stages.append((start, grid))

    def validate(self, actions):
        transitions = {start for start, _ in self.stages[1:]}
        if any(start >= 2 * len(actions) for start in transitions):
            raise ValueError('navigation stage has no corresponding action')
        for i, event in enumerate(actions):
            before, after = self.at(2*i), self.at(2*i+1)
            name = required_action_name(event)
            result = event.get('result', {})
            changed = bool(name in {'open', 'close'} and result.get('success') and result.get('reason') in {'opened', 'closed'})
            if changed != (2*i+1 in transitions):
                raise ValueError('cabinet action lacks its navigation stage')
            if changed and ('cabinet_open' not in result or result['cabinet_open'] != (name == 'open')):
                raise ValueError('dynamic navigation requires cabinet action evidence')
            if name in {'pick', 'place'} and result.get('success'):
                raise ValueError('object transport is not a cabinet navigation transition')
            if not changed and event.get('state_changes', {}).get('objects'):
                raise ValueError('unrecorded navigation geometry change')
            for phase, grid in (('before', before), ('after', after)):
                if event.get('navigation_collision_'+phase+'_sha256') != collision_digest(grid):
                    raise ValueError('navigation stage does not match action collision digest')
            if changed and math.dist(event['before']['position'][:2], event['after']['position'][:2]) > 1e-6:
                raise ValueError('cabinet interaction moved the robot')

    def hits(self, poses, actions):
        self.validate(actions)
        hits = []
        regions = {}
        for index, pose in enumerate(poses):
            if len(hits) == len(self.goals):
                break
            goal = self.goals[len(hits)]
            requested = goal['success_criteria'].get('cabinet_action')
            if requested:
                if index % 2 == 0:
                    continue
                event = actions[index//2]
                result = event.get('result', {})
                reached = (required_action_name(event) == requested and result.get('success') is True
                           and result.get('object_id') == goal['target']['object_ids'][0]
                           and result.get('cabinet_open') == (requested == 'open')
                           and result.get('interaction_reachable') is True)
            else:
                grid = self.at(index)
                key = (id(grid), len(hits))
                if key not in regions:
                    regions[key] = GoalRegion(grid, goal)
                reached = regions[key].reached(pose['position'])
            if reached:
                hits.append(index)
        return hits

    def metric(self, truth, poses, actions):
        if truth.get('goals', self.goals) != self.goals:
            raise ValueError('dynamic navigation goals differ from runtime request')
        hits = self.hits(poses, actions)
        if not poses or len(poses) != 2*len(actions):
            raise ValueError('navigation poses do not align with actions')
        walk = reset_cost = 0.
        resets = 0
        for i, event in enumerate(actions):
            a, b = event['before']['position'][:2], event['after']['position'][:2]
            if any(math.dist(poses[2*i+j]['position'][:2], p) > 1e-5 for j, p in enumerate((a,b))):
                raise ValueError('navigation pose/action evidence mismatch')
            if i and math.dist(actions[i-1]['after']['position'][:2], a) > 1e-5:
                raise ValueError('unlogged trajectory discontinuity')
            grid = self.at(2*i)
            distance = math.dist(a,b)
            if required_action_name(event) == 'reset' and event['result'].get('reset_applied'):
                charge = grid.between(a,b)
                if not math.isfinite(charge):
                    raise ValueError('reset crosses disconnected navigation components')
                resets += 1
                reset_cost += max(charge,distance,grid.resolution)
            else:
                if distance > 1e-6 and not grid.connected_segment(a,b):
                    raise ValueError('movement crosses its active navigation grid')
                walk += distance
        # Each changed-map stage ends at the actual interaction pose. Its
        # geodesic baseline includes all goals reached before that transition.
        reference = 0.
        endpoints = [start for start,_ in self.stages[1:]] + [len(poses)]
        start = 0
        for stop in endpoints:
            grid = self.at(start)
            indices = [i for i,h in enumerate(hits) if start <= h < stop]
            point = poses[start]['position'][:2]
            for i in indices:
                destination = poses[hits[i]]['position'][:2]
                leg = grid.between(point,destination)
                if not math.isfinite(leg):
                    raise ValueError('completed stage is unreachable')
                reference += leg
                point = destination
            destination = poses[min(stop-1,len(poses)-1)]['position'][:2]
            leg = grid.between(point,destination)
            if not math.isfinite(leg):
                raise ValueError('interaction stage endpoint is unreachable')
            reference += leg
            start = stop
        remaining = 0.
        if len(hits) < len(self.goals):
            route = OrderedRoute(self.current,self.goals[len(hits):])
            remaining = route.distance(poses[-1]['position'][:2],0,remaining_route=True)
        # Stage completion is credited only from recorded goal evidence.
        progress = len(hits)/len(self.goals)
        charged = walk+reset_cost
        efficiency = reference/max(reference,charged,1e-9) if reference > 1e-9 else float(charged <= 1e-9)
        score = 100*progress*efficiency
        return {'distance_type':'action_indexed_grid_geodesic_8',
                'reference_length_m':reference,'remaining_route_m':remaining if math.isfinite(remaining) else None,
                'walking_length_m':walk,'reset_count':resets,'reset_cost_m':reset_cost,
                'charged_length_m':charged,'progress_score':100*progress,'path_efficiency':efficiency,
                'score':score,'best_score':score,'best_progress_score':100*progress,
                'goals_completed':len(hits),'goal_hits':hits,'goals_total':len(self.goals),'timeline':[]}

    def save(self, directory, task_id):
        from ..artifacts.layout import safe_id
        folder=Path(directory)/'evaluation'/(safe_id(task_id)+'_stages')
        folder.mkdir(parents=True,exist_ok=True)
        stages=[]
        for i,(start,grid) in enumerate(self.stages):
            path=folder/f'navigation_{i:03d}.npz'
            if path.exists():
                raise FileExistsError('navigation stage already exists: ' + str(path))
            grid.save(path)
            stages.append({'pose_index':start,'file':path.relative_to(directory).as_posix(),'sha256':sha256_file(path)})
        return {'status':'ready','kind':'cabinet_navigation_stages_v1','stages':stages,'goals':deepcopy(self.goals)}

    @classmethod
    def load(cls, reference, directory):
        from ..artifacts.layout import local_path
        stages=[]
        for row in reference['stages']:
            path=local_path(directory,row['file'])
            if sha256_file(path)!=row['sha256']:
                raise ValueError('navigation stage checksum mismatch')
            stages.append((row['pose_index'],GridDistance.load(path)))
        if (not stages or stages[0][0] != 0
                or any(type(start) is not int or start < 1 or start % 2 != 1 for start, _ in stages[1:])
                or any(b[0] <= a[0] for a, b in zip(stages, stages[1:]))):
            raise ValueError('invalid navigation stage order')
        result=cls(stages[0][1],reference['goals'])
        result.stages=stages
        return result
