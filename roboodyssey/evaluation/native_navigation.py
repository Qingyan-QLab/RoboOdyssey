"""Replayable environment-certified whole-body navigation evidence.

No XY circle/geodesic is a feasibility authority. This version reports ordered
completion, not a shortest-path efficiency score without a native reference.
"""
from copy import deepcopy
import json
import math
from pathlib import Path

from .dynamic_navigation import DynamicNavigation
from ..artifacts.layout import json_digest, local_path, safe_id, sha256_file
from ..interaction.protocol import required_action_name

NATIVE_METRIC_VERSION = 'native_body_completion_v1'


class NativeNavigation(DynamicNavigation):
    def __init__(self, goals, identity):
        self.goals = deepcopy(goals)
        self.identity = deepcopy(identity)
        self.samples = []
        self.edges = []
        self.stages = []

    @property
    def current(self):
        return None

    def capture(self, env):
        sample = env.native_navigation_sample(self.goals)
        if sample['identity'] != self.identity:
            raise ValueError('native navigation identity changed')
        self.samples.append(deepcopy(sample))

    def record_edge(self, env, event):
        self.edges.append({'event_sha256': json_digest(event),
                           'clear': env.native_navigation_edge(event)})

    def validate(self, actions):
        if len(self.samples) < 2*len(actions) or len(self.edges) != len(actions):
            raise ValueError('incomplete native navigation evidence')
        for i, event in enumerate(actions):
            if self.edges[i]['event_sha256'] != json_digest(event) or self.edges[i]['clear'] is not True:
                raise ValueError('uncertified native movement')
            for phase, key in enumerate(('before', 'after')):
                sample = self.samples[2*i+phase]
                if (sample['pose'] != event[key] or sample['identity'] != self.identity
                        or sample['standing_clear'] is not True
                        or len(sample['goals_reached']) != len(self.goals)):
                    raise ValueError('native pose evidence mismatch')
            if i and event['before'] != actions[i-1]['after']:
                raise ValueError('unlogged native trajectory discontinuity')

    def hits(self, poses, actions):
        self.validate(actions)
        hits = []
        for index, pose in enumerate(poses):
            if index >= len(self.samples) or len(hits) == len(self.goals):
                break
            sample = self.samples[index]
            if sample['pose'] != pose:
                raise ValueError('native samples differ from scoring poses')
            goal = self.goals[len(hits)]
            requested = goal['success_criteria'].get('cabinet_action')
            if requested:
                if index % 2 == 0 or index//2 >= len(actions):
                    continue
                event = actions[index//2]; result = event.get('result', {})
                reached = (required_action_name(event) == requested and result.get('success') is True
                           and result.get('object_id') == goal['target']['object_ids'][0]
                           and result.get('cabinet_open') == (requested == 'open')
                           and result.get('interaction_reachable') is True)
            else:
                reached = sample['standing_clear'] is True and sample['goals_reached'][len(hits)] is True
            if reached:
                hits.append(index)
        return hits

    def metric(self, truth, poses, actions):
        if truth.get('goals', self.goals) != self.goals or len(poses) != 2*len(actions):
            raise ValueError('native goal/trajectory mismatch')
        hits = self.hits(poses, actions)
        walk = sum(math.dist(e['before']['position'][:2], e['after']['position'][:2]) for e in actions)
        progress = 100*len(hits)/len(self.goals)
        return dict(distance_type='native_certified_motion', reference_length_m=None,
                    remaining_route_m=None, walking_length_m=walk, reset_count=0,
                    reset_cost_m=0., charged_length_m=walk, progress_score=progress,
                    path_efficiency=None, score=progress, best_score=progress,
                    best_progress_score=progress, goals_completed=len(hits),
                    goal_hits=hits, goals_total=len(self.goals), timeline=[],
                    efficiency_status='native_shortest_path_reference_unavailable')

    def save(self, directory, task_id):
        path = Path(directory)/'evaluation'/(safe_id(task_id)+'_native.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(goals=self.goals, identity=self.identity,
                                       samples=self.samples, edges=self.edges), allow_nan=False))
        return dict(status='ready', kind='native_body_navigation_v1',
                    file=path.relative_to(directory).as_posix(), sha256=sha256_file(path))

    @classmethod
    def load(cls, reference, directory):
        path = local_path(directory, reference['file'])
        if sha256_file(path) != reference['sha256']:
            raise ValueError('native navigation checksum mismatch')
        data = json.loads(path.read_text())
        result = cls(data['goals'], data['identity'])
        result.samples, result.edges = data['samples'], data['edges']
        return result
