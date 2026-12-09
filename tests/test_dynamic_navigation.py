"""Recorded door transitions must not retroactively change goal evidence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from roboodyssey.evaluation.dynamic_navigation import DynamicNavigation
from roboodyssey.evaluation.navigation import GridDistance
from roboodyssey.evaluation.transfer import collision_digest


class DynamicNavigationTests(unittest.TestCase):
    def test_open_visit_close_and_saved_evidence(self):
        closed = np.zeros((10, 10), dtype=bool)
        closed[:, 5] = True
        opened = closed.copy()
        opened[4:7, 5] = False
        a = GridDistance(closed, [0, 0], 1)
        b = GridDistance(opened, [0, 0], 1)
        goals = []
        for action in ('open', None, 'close'):
            goals.append({'goal_kind': 'visit', 'target': {'object_ids': ['cabinet']},
                          'success_criteria': {'position_tolerance_m': .2, **({'cabinet_action': action} if action else {})},
                          'expected_outcome': {'target_geometry': {'world_aabb_xy': {'min': [4.4, 5.4], 'max': [4.6, 5.6]}}}})
        history = DynamicNavigation(a, goals)
        history.append(0, b)
        history.append(2, a)
        pose = {'position': [4.5, 5.5, 0]}
        events = []
        for name, before, after in [('open', a, b), ('no_op', b, b), ('close', b, a)]:
            result = {'success': True}
            if name != 'no_op':
                result.update(reason='opened' if name == 'open' else 'closed', object_id='cabinet',
                              cabinet_open=name == 'open', interaction_reachable=True)
            events.append({'action': name, 'result': result, 'before': pose, 'after': pose,
                           'navigation_collision_before_sha256': collision_digest(before),
                           'navigation_collision_after_sha256': collision_digest(after)})
        poses = [pose] * 6
        self.assertEqual(history.hits(poses, events), [1, 2, 5])
        self.assertEqual(history.metric({}, poses, events)['goals_completed'], 3)
        with tempfile.TemporaryDirectory() as root:
            reference = history.save(root, 'task')
            loaded = DynamicNavigation.load(reference, root)
            self.assertEqual(loaded.hits(poses, events), [1, 2, 5])
            path = Path(root) / reference['stages'][1]['file']
            path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                DynamicNavigation.load(reference, root)
        missing = DynamicNavigation(a, goals)
        with self.assertRaisesRegex(ValueError, 'lacks'):
            missing.hits(poses, events)
        events[0]['result']['interaction_reachable'] = False
        self.assertEqual(history.hits(poses, events), [])


if __name__ == '__main__':
    unittest.main()

class CabinetSliceCacheTests(unittest.TestCase):
    def test_transformed_vertices_reused_and_invalidated_by_door_motion(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics, Gf
        except ImportError:
            self.skipTest('USD is optional in CPU environment')
        from roboodyssey.scenes.arrival_slices import CabinetSlices
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, '/cabinet')
        mesh = UsdGeom.Mesh.Define(stage, '/cabinet/door')
        points = [(-.5,-.5,0),(.5,-.5,0),(.5,.5,0),(-.5,.5,0),
                  (-.5,-.5,2),(.5,-.5,2),(.5,.5,2),(-.5,.5,2)]
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4]*6)
        mesh.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        xform = UsdGeom.XformCommonAPI(root)
        xform.SetRotate((0,0,30))
        cache = CabinetSlices(stage, {'cabinet':'/cabinet'}, {'cabinet':{'category':'cabinet'}},
                              {'origin':[-5,-5], 'resolution':.25, 'blocked':np.zeros((40,40),bool)})
        before = cache.at(1)['cabinet']
        vertices = cache._world_vertices['/cabinet/door'][1]
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())
        np.testing.assert_allclose(vertices, [tuple(matrix.Transform(Gf.Vec3d(*p))) for p in points])
        cache.at(.75)
        self.assertIs(vertices, cache._world_vertices['/cabinet/door'][1])
        xform.SetTranslate((2,0,0))
        after = cache.at(1)['cabinet']
        self.assertNotEqual(before, after)
        self.assertIsNot(vertices, cache._world_vertices['/cabinet/door'][1])

class CabinetRollbackTests(unittest.TestCase):
    def test_rejected_door_motion_preserves_absent_state_field(self):
        from types import SimpleNamespace
        from roboodyssey.scenes.isaac_env import IsaacVLNEnv, EnvConfig
        env=object.__new__(IsaacVLNEnv)
        env.config=EnvConfig(robot_body=None)
        env._np=np
        env._agent_position=np.array([1.5,1.5,1.5])
        env._objects={'cabinet':{'geometry':{'world_aabb':{'min':[1.5,1.5,0],'max':[2,2,2]}}}}
        restored=[]
        layer=SimpleNamespace(ExportToString=lambda:'original',ImportFromString=lambda text:restored.append(text))
        env.stage=SimpleNamespace(GetSessionLayer=lambda:layer)
        env._cabinet_interaction_reachable=lambda *a:True
        env._author_cabinet_state=lambda *a:True
        env._refresh_vlm_navigation=lambda:None
        env._walkable=lambda p:True
        env.evaluation_navigation=lambda:dict(blocked=np.ones((4,4),bool),origin=[0,0],resolution=1.,radius=.1)
        result=env._set_cabinet_open('cabinet',True)
        self.assertFalse(result['success'])
        self.assertEqual(result['detail'],'cabinet_motion_blocks_scoring_pose')
        self.assertNotIn('cabinet_open',env._objects['cabinet'])
        self.assertEqual(restored,['original'])

class CabinetRelationTests(unittest.TestCase):
    def objects(self):
        return {'cab': {'object_id':'cab','category':'cabinet','room_id':'r','prim_path':'/cab',
            'geometry':{'world_aabb':{'min':[0,0,0],'max':[1,1,2]}},
            'physics':{'joints':[{'joint_type':'revolute','prim_path':'/cab/doors/joint'}]}},
            'item': {'object_id':'item','category':'bottle','room_id':'r','prim_path':'/item',
            'geometry':{'world_aabb':{'min':[.4,.4,1],'max':[.6,.6,1.5]}}}}

    def test_inside_top_nearby_held_and_ambiguity(self):
        from copy import deepcopy
        from roboodyssey.contracts.doors import cabinet_relation
        objects=self.objects()
        self.assertEqual(cabinet_relation(objects,'item')['cabinet_id'],'cab')
        objects['item']['geometry']['world_aabb']={'min':[.4,.4,2],'max':[.6,.6,2.3]}
        self.assertEqual(cabinet_relation(objects,'item')['status'],'none')
        objects=self.objects(); objects['item']['geometry']['world_aabb']['min'][0]=1.1
        objects['item']['geometry']['world_aabb']['max'][0]=1.3
        self.assertEqual(cabinet_relation(objects,'item')['status'],'none')
        objects=self.objects(); objects['item']['held']=True
        self.assertEqual(cabinet_relation(objects,'item')['status'],'none')
        objects=self.objects(); objects['other']=deepcopy(objects['cab']); objects['other']['object_id']='other'
        self.assertEqual(cabinet_relation(objects,'item')['status'],'ambiguous')

    def test_unsupported_door_and_moved_object(self):
        from roboodyssey.contracts.doors import cabinet_relation
        objects=self.objects(); objects['cab']['physics']['joints']=[]
        self.assertEqual(cabinet_relation(objects,'item')['status'],'none')
        objects=self.objects(); objects['item']['room_id']='elsewhere'
        self.assertEqual(cabinet_relation(objects,'item')['status'],'none')

class NativeNavigationTests(unittest.TestCase):
    def test_native_evidence_scores_and_replays_without_circle(self):
        from copy import deepcopy
        from roboodyssey.evaluation.native_navigation import NativeNavigation
        from roboodyssey.artifacts.layout import json_digest
        from roboodyssey.evaluation.task_metrics import load_reference
        goal={'goal_id':'g','goal_kind':'visit','target':{'object_ids':['object']},'success_criteria':{}}
        nav=NativeNavigation([goal],{'model':'test_whole_body'})
        a={'position':[0,0,0],'yaw_degrees':0};b={'position':[1,0,0],'yaw_degrees':0}
        event={'action':'move_forward','before':a,'after':b,'result':{'success':True}}
        nav.samples=[dict(pose=a,identity=nav.identity,standing_clear=True,goals_reached=[False]),
                     dict(pose=b,identity=nav.identity,standing_clear=True,goals_reached=[True])]
        nav.edges=[dict(event_sha256=json_digest(event),clear=True)]
        self.assertEqual(nav.hits([a,b],[event]),[1])
        self.assertEqual(nav.metric({'goals':[goal]},[a,b],[event])['score'],100)
        self.assertIsNone(nav.metric({'goals':[goal]},[a,b],[event])['path_efficiency'])
        with tempfile.TemporaryDirectory() as directory:
            ref=nav.save(directory,'task');loaded=load_reference(ref,directory)
            self.assertEqual(loaded.hits([a,b],[event]),[1])
            changed=deepcopy(event);changed['after']['yaw_degrees']=90
            with self.assertRaises(ValueError):loaded.hits([a,changed['after']],[changed])
        nav.samples[1]['standing_clear']=False
        with self.assertRaises(ValueError):nav.hits([a,b],[event])

    def test_native_uncertified_edge_is_rejected(self):
        from roboodyssey.evaluation.native_navigation import NativeNavigation
        nav=NativeNavigation([], {})
        with self.assertRaises(ValueError):nav.validate([{'action':'move_forward'}])

    def test_native_metrics_do_not_fall_back_for_transfer(self):
        from types import SimpleNamespace
        from roboodyssey.evaluation.task_metrics import prepare_reference
        env=SimpleNamespace(native_navigation_enabled=True)
        reference,grid=prepare_reference(env,{'goals':[{'goal_kind':'transfer'}]},'.')
        self.assertIsNone(grid)
        self.assertEqual(reference['reason'],'native_mixed_or_transfer_metric_not_implemented')
