"""Frozen-data runtime helpers. Adapted from MIT-licensed sources; see LICENSE."""
from __future__ import annotations

import hashlib

import json

POLICY = 'environment_open_doors_v1'

def profile_digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def door_records(navigation: dict) -> dict:
    return {d['object_id']: d for d in navigation.get('environment_setup', {}).get('doors', [])}

def collision_bounds(entity: dict, navigation: dict) -> list[dict]:
    door = door_records(navigation).get(entity['object_id'])
    if door:
        return [c['world_aabb'] for c in door['colliders']]
    bounds = entity.get('geometry', {}).get('world_aabb') or entity.get('world_aabb')
    return [bounds] if bounds else []

def apply_open_doors(stage, profile: dict | None) -> dict:
    """Author the exact saved poses into the session layer, retaining collisions.

    Safe to repeat. The source USDZ stays unchanged. Bodies are held kinematic
    and joints disabled so physics cannot close an environment-opened door.
    """
    if not profile:
        return {'policy': 'authored', 'door_count': 0}
    if profile.get('policy') != POLICY:
        raise ValueError('unsupported environment door policy')
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for door in profile['doors']:
            root = stage.GetPrimAtPath(door['prim_path'])
            if not root:
                raise ValueError('missing door prim: ' + door['prim_path'])
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdPhysics.Joint):
                    UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
            for body in door['bodies']:
                prim = stage.GetPrimAtPath(body['prim_path'])
                if not prim:
                    raise ValueError('missing door body: ' + body['prim_path'])
                xform = UsdGeom.Xformable(prim)
                op = xform.MakeMatrixXform()
                xform.SetResetXformStack(True)
                op.Set(Gf.Matrix4d(*[v for row in body['world_matrix4x4'] for v in row]))
    return {'policy': POLICY, 'door_count': len(profile['doors']), 'profile_sha256': profile_digest(profile)}

def verify_open_doors(stage, profile: dict, *, tolerance: float = 1e-4) -> dict:
    """Independently compare composed USD collider bounds with planning geometry."""
    from pxr import Gf, Usd, UsdGeom
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
    rows = []
    for door in profile['doors']:
        error = 0.
        for collider in door['colliders']:
            prim = stage.GetPrimAtPath(collider['prim_path'])
            if not prim:
                raise ValueError('missing collider: ' + collider['prim_path'])
            if 'face_index' in collider:
                mesh = UsdGeom.Mesh(prim)
                counts = list(mesh.GetFaceVertexCountsAttr().Get())
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                points = mesh.GetPointsAttr().Get()
                index = collider['face_index']
                offset = sum(counts[:index])
                matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                vertices = [matrix.Transform(Gf.Vec3d(points[i])) for i in indices[offset:offset+counts[index]]]
                actual = {'min': [min(p[i] for p in vertices) for i in range(3)],
                          'max': [max(p[i] for p in vertices) for i in range(3)]}
            else:
                box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                actual = {'min': list(box.GetMin()), 'max': list(box.GetMax())}
            expected = collider['world_aabb']
            error = max(error, max(abs(actual[k][i] - expected[k][i]) for k in ('min', 'max') for i in range(3)))
        if error > tolerance:
            raise ValueError(f'open-door USD/planning geometry mismatch: {door["object_id"]}: {error}')
        rows.append({'object_id': door['object_id'], 'max_bounds_error_m': error})
    return {'status': 'passed', 'scope': 'usd_collider_bounds_not_physics_rollout', 'doors': rows}


def cabinet_open_transforms(stage, root_path, joint_records):
    """Compute open leaf world transforms from authored revolute joint frames."""
    from pxr import Gf, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    result = {}
    for record in joint_records:
        path = record['prim_path']
        if record.get('joint_type') != 'revolute' or not path.startswith(root_path + '/doors/'):
            continue
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path))
        if not joint:
            raise ValueError('missing cabinet revolute joint: ' + path)
        parents = joint.GetBody0Rel().GetTargets()
        leaves = joint.GetBody1Rel().GetTargets()
        if len(parents) != 1 or len(leaves) != 1 or not str(leaves[0]).startswith(root_path + '/doors/'):
            raise ValueError('unsupported cabinet joint bodies: ' + path)
        parent = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(parents[0]))
        local = joint.GetLocalRot0Attr().Get()
        pivot = parent.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        axis = {'X': Gf.Vec3d(1, 0, 0), 'Y': Gf.Vec3d(0, 1, 0), 'Z': Gf.Vec3d(0, 0, 1)}[joint.GetAxisAttr().Get()]
        axis = parent.TransformDir(Gf.Rotation(Gf.Quatd(local.GetReal(), Gf.Vec3d(local.GetImaginary()))).TransformDir(axis)).GetNormalized()
        delta = float(record['open_position']) - float(record['closed_position'])
        before = Gf.Matrix4d(1).SetTranslate(-pivot)
        rotation = Gf.Matrix4d(1).SetRotate(Gf.Rotation(axis, delta))
        after = Gf.Matrix4d(1).SetTranslate(pivot)
        leaf = stage.GetPrimAtPath(leaves[0])
        world = cache.GetLocalToWorldTransform(leaf) * before * rotation * after
        result[str(leaves[0])] = world
    return result


def cabinet_relation(objects, target_id):
    """Find an operable enclosing cabinet from current 3-D geometry.

    USD ancestry is preferred when available. Otherwise require the target center and a majority of its 3-D
    AABB volume inside a unique cabinet, not just a 2-D overlap. This is
    structural evidence for a prerequisite, not proof of manipulation reach.
    Ambiguities are returned explicitly so callers cannot silently guess.
    """
    import math
    from .state import geometry

    entities = objects if isinstance(objects, dict) else {o['object_id']: o for o in objects}
    target = entities.get(target_id, {})
    none = dict(status='none', cabinet_id=None, candidates=[], evidence=None)
    if target.get('held') or target.get('category', '').casefold() == 'cabinet':
        return none
    def bounds(obj):
        box = geometry(obj).get('world_aabb')
        if (not box or any(len(box.get(k, [])) != 3 for k in ('min', 'max'))
                or not all(math.isfinite(v) for k in ('min', 'max') for v in box[k])
                or any(a >= b for a, b in zip(box['min'], box['max']))):
            return None
        return box
    box = bounds(target)
    if box is None:
        return none
    ancestry, enclosed = [], []
    for oid, cabinet in entities.items():
        root = cabinet.get('prim_path', '')
        if (cabinet.get('category', '').casefold() != 'cabinet' or not root
                or not any(j.get('joint_type') == 'revolute'
                           and j.get('prim_path', '').startswith(root + '/doors/')
                           for j in cabinet.get('physics', {}).get('joints', []))):
            continue
        if target.get('room_id') != cabinet.get('room_id'):
            continue
        outer = bounds(cabinet)
        if outer is None:
            continue
        center = [(a+b)/2 for a,b in zip(box['min'], box['max'])]
        volume = math.prod(box['max'][i]-box['min'][i] for i in range(3))
        overlap = math.prod(max(0., min(box['max'][i], outer['max'][i]) -
                                max(box['min'][i], outer['min'][i])) for i in range(3))
        inside = all(outer['min'][i] <= center[i] <= outer['max'][i] for i in range(3))
        # Some contents protrude above a shelf envelope; reject objects resting
        # on top, but do not require every millimetre of a bottle to be enclosed.
        if not inside or overlap / volume <= .5 or box['min'][2] >= outer['max'][2] - .005:
            continue
        enclosed.append(oid)
        if target.get('prim_path', '').startswith(root + '/'):
            ancestry.append(oid)
    matches = sorted(ancestry or enclosed)
    return dict(status='matched' if len(matches) == 1 else 'ambiguous' if matches else 'none',
                cabinet_id=matches[0] if len(matches) == 1 else None, candidates=matches,
                evidence='usd_ancestry_and_3d_containment' if ancestry else '3d_containment' if matches else None)
