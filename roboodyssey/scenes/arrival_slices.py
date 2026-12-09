"""Cached target-height occupancy of authored cabinet collision meshes."""
import numpy as np


class CabinetSlices:
    def __init__(self, stage, prim_paths, objects, navigation):
        from pxr import Usd, UsdGeom, UsdPhysics

        self.grid = navigation
        self.stage = stage
        self.parts = {}
        self.cache = {}
        self._world_vertices = {}
        tracked = set(prim_paths.values())
        for oid, obj in objects.items():
            if str(obj.get('category', '')).casefold() != 'cabinet' or oid not in prim_paths:
                continue
            path = prim_paths[oid]
            root = stage.GetPrimAtPath(path)
            if not root:
                continue
            parts = []
            for prim in Usd.PrimRange(root):
                child = str(prim.GetPath())
                if any(other != path and other.startswith(path + '/') and
                       (child == other or child.startswith(other + '/')) for other in tracked):
                    continue
                collision = UsdPhysics.CollisionAPI(prim)
                if not prim.HasAPI(UsdPhysics.CollisionAPI) or collision.GetCollisionEnabledAttr().Get() is False:
                    continue
                if not prim.IsA(UsdGeom.Mesh):
                    # Some authored collision components put the API on the mesh's parent.
                    children = list(prim.GetChildren())
                    approximation = prim.GetAttribute('physics:approximation')
                    if (not prim.IsA(UsdGeom.Xform) or not approximation
                            or approximation.Get() != 'meshSimplification'
                            or len(children) != 1 or not children[0].IsA(UsdGeom.Mesh)
                            or children[0].GetChildren()
                            or str(children[0].GetPath()) in tracked):
                        parts = []
                        break
                    mesh_prim = children[0]
                    points = UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get()
                    if not points:
                        parts = []
                        break
                    parts.append((mesh_prim, points, None))
                    continue
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                faces = mesh.GetFaceVertexCountsAttr().Get()
                if not points or not indices or not faces:
                    parts = []
                    break
                triangles = []
                offset = 0
                for count in faces:
                    triangles.extend((indices[offset], indices[offset+j], indices[offset+j+1])
                                     for j in range(1, count-1))
                    offset += count
                parts.append((prim, points, np.asarray(triangles, dtype=int)))
            if parts:
                self.parts[oid] = parts

    def at(self, height):
        from pxr import UsdGeom

        transform = UsdGeom.XformCache()
        grid = self.grid
        origin = np.asarray(grid['origin'])
        step = grid['resolution']
        rows, cols = grid['blocked'].shape
        result = {}
        for oid, parts in self.parts.items():
            matrices = [transform.GetLocalToWorldTransform(prim) for prim, _, _ in parts]
            key = (oid, height, tuple(tuple(v for row in matrix for v in row) for matrix in matrices))
            if key not in self.cache:
                cells = set()
                uncertain = False
                for (prim, points, faces), matrix in zip(parts, matrices):
                    path = str(prim.GetPath())
                    transform_key = tuple(v for row in matrix for v in row)
                    cached = self._world_vertices.get(path)
                    if cached is None or cached[0] != transform_key:
                        # USD uses row vectors. Transform the mesh once per live
                        # pose, not once per target height. Door motion replaces
                        # the entry, so a closed-door mesh cannot survive opening.
                        xyz = np.asarray(points, dtype=float)
                        matrix_array = np.asarray(matrix, dtype=float)
                        vertices = xyz @ matrix_array[:3, :3] + matrix_array[3, :3]
                        self._world_vertices[path] = (transform_key, vertices)
                    else:
                        vertices = cached[1]
                    if not vertices[:, 2].min() <= height <= vertices[:, 2].max():
                        continue
                    if faces is None:
                        # Bound the simplified collider by the source mesh's world AABB.
                        xy = (vertices[:, :2] - origin) / step
                        lo = np.floor(xy.min(axis=0)).astype(int)
                        hi = np.floor(xy.max(axis=0)).astype(int)
                        start, stop = max(0, lo[0]), min(cols, hi[0]+1)
                        for y in range(max(0, lo[1]), min(rows, hi[1]+1)):
                            cells.update(range(y*cols+start, y*cols+stop))
                        continue
                    segments = []
                    triangles = vertices[faces]
                    heights = triangles[:, :, 2]
                    active = (heights.min(axis=1) <= height) & (heights.max(axis=1) >= height)
                    for tri in triangles[active]:
                        if np.any(np.all(tri[:, 2] == height)):
                            uncertain = True
                            break
                        hits = [a[:2] + (b-a)[:2] * ((height-a[2])/(b[2]-a[2]))
                                for a, b in zip(tri, np.roll(tri, -1, axis=0))
                                if (a[2] > height) != (b[2] > height)]
                        if len(hits) == 2:
                            segments.append(hits)
                    if uncertain:
                        break
                    for a, b in segments:
                        # Mark every cell touched by a segment by splitting at grid crossings.
                        a, b = (a-origin)/step, (b-origin)/step
                        parameters = [0., 1.]
                        for axis in (0, 1):
                            delta = b[axis]-a[axis]
                            if delta:
                                parameters.extend((v-a[axis])/delta for v in
                                                  range(int(np.floor(min(a[axis], b[axis])))+1,
                                                        int(np.ceil(max(a[axis], b[axis])))))
                        parameters.sort()
                        samples = parameters + [(x+y)/2 for x, y in zip(parameters, parameters[1:])]
                        for t in samples:
                            x, y = np.floor(a + (b-a)*t).astype(int)
                            if 0 <= x < cols and 0 <= y < rows:
                                cells.add(int(y*cols+x))
                    if not segments:
                        uncertain = True
                        break
                    limits = np.asarray(segments)[:, :, 1]
                    first = max(0, int(np.floor((limits.min()-origin[1])/step)))
                    last = min(rows, int(np.ceil((limits.max()-origin[1])/step))+1)
                    for y in range(first, last):
                        h = origin[1]+(y+.5)*step
                        crossings = sorted({round(a[0]+(b[0]-a[0])*(h-a[1])/(b[1]-a[1]), 8)
                                            for a, b in segments if (a[1]>h) != (b[1]>h)})
                        if len(crossings) % 2:
                            uncertain = True
                            break
                        for l, r in zip(crossings[::2], crossings[1::2]):
                            start = max(0, int(np.ceil((l-origin[0])/step-.5)))
                            stop = min(cols, int(np.floor((r-origin[0])/step-.5))+1)
                            cells.update(range(y*cols+start, y*cols+stop))
                    if uncertain:
                        break
                self.cache[key] = None if uncertain else sorted(cells)
            if self.cache[key] is not None:
                result[oid] = self.cache[key]
        return result
