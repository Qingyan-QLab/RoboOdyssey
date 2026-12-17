"""Local continuous connectors for a disconnected conservative occupancy grid."""
import math
from .navigation import _parents_from_goal,cell_world

def connect(grid,origin,rooms,pose,edge):
    # Temporary proof edges only. Never clear a frozen or dynamic occupancy cell.
    import numpy as np
    reached=set(_parents_from_goal(grid,origin))
    if not reached:
        return []
    labels=grid['room_labels']
    ids=grid['room_ids']
    required={ids.index(r)+1 for r in rooms}
    links={}
    proof=[]
    def border(cells):
        return sorted((x,y) for x,y in cells if any(
            (x+i,y+j) not in cells for i,j in ((1,0),(-1,0),(0,1),(0,-1))))
    for label in sorted(required):
        if any(labels[y][x]==label for x,y in reached):
            continue
        dest={(x,y) for y,row in enumerate(labels) for x,v in enumerate(row)
              if v==label and not grid['static_occupancy'][y][x] and not grid['dynamic_occupancy'][y][x]}
        if not dest:
            continue
        left=border(reached)
        right=border(dest)
        targets=np.asarray(right)
        pairs=[]
        for a in left:
            ds=((targets-a)**2).sum(axis=1)
            for j in np.argsort(ds)[:6]:
                if ds[j]*grid['resolution']**2<=2.0**2:
                    pairs.append((int(ds[j]),a,right[j]))
        # Vary the line through each proposed gap in 1 cm increments.
        for _,a,b in sorted(pairs)[:160]:
            u,v=[cell_world(grid,c)[:2]+[pose[2]] for c in (a,b)]
            if not (edge(u,u) and edge(v,v)):
                continue
            length=math.dist(u,v)
            unit=[(u[1]-v[1])/length,(v[0]-u[0])/length]
            for cm in (0,1,-1,2,-2,4,-4,6,-6,8,-8):
                pts=[u,v] if not cm else [u,*[[p[0]+cm*.01*unit[0],p[1]+cm*.01*unit[1],p[2]] for p in (u,v)],v]
                if all(edge(x,y) and edge(y,x) and edge(y,y) for x,y in zip(pts,pts[1:])):
                    links.setdefault(a,[]).append(b)
                    links.setdefault(b,[]).append(a)
                    grid['_swept_links']=links
                    proof.append(dict(room=ids[label-1],points=pts,offset_cm=cm))
                    reached=set(_parents_from_goal(grid,origin))
                    break
            else:
                continue
            break
    return proof
