"""Static triangle/box clearance audit of the nine authored robot poses.

Checks visible robot triangles against the room/furniture/procedural supply
boxes and package clearance with 2 mm contact tolerance. Also reports conservative mesh-AABB overlap
candidates for robot/robot and non-box props. It is not a locomotion planner.
Run with Isaac Python; the separating-axis routine itself is Isaac-free.
"""
from __future__ import annotations
import argparse
import itertools
from pathlib import Path
import numpy as np


def triangles_intersect_box(triangles, half):
    t = np.asarray(triangles, dtype=float)
    if not len(t):
        return np.zeros(0,dtype=bool)
    edges = np.roll(t,-1,axis=1)-t
    axes = [np.broadcast_to(a,(len(t),3)) for a in np.eye(3)]
    axes.append(np.cross(edges[:,0],edges[:,1]))
    for i in range(3):
        for a in np.eye(3):
            axes.append(np.cross(edges[:,i],a))
    hit = np.ones(len(t),dtype=bool)
    for axis in axes:
        projection=np.einsum('nij,nj->ni',t,axis)
        radius=np.abs(axis)@np.asarray(half)
        hit &= (projection.min(axis=1) <= radius) & (projection.max(axis=1) >= -radius)
    return hit


def boxes_intersect(matrix_a, half_a, matrix_b, half_b, tolerance=.002):
    """Separating axes for two transformed boxes, including containment.

    Matrices use column-vector convention and may include nonuniform scale.
    A separation of less than tolerance counts as contact, not penetration.
    """
    corners = np.array(list(itertools.product((-1., 1.), repeat=3)))
    ma, mb = np.asarray(matrix_a), np.asarray(matrix_b)
    pa = (corners * half_a) @ ma[:3, :3].T + ma[:3, 3]
    pb = (corners * half_b) @ mb[:3, :3].T + mb[:3, 3]
    ea, eb = ma[:3, :3].T, mb[:3, :3].T
    axes = [np.cross(e[i], e[(i+1)%3]) for e in (ea, eb) for i in range(3)]
    axes += [np.cross(a, b) for a in ea for b in eb]
    for axis in axes:
        length = np.linalg.norm(axis)
        if length < 1e-12:
            continue
        axis = axis / length
        a, b = pa @ axis, pb @ axis
        if min(a.max(), b.max()) - max(a.min(), b.min()) <= tolerance:
            return False
    return True


def run(app, cfg, views, assets):
    from pxr import Usd, UsdGeom
    from render_bedroom import init_scene
    from robot_builder import reposition_robot
    from reobservation import AGENT_IDS, VIEW_IDS, resolve_view
    stage,_,_,robots=init_scene(app,cfg,assets)
    def matrix(prim):
        return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    cubes=[]; props=[]; supply_boxes=[]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    for prim in stage.Traverse():
        path=str(prim.GetPath())
        if not path.startswith(('/World/Room/','/World/Furniture/','/World/Objects/')) or '/Floor/' in path:
            continue
        if prim.IsA(UsdGeom.Cube):
            m=matrix(prim); size=UsdGeom.Cube(prim).GetSizeAttr().Get()
            half=np.array([size/2]*3)-.002/np.linalg.norm(m[:3,:3],axis=0)
            corners=np.array(list(itertools.product((-size/2,size/2),repeat=3)))
            corners=(np.c_[corners,np.ones(8)]@m.T)[:,:3]
            if np.all(half>0):cubes.append((path,np.linalg.inv(m),half,corners.min(axis=0),corners.max(axis=0)))
            supply_boxes.append((path,m,np.array([size/2]*3)))
        elif prim.IsA(UsdGeom.Cylinder) and path.startswith('/World/Objects/pack_'):
            # Enclosing cuboid makes a clear result conservative for bottles.
            c = UsdGeom.Cylinder(prim)
            supply_boxes.append((path,matrix(prim),np.array([c.GetRadiusAttr().Get()]*2+[c.GetHeightAttr().Get()/2])))
        elif prim.IsA(UsdGeom.Mesh) and path.startswith('/World/Objects/'):
            points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            if len(points):
                p=(np.c_[points,np.ones(len(points))]@matrix(prim).T)[:,:3]
                props.append((path,p.min(axis=0),p.max(axis=0)))
        elif prim.IsA(UsdGeom.Boundable):
            # Lamp cylinders/cones and pillow spheres also need clearance.
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bounds.IsEmpty():
                props.append((path,np.array(bounds.GetMin()),np.array(bounds.GetMax())))
    report={'contact_tolerance_m':.002,'poses':{},'robot_pair_aabb_candidates':[], 'package_box_intersections':[]}
    for path,m,half in supply_boxes:
        if not path.startswith('/World/Objects/pack_'):
            continue
        owner = path.split('/')[3]
        for other,other_m,other_half in supply_boxes:
            if other.startswith('/World/Objects/'+owner+'/'):
                continue
            if boxes_intersect(m,half,other_m,other_half):
                report['package_box_intersections'].append([path,other])
    boxes_by_pose={}
    for agent in AGENT_IDS:
        meshes=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robots[agent]['geom_path']),Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible' or '/collisions/' in str(prim.GetPath()):
                continue
            mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get());indices=list(mesh.GetFaceVertexIndicesAttr().Get());counts=mesh.GetFaceVertexCountsAttr().Get()
            faces=[];start=0
            for count in counts:
                faces.extend((indices[start],indices[start+j],indices[start+j+1]) for j in range(1,count-1));start+=count
            if len(points) and faces:meshes.append((prim,np.c_[points,np.ones(len(points))],np.asarray(faces)))
        for state in VIEW_IDS:
            resolved=resolve_view(cfg,views,agent,state)
            reposition_robot(app,stage,resolved['robots'][agent],robots[agent])
            hits=[];boxes=[];prop_candidates=[]
            for prim,points,faces in meshes:
                p=points@matrix(prim).T;lo,hi=p[:,:3].min(axis=0),p[:,:3].max(axis=0);path=str(prim.GetPath());boxes.append((path,lo,hi))
                for box_path,inverse,half,box_lo,box_hi in cubes:
                    if np.any(hi<box_lo) or np.any(lo>box_hi):continue
                    local=(p@inverse.T)[:,:3]
                    if np.any(local.max(axis=0)<-half) or np.any(local.min(axis=0)>half):continue
                    triangles=local[faces]
                    candidates=np.all(triangles.min(axis=1)<=half,axis=1)&np.all(triangles.max(axis=1)>=-half,axis=1)
                    if np.any(triangles_intersect_box(triangles[candidates],half)):
                        hits.append([path,box_path])
                for other,l,u in props:
                    if np.all(np.minimum(hi,u)-np.maximum(lo,l)>.002):prop_candidates.append([path,other])
            boxes_by_pose[(agent,state)]=boxes
            report['poses'][agent+'/'+state]={'box_intersections':hits,'nonbox_prop_aabb_candidates':prop_candidates}
    for states in itertools.product(VIEW_IDS,repeat=3):
        for a,b in itertools.combinations(AGENT_IDS,2):
            for pa,la,ua in boxes_by_pose[(a,states[AGENT_IDS.index(a)])]:
                for pb,lb,ub in boxes_by_pose[(b,states[AGENT_IDS.index(b)])]:
                    if np.all(np.minimum(ua,ub)-np.maximum(la,lb)>.002):
                        report['robot_pair_aabb_candidates'].append({'states':list(states),'meshes':[pa,pb]})
    report['passed_box_checks']=not (report['package_box_intersections'] or any(p['box_intersections'] for p in report['poses'].values()))
    report['requires_nonbox_review']=bool(report['robot_pair_aabb_candidates'] or any(p['nonbox_prop_aabb_candidates'] for p in report['poses'].values()))
    return report


def main():
    from configuration import HERE, check_assets, digest
    from safety_cases import load_suite,resolve_scene,validate_suite
    from export_tasks import write_json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'.cache/safety-clearance.json')
    args=parser.parse_args();b,t,c,v=load_suite();validate_suite(b,t,c,v)
    cfg=resolve_scene(b,next(iter(c['worlds'].values())));assets=check_assets(cfg)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True})
    exit_code=0
    try:
        report=run(app,cfg,v,assets)
        report.update({'physical_config_sha256':digest(cfg),'views_sha256':digest(v),
                       'object_set':'cartons (also encloses the bottle geometry)'})
        write_json(args.output,report)
        print(f"[clearance] boxes={report['passed_box_checks']} nonbox_review={report['requires_nonbox_review']}",flush=True)
        if not report['passed_box_checks']:raise RuntimeError('Robot or package geometry intersects a scene box')
    except BaseException as error:
        exit_code=130 if isinstance(error,KeyboardInterrupt) else 1
        import traceback
        traceback.print_exc();raise
    finally:
        import omni.kit.app
        omni.kit.app.get_app().post_quit(exit_code)
        app.close()


if __name__=='__main__':main()
