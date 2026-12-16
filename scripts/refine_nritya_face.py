"""Refine the v03 Nritya eyelid silhouettes without replacing the dancer."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector, kdtree
from mathutils.bvhtree import BVHTree

sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_nritya_human_revision import ARM, BODY, bind_mesh, camera_at, render


def sphere_surface(x, z, cx, offset_y=0.0):
    r = ((x-cx)/.0130)**2 + ((z-1.5324)/.0122)**2
    return -.1208 - .0136 * math.sqrt(max(.0, 1-r)) + offset_y


def tint_iris(eye, cx):
    colors = eye.data.color_attributes["IrisColor"].data
    for vert, color in zip(eye.data.vertices, colors):
        x, y, z = vert.co
        r = math.hypot((x-cx)/.0130,(z-1.5324)/.0122)
        # Slightly larger coffee-brown iris and less luminous exposed sclera.
        # The pale corner falls off only towards the edge, not uniformly.
        white = tuple(c * (.70 - max(0, r-.57)*.13) for c in (.61,.53,.47))
        shade = .92 + .10 * math.sin(26 * math.atan2((z-1.5324)/.0122, (x-cx)/.0130))
        brown = (.096*shade,.048*shade,.028*shade)
        def edge(a,b,val):
            t = max(0, min(1,(val-a)/(b-a)))
            return t*t*(3-2*t)
        f = 1-edge(.59,.63,r) if y<-.1208 else 0
        rim = edge(.50,.61,r)
        pupil = 1-edge(.26,.29,r) if y<-.1208 else 0
        color.color = tuple((white[i]*(1-f)+brown[i]*(1-.48*rim)*f)*(1-pupil)+(.011,.008,.006)[i]*pupil for i in range(3))+(1,)
    eye.data.update()


def eyelid(side, top, arm, body, tree, near):
    cx = .0295 if side=="L" else -.0295
    side_sign = 1 if side=="L" else -1
    sign = 1 if top else -1
    coords = []
    closed = []
    line_strength = []
    surfaces = []
    columns = 57
    rows = 6
    for i in range(columns):
        u = (i/(columns-1)*2-1)*.9995
        dx = .0137*u
        x = cx+dx
        a = math.sqrt(max(0,1-u*u))
        z_gap = 1.5327 + .04 * dx * side_sign
        z_outer = z_gap + sign*(.0068*a + .0019*a**.65)
        z_rest = z_gap + (.0043*a if top else -.0049*a) + (0.0004*dx/.014)
        z_shut = z_gap - .00086*a + (.00012 if not top else -.00012)*a
        body_pos,*_ = tree.ray_cast(Vector((x,-.22,z_outer)),Vector((0,1,0)),.16)
        y_outer = (body_pos.y-.00038 if body_pos is not None else sphere_surface(x,z_outer,cx,-.00045))
        for j in range(rows):
            t = j/(rows-1)
            # Inner margin over the sclera, outer margin merges into facial skin.
            z = z_outer*(1-t)+z_rest*t
            close_z = z_outer*(1-t)+z_shut*t
            y_surface = sphere_surface(x,z,cx,-.00075)
            close_surface = sphere_surface(x,close_z,cx,-.00080)
            mix = min(1,t*1.4)
            y = (1-mix)*y_outer+mix*y_surface
            close_y = (1-mix)*y_outer+mix*close_surface
            # Keep an eye contour gap from exposing the sclera under extreme gaze.
            if t>.40:
                y=min(y,y_surface + .00031)
                close_y=min(close_y,close_surface + .00031)
            p=Vector((x,y,z))
            coords.append(p); closed.append((x,close_y,close_z))
            line_strength.append((max(0,(t-.63)/.37)**2) * (a**.8) * (.75 if top else .24))
            if i and j:
                last = i*rows+j
                q=(last-rows-1,last-rows,last,last-1)
                surfaces.append(q if top else q[::-1])
    name = f"Eyelid | {'upper' if top else 'lower'} {side}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(coords,[],surfaces)
    for poly in mesh.polygons:
        poly.use_smooth=True
    mesh.update()
    ob = bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(ob)
    mesh.materials.append(body.data.materials[0])
    color = mesh.color_attributes.new(name="NrityaSkin",type="FLOAT_COLOR",domain="POINT")
    source = body.data.color_attributes["NrityaSkin"]
    for i,p in enumerate(coords):
        nearest = near.find_n(p,4)
        mean = [sum(source.data[record[1]].color[j] for record in nearest)/len(nearest) for j in range(3)]
        k = line_strength[i]
        color.data[i].color = tuple(mean[j]*(1-k)+(.058,.028,.027)[j]*k for j in range(3)) + (1,)
    bind_mesh(ob,arm,"DEF-spine.006")
    ob.shape_key_add(name="Basis")
    key=ob.shape_key_add(name=f"NR_Blink_{side}",from_mix=False)
    for point,new in zip(key.data,closed):
        point.co=new
    return ob, abs(coords[columns//2*rows+rows-1].z-closed[columns//2*rows+rows-1][2])


def matched_brow(side):
    ob=bpy.data.objects.get("Brow "+side)
    if ob is None:
        return None
    ob.shape_key_add(name="Basis")
    k=ob.shape_key_add(name=f"NR_Brow_{side}")
    for p, v in zip(k.data,ob.data.vertices):
        x,y,z=v.co
        p.co.z+=.0031-.0008*min(1,abs(abs(x)-.0295)/.021)
        p.co.y-=.0009
    return ob


def main():
    argv=sys.argv[sys.argv.index("--")+1:]
    out=Path(argv[0]); rev=argv[1]; stem=f"nritya-bhairavi-style-{rev}"
    if not bpy.data.filepath.endswith("nritya-bhairavi-style-v03.blend"):
        raise ValueError("Use the v03 build as the separate predecessor")
    dst=out/f"{stem}.blend"; glb=out/f"{stem}.glb"
    if dst.exists() or glb.exists():
        raise FileExistsError("Use a new version; source files are never overwritten.")
    body=bpy.data.objects[BODY]; arm=bpy.data.objects[ARM]; scene=bpy.context.scene
    points=[v.co.copy() for v in body.data.vertices]
    tree=BVHTree.FromPolygons(points,[p.vertices for p in body.data.polygons])
    near=kdtree.KDTree(len(points))
    for i, v in enumerate(points):
        near.insert(v,i)
    near.balance()
    lids=[]
    for side,cx in (("L",.0295),("R",-.0295)):
        eye=bpy.data.objects[f"Iris_{side}"]
        mat=eye.data.materials[0]
        mat.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value=.34
        mat.node_tree.nodes.get("Principled BSDF").inputs["Coat Weight"].default_value=.09
        tint_iris(eye,cx)
        lids.extend(eyelid(side,upper,arm,body,tree,near) for upper in (True,False))
        matched_brow(side)
    assert len(arm.data.bones)==75
    assert all(.0025 < delta < .009 for _,delta in lids),[delta for _,delta in lids]
    # Blender 5.3's new shape-key tool creates keys at their full value.
    # Persist neutral meshes; playback applies only sample-driven values.
    for ob in scene.objects:
        keys=ob.data.shape_keys if ob.type=="MESH" else None
        if keys is not None:
            for key in keys.key_blocks:
                if key.name.startswith("NR_"):
                    key.value=0.0
    bpy.context.view_layer.update()
    old_cam=scene.camera
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [arm,*[o for o in scene.objects if o.parent==arm and o.type=="MESH" and not o.hide_render]]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active=arm
    bpy.ops.export_scene.gltf(filepath=str(glb),export_format="GLB",export_yup=True,
                             use_selection=True,export_skins=True,export_morph=True,
                             export_morph_normal=False,export_morph_tangent=False,export_animations=False)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.save_as_mainfile(filepath=str(dst))
    cam=camera_at("Bhairavi | less exaggerated eyes",(.38,-2.9,1.60),(0,-.10,1.472),.34)
    scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage=720,650,100
    render(scene,cam,out/f"{stem}-expression-open.png")
    body.data.shape_keys.key_blocks["NR_Blink_L"].value=.94
    body.data.shape_keys.key_blocks["NR_Blink_R"].value=.19
    body.data.shape_keys.key_blocks["NR_Smile_R"].value=.45
    for ob,_ in lids:
        side=ob.name[-1]
        ob.data.shape_keys.key_blocks[f"NR_Blink_{side}"].value=.94 if side=="L" else .19
    for obj in (bpy.data.objects.get("Brow L"),bpy.data.objects.get("Brow R")):
        if obj is not None and obj.data.shape_keys is not None:
            side=obj.name[-1]
            obj.data.shape_keys.key_blocks[f"NR_Brow_{side}"].value=.24 if side=="L" else .57
    bpy.context.view_layer.update()
    render(scene,cam,out/f"{stem}-expression-blink.png")
    scene.camera=old_cam
    proof={
        "predecessor":"nritya-bhairavi-style-v03.blend",
        "skinned_joint_count": len(arm.data.bones),
        "new_lid_geometry":{ob.name:round(delta*1000,2) for ob,delta in lids},
        "lid_metric":"center travel at full blink in mm",
        "scope":"articulated eyelids and eyebrows on an original stylized avatar, not a likeness or a temporal training result",
    }
    (out/f"{stem}-provenance.json").write_text(json.dumps(proof,indent=2),encoding="utf8")
    print("VERDICT: PASS",json.dumps(proof),flush=True)


if __name__=="__main__":
    main()
