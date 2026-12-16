"""Original r09 performance costume informed by visible reference styling.

Uses the editable r08 Nritya body and the existing deform skeleton. Does not read
the reference video or images, borrow textures, or reconstruct a person's face.
"""
from __future__ import annotations
import math
from pathlib import Path
import sys
import json
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_nritya_human_revision import (ARM, BODY, CONTROL, bind_mesh,
    camera_at, ease, make_mat, render, show_pose, build_pose_specs,
    _compute_hand_rest_axes, _reset_rig)

RED=(.274,.010,.027)
DEEP=(.178,.008,.023)
ZARI=(.52,.288,.100)
GLINT=(.70,.431,.172)
ALTARED=np.array([.35,.026,.027])


def select_weighted_mesh(name,vertices,faces,mat_slots,slots,arm,weights):
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata(vertices,[],faces);mesh.update()
    obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj)
    for m in mat_slots:mesh.materials.append(m)
    for polygon,slot in zip(mesh.polygons,slots):
        polygon.material_index=slot
        polygon.use_smooth=True
    groups={}
    for i,row in enumerate(weights):
        allowed=sorted(((n,w) for n,w in row.items() if w>1e-6),key=lambda q:-q[1])[:4]
        total=sum(w for _,w in allowed)
        if total<=1e-8:raise ValueError("Mesh has unattached vertices: "+name)
        for key,w in allowed:
            if key not in groups:groups[key]=obj.vertex_groups.new(name=key)
            groups[key].add([i],w/total,"REPLACE")
    obj.parent=arm
    mod=obj.modifiers.new("Rigify skin","ARMATURE");mod.object=arm
    return obj


def dress_base():
    for prefix,tone in (("Rehearsal costume | blouse",RED),("Rehearsal costume | fitted dhoti",DEEP)):
        o=bpy.data.objects[prefix]
        o.name=prefix.replace("Rehearsal costume","Stage costume")
        paint=o.data.color_attributes["TailoredFabric"]
        for v in paint.data:
            c=np.array(v.color[:3])
            old_g=np.array([.39,.19,.066])
            old_base=np.array([.014,.145,.162] if "blouse" in prefix else [.018,.080,.089])
            mix=np.clip(float((c-old_base)@(old_g-old_base))/float((old_g-old_base)@(old_g-old_base)),0,1)
            v.color=(*(np.asarray(tone)*(1-mix)+np.asarray(ZARI)*mix),1.0)
        m=o.data.materials[0]
        m.name="Stage silk | "+("crimson blouse" if "blouse" in prefix else "mulberry dhoti")
        p=m.node_tree.nodes.get("Principled BSDF");p.inputs["Roughness"].default_value=.46


def visiri(arm,red,gold):
    rows,cols=24,85
    vertices=[];faces=[];slots=[];weights=[]
    for j in range(rows):
        t=j/(rows-1)
        for i in range(cols):
            s=i/(cols-1)*2-1
            spread=.060+.161*t
            pleat=math.cos(s*math.pi*14)
            vertices.append((s*spread,-.157-.073*t-.026*(1-s*s)*t-.014*pleat*t, .936-.595*t+.035*s*s*t))
            thigh=.84*float(ease(.15,.95,t))
            lr=float(ease(-.66,.66,s))
            weights.append({"DEF-spine":1-thigh,"DEF-thigh.L":thigh*lr,"DEF-thigh.R":thigh*(1-lr)})
    for j in range(rows-1):
        t=(j+.5)/(rows-1)
        for i in range(cols-1):
            s=abs((i+.5)/(cols-1)*2-1)
            a=j*cols+i; b=a+1;c=a+cols;d=c+1
            faces.append((a,c,d,b))
            slots.append(int(s>.895 or t>.87 or (t>.81 and t<.85)))
    return select_weighted_mesh("Stage costume | hand-tailored visiri fan",vertices,faces,[red,gold],slots,arm,weights)


def diagonal_sash(arm,body,red,gold):
    # The two edges sit over the skinned torso, not over the forearm or unweighted space.
    verts=[];faces=[];slots=[];weights=[]
    tree=BVHTree.FromPolygons([v.co for v in body.data.vertices],[f.vertices for f in body.data.polygons])
    zone=[v for v in body.data.vertices if abs(v.co.x)<.208 and .86<v.co.z<1.38]
    blouse=bpy.data.objects["Stage costume | blouse"]
    cloth=BVHTree.FromPolygons([v.co for v in blouse.data.vertices],[p.vertices for p in blouse.data.polygons])
    p0=Vector((-.131,-.074,1.295));p1=Vector((.112,-.170,.932))
    across=Vector((.86,0,.51)).normalized()
    rows,cols=36,18
    for row in range(rows):
        t=row/(rows-1)
        c=p0.lerp(p1,t)
        for j in range(cols):
            s=j/(cols-1)*2-1
            v=c+across*((.035+.009*math.sin(math.pi*t))*s)
            start=Vector((v.x,-.55,v.z));towards=Vector((0,1,0))
            body_hit,*_=tree.ray_cast(start,towards,.55)
            cloth_hit,*_=cloth.ray_cast(start,towards,.55)
            hits=[h.y for h in (body_hit,cloth_hit) if h]
            if hits:v.y=min(hits)-.0045-.0020*math.sin(s*math.pi)
            verts.append(tuple(v))
            near=min(zone,key=lambda u:(u.co-v).length_squared)
            weights.append({body.vertex_groups[g.group].name:g.weight for g in near.groups})
    for r in range(rows-1):
        for j in range(cols-1):
            a=r*cols+j;faces.append((a,a+cols,a+cols+1,a+1))
            slots.append(int(j<3 or j>=cols-4 or r==0 or r==rows-2))
    select_weighted_mesh("Stage costume | gold-edged diagonal drape",verts,faces,[red,gold],slots,arm,weights)


def band(name,center,axis,radial,width,mat,arm,bone):
    base=Vector((0,1,0));u=axis.cross(base)
    if u.length_squared<1e-6:u=axis.cross(Vector((1,0,0)))
    u.normalize();v=axis.cross(u).normalized()
    pts=[];faces=[]
    n=40
    for z,r in ((-width*.5,1),(-width*.39,1.065),(width*.39,1.065),(width*.5,1)):
        for i in range(n):
            a=math.tau*i/n
            q=center+axis*z+r*(u*math.cos(a)*radial[0]+v*math.sin(a)*radial[1])
            pts.append(tuple(q))
    for row in range(3):
        for i in range(n):
            a=row*n+i;b=row*n+(i+1)%n
            faces.append((a,b,b+n,a+n))
    select_weighted_mesh(name,pts,faces,[mat],[0]*len(faces),arm,[{bone:1}]*len(pts))


def ellipsoids(name, specs, mats, arm,bone):
    pts=[];faces=[];slots=[]
    for center,size,slot in specs:
        i0=len(pts);n,m=12,8
        for j in range(m):
            e=math.pi*(j+.12)/(m-.76)
            for i in range(n):
                a=math.tau*i/n
                pts.append((center.x+size[0]*math.sin(e)*math.cos(a),
                            center.y+size[1]*math.sin(e)*math.sin(a),
                            center.z+size[2]*math.cos(e)))
        for row in range(m-1):
            for i in range(n):
                a=i0+row*n+i;b=i0+row*n+(i+1)%n
                faces.append((a,b,b+n,a+n));slots.append(slot)
        faces+= [tuple(i0+i for i in range(n-1,-1,-1)),tuple(i0+(m-1)*n+i for i in range(n))]
        slots += [slot,slot]
    return select_weighted_mesh(name,pts,faces,mats,slots,arm,[{bone:1}]*len(pts))


def ornament(arm,gold,bright,red,white):
    hair=bpy.data.objects["Hair | center-part sculpt"]
    crown=BVHTree.FromPolygons([v.co for v in hair.data.vertices],[p.vertices for p in hair.data.polygons])
    def hair_front(x,z,backup):
        hit,*_=crown.ray_cast(Vector((x,-.35,z)),Vector((0,1,0)),.43)
        return hit.y-.0048 if hit else backup
    band("Ornament | oddiyanam",(Vector((0,-.026,.926))),Vector((0,0,1)),(.139,.104),.017,gold,arm,"DEF-spine")
    ellipsoids("Ornament | waist beadwork",[
        (Vector((.117*math.sin(a),-.150+.026*(1-math.cos(a)),.925-.011*math.cos(a))),(.0054,.0041,.0062),i%2)
        for i,a in enumerate(np.linspace(-1.19,1.19,23))
    ]+[ (Vector((0,-.151,.917)),(.025,.009,.017),0),(Vector((0,-.158,.918)),(.008,.004,.009),2) ],[gold,bright,red],arm,"DEF-spine")
    ellipsoids("Ornament | short temple necklace",[
        (Vector((t*.072,-.121-.045*(1-t*t),1.266-.080*(1-t*t))),(.0048,.0043,.0047),i%2)
        for i,t in enumerate(np.linspace(-.98,.98,29))
    ]+[(Vector((0,-.174,1.178)),(.013,.005,.017),0)], [gold,bright],arm,"DEF-spine.003")
    for side,sign in (("L",1),("R",-1)):
        pose=arm.data.bones
        prev=pose[f"DEF-forearm.{side}"].head_local
        hand=pose[f"DEF-hand.{side}"].head_local
        fore=(hand-prev).normalized()
        for j in range(4):
            band(f"Ornament | bracelet {side}{j}",hand-fore*(.013+.009*j),fore,(.025,.023),.0035,
                 gold if j%2==0 else red,arm,f"DEF-forearm.{side}.001")
        ankle=pose[f"DEF-foot.{side}"].head_local+Vector((0,0,.061))
        band(f"Ornament | salangai tie {side}",ankle,Vector((0,0,1)),(.039,.034),.025,red,arm,f"DEF-shin.{side}.001")
        bells=[]
        for row in range(2):
            for i in range(16):
                angle=math.tau*(i+.5*row)/16
                pos=ankle+Vector((.040*math.cos(angle),.035*math.sin(angle),(.011*row-.006)))
                bells.append((pos,(.005,.0048,.0052),1 if i%4 else 0))
        ellipsoids(f"Ornament | ankle bells {side}",bells,[gold,bright],arm,f"DEF-shin.{side}.001")
        ellipsoids(f"Ornament | jhumka {side}",[
            (Vector((sign*.070,-.039,1.507)),(.004,.004,.005),1),
            (Vector((sign*.073,-.040,1.490)),(.0095,.0090,.011),0),
            *[(Vector((sign*.073+.0076*math.cos(i*math.tau/9),-.040+.0064*math.sin(i*math.tau/9),1.481)),(.0023,.0023,.0024),1) for i in range(9)],
        ],[gold,bright],arm,"DEF-spine.006")
    buds=[]
    for i,a in enumerate(np.linspace(-.97,1.79,30)):
        center=Vector((.050*math.cos(a),.084+.032*math.sin(a),1.562+.043*math.sin(a)))
        for j in range(3):
            rot=(j*math.tau/3+i*.29)
            buds.append((center+Vector((.004*math.cos(rot),.004*math.sin(rot),.0025*math.sin(rot))),
                (.0038,.0037,.0041),1 if i%11 in (4,5) else 0))
    for i,x in enumerate(np.linspace(-.053,.053,17)):
        t=x/.053
        z=1.633-.012*t*t
        o=Vector((x,hair_front(x,z,-.115+.016*t*t),z))
        buds.extend([
           (o+Vector((.003*math.cos(j*math.tau/3+i*.2),.003*math.sin(j*math.tau/3+i*.2),.0025)),(.0039,.0035,.0042),0)
           for j in range(3)
        ])
    ellipsoids("Hair | jasmine and red blossom wrap",buds,[white,red],arm,"DEF-spine.006")
    chain=[]
    for j in range(23):
        t=j/22
        x=.050*(1-t)**3 if j%2 else -.050*(1-t)**3
        z=1.576+.064*t
        chain.append((Vector((x,hair_front(x,z,-.122+.040*t),z)),(.0034,.0026,.0027),j%2))
    ellipsoids("Ornament | maang tikka chain",chain+[(Vector((0,-.131,1.570)),(.0084,.0026,.0091),0)],[gold,bright],arm,"DEF-spine.006")


def dress_makeup(body, arm):
    skin=body.data.color_attributes.get("NrityaSkin")
    if skin is None:return
    tips={}
    for side in ("L","R"):
        tips[side]=[arm.data.bones[f"DEF-{n}.03.{side}"].tail_local.copy() for n in ("thumb","f_index","f_middle","f_ring","f_pinky")]
    for v in body.data.vertices:
        x,y,z=v.co
        value=np.array(skin.data[v.index].color[:3])
        front=float(ease(.093,.133,-y))
        c=math.exp(-(((abs(x)-.042)/.022)**2+((z-1.505)/.016)**2))*front*.21
        lip=math.exp(-((x/.026)**4+((z-1.471)/.0053)**2))*front*.42
        value=value*(1-c)+np.array([.31,.086,.081])*c
        value=value*(1-lip)+np.array([.31,.050,.069])*lip
        if abs(x)>.34:
            d=min((v.co-t).length for t in tips["L" if x>0 else "R"])
            weight=.38*(1-float(ease(.002,.014,d)))
            value=value*(1-weight)+ALTARED*weight
        skin.data[v.index].color=(*value,1)


def stage_lighting():
    for o in bpy.context.scene.objects:
        if o.type=="LIGHT":o.hide_render=True
    sv=bpy.context.scene
    lamps=[
        ("Bhairavi key",(-2.4,-4.0,3.1),(1,.86,.74),440,2.7),
        ("Bhairavi red rim",(-1.9,.9,.70),(1,.034,.012),72,1.5),
        ("Bhairavi blue rim",(1.55,1.4,1.9),(.04,.18,1),97,1.6),
        ("Bhairavi front fill",(2.4,-2.6,2.8),(.78,.87,1),210,2.3),
    ]
    for n,pos,color,energy,size in lamps:
        data=bpy.data.lights.new(n,"AREA");data.color=color;data.energy=energy;data.size=size
        o=bpy.data.objects.new(n,data);bpy.context.collection.objects.link(o)
        o.location=pos;o.rotation_euler=(Vector((0,-.03,1.0))-o.location).to_track_quat("-Z","Y").to_euler()
    bk=sv.world.node_tree.nodes.get("Background")
    bk.inputs["Color"].default_value=(.09,.082,.14,1);bk.inputs["Strength"].default_value=.50
    floor=bpy.data.objects.get("Stage_Floor")
    if floor:
        m,p=make_mat("Stage | dark natural wood",(.10,.039,.018),.35)
        floor.data.materials.clear();floor.data.materials.append(m)


def main():
    argv=sys.argv[sys.argv.index("--")+1:]
    out=Path(argv[0]);version=argv[1]
    if not bpy.data.filepath.endswith("nritya-human-dancer-r08.blend"):raise ValueError("Use the approved r08 body")
    stem=f"nritya-bhairavi-style-{version}"
    blend=out/f"{stem}.blend";glb=out/f"{stem}.glb"
    if blend.exists() or glb.exists():raise FileExistsError("Use a new version; no originals are overwritten")
    arm=bpy.data.objects[ARM];body=bpy.data.objects[BODY];ctrl=bpy.data.objects[CONTROL]
    if len(arm.data.bones)!=75:raise ValueError("Wrong live retarget armature")
    dress_base()
    silk,sp=make_mat("Bhairavi | layered cranberry pleats",(.285,.012,.031),.49)
    sp.inputs["Sheen Weight"].default_value=.21
    gold,_=make_mat("Bhairavi | bronze zari",ZARI,.43,.49)
    bright,_=make_mat("Bhairavi | hammered gilt accents",GLINT,.34,.57)
    red,_=make_mat("Bhairavi | red glass",(.37,.018,.025),.33,.15)
    white,_=make_mat("Bhairavi | small ivory blossoms",(.83,.76,.61),.63)
    fan=visiri(arm,silk,gold);diagonal_sash(arm,body,silk,gold);ornament(arm,gold,bright,red,white)
    dress_makeup(body,arm)
    stage_lighting()
    s=bpy.context.scene
    specs={pid:fn for pid,_,fn,_,_ in build_pose_specs(ctrl,arm,_compute_hand_rest_axes(ctrl))}
    show_pose("U01_neutral_apose",specs,ctrl)
    bpy.ops.object.select_all(action="DESELECT")
    picked=[arm,*[o for o in s.objects if o.parent==arm and o.type=="MESH" and not o.hide_render]]
    for o in picked:o.select_set(True)
    bpy.context.view_layer.objects.active=arm
    bpy.ops.export_scene.gltf(filepath=str(glb),export_format="GLB",export_yup=True,
                             use_selection=True,export_skins=True,export_morph=True,
                             export_morph_normal=False,export_morph_tangent=False,export_animations=False)
    cam=camera_at("Bhairavi | stage full body",(.55,-4.9,1.37),(0,-.04,.86),1.91)
    s.camera=cam
    for area in [a for screen in bpy.data.screens for a in screen.areas if a.type=="VIEW_3D"]:
        area.spaces.active.region_3d.view_perspective="CAMERA"
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    print("STYLE_STAGE_READY",blend,flush=True)
    render(s,cam,out/f"{stem}-front.png")
    show_pose("L02_araimandi",specs,ctrl)
    render(s,cam,out/f"{stem}-half-sit.png")
    show_pose("U09_pataka_arm",specs,ctrl)
    palm=arm.pose.bones["DEF-f_middle.01.L"].head
    detail=camera_at("Bhairavi | hand detail",palm+Vector((.33,-1.7,.65)),palm,.30)
    render(s,detail,out/f"{stem}-hand.png")
    show_pose("U01_neutral_apose",specs,ctrl)
    portrait=camera_at("Bhairavi | makeup and ornaments",(.1,-3.4,1.56),(0,-.10,1.465),.52)
    render(s,portrait,out/f"{stem}-face.png")
    totals=[sum(w.weight for w in v.groups) for v in fan.data.vertices]
    assert all(.9999<x<1.0001 for x in totals)
    (out/f"{stem}-provenance.json").write_text(json.dumps({
      "base":"nritya-human-dancer-r08.blend","design_reference":"https://www.youtube.com/watch?v=XOKctooOlHI",
      "copied_media":False,"performer_identity_reproduction":False,"included_rig_bones":75,
      "fan_vertices":len(fan.data.vertices),"fan_weight_range":[min(totals),max(totals)]},indent=2))
    print("VERDICT: PASS",flush=True)

if __name__=="__main__":main()
