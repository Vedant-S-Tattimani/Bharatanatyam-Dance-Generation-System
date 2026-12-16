"""Version the owner's Nritya Blender study in place without modifying the source."""
from __future__ import annotations
import json, math, sys, hashlib
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts/experimental"))
from phase3_pose_library import build_pose_specs
from phase3_pose_tests import _compute_hand_rest_axes, _reset_rig

BODY="HumanBody_Production"
ARM="Nritya_Export_Skeleton"
CONTROL="Nritya_Control_Rig"


def ease(lo,hi,x):
    a=np.clip((x-lo)/(hi-lo),0,1)
    return a*a*(3-2*a)


def make_mat(name, tone, rough=.5, metal=0.0):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    m.diffuse_color=(*tone,1)
    p=m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value=(*tone,1)
    p.inputs["Metallic"].default_value=metal
    p.inputs["Roughness"].default_value=rough
    return m,p


def apply_mesh_appearance(body):
    m,p=make_mat("Nritya | living skin",(.39,.207,.132),.55)
    p.inputs["Subsurface Weight"].default_value=.07
    p.inputs["Subsurface Radius"].default_value=(1.0,0.41,0.27)
    p.inputs["Subsurface Scale"].default_value=.012
    p.inputs["Specular IOR Level"].default_value=.39
    n=m.node_tree.nodes.new("ShaderNodeVertexColor"); n.layer_name="NrityaSkin"
    m.node_tree.links.new(n.outputs["Color"],p.inputs["Base Color"])
    tex=m.node_tree.nodes.new("ShaderNodeTexNoise");tex.inputs["Scale"].default_value=155
    tex.inputs["Detail"].default_value=2
    bump=m.node_tree.nodes.new("ShaderNodeBump");bump.inputs["Strength"].default_value=.14
    bump.inputs["Distance"].default_value=.0006
    m.node_tree.links.new(tex.outputs["Fac"],bump.inputs["Height"])
    m.node_tree.links.new(bump.outputs["Normal"],p.inputs["Normal"])
    color=body.data.color_attributes.new(name="NrityaSkin",type="FLOAT_COLOR",domain="POINT")
    for v in body.data.vertices:
        x,y,z=v.co
        front=float(ease(.075,.12,-y))
        cheek=math.exp(-(((abs(x)-.043)/.025)**2+((z-1.509)/.018)**2))*front
        lip=math.exp(-(((abs(x)/.031)**3)+((z-1.471+0.001*abs(x)/.03)/.0043)**2))*front
        knuckle=float(ease(.405,.503,abs(x))) *.052
        heel=math.exp(-((z-.026)/.022)**2)*.028
        vari=.015*math.sin(x*57+y*33+z*31)*math.cos(z*42-y*23)
        c=np.array([.40,.224,.149]) + vari + np.array([.05,-.023,-.035])*(cheek+knuckle+heel)
        c=(1-.55*lip)*c+.55*lip*np.array([.28,.095,.082])
        color.data[v.index].color=(*c.tolist(),1.0)
    body.data.materials.clear();body.data.materials.append(m)
    for o in (bpy.data.objects["Eye_L"],bpy.data.objects["Eye_R"]):
        mat=o.data.materials[0]
        be=mat.node_tree.nodes.get("Principled BSDF")
        be.inputs["Roughness"].default_value=.18
        be.inputs["Coat Weight"].default_value=.26
        be.inputs["Specular IOR Level"].default_value=.36


def sculpt_body(body,rig):
    """Constrain the edit to local contours, leaving bone anchors and source key deltas unchanged."""
    mesh=body.data; basis=mesh.shape_keys.key_blocks[0]
    xyz=np.array([tuple(v.co) for v in basis.data])
    work=xyz.copy()
    adj=[[] for _ in xyz]
    for edge in mesh.edges:
        i,j=edge.vertices; adj[i].append(j);adj[j].append(i)
    x,y,z=xyz.T
    shoulder=ease(.10,.17,np.abs(x))*(1-ease(.25,.32,np.abs(x)))*ease(1.15,1.23,z)*(1-ease(1.32,1.37,z))
    wrist=np.zeros(len(xyz))
    for side in ("L","R"):
        p=np.array(rig.data.bones[f"DEF-hand.{side}"].head_local)
        radius=np.linalg.norm(xyz-p,axis=1)
        wrist=np.maximum(wrist,1-ease(.022,.065,radius))
    knee=np.exp(-((z-.465)/.068)**2)*ease(.05,.1,np.abs(x))*(1-ease(.205,.25,np.abs(x)))
    feet=(1-ease(.055,.17,z))*ease(.05,.09,np.abs(x))
    hand=ease(.3,.47,np.abs(x))*ease(.83,.95,z)*(1-ease(1.02,1.13,z))
    weights=np.minimum(.23,(shoulder*.12+wrist*.23+knee*.15+feet*.14+hand*.18))
    # Two constrained Taubin pairs reduce local tessellation bumps without collapsing long fingers or seams.
    for factor in (.52,-.49,.43,-.41):
        avg=np.array([work[ns].mean(axis=0) if len(ns)>1 else work[i] for i,ns in enumerate(adj)])
        work+=factor*weights[:,None]*(avg-work)
    # Shift a few millimeters of body mass inside the unchanged skeleton: rounded deltoids,
    # continuous waist and knee landmarks; less hollow wrists without ballooning the palm.
    work[:,1]-=0.0014*shoulder*ease(.022,.07,-y)
    work[:,1]-=0.0049*knee*ease(.03,.09,-y)
    work[:,0]+=np.sign(x)*0.0038*np.exp(-((z-.985)/.087)**2)*ease(.078,.11,np.abs(x))*(1-ease(.162,.23,np.abs(x)))
    work[:,1]+=np.sign(y+.165)*wrist*.0018
    delta=work-xyz
    for key in mesh.shape_keys.key_blocks:
        for i, point in enumerate(key.data):
            point.co+=Vector(delta[i].tolist())
    mesh.update()
    return {"affected_vertices":int(np.count_nonzero(np.linalg.norm(delta,axis=1)>0.0006)),
            "sculpt_max_displacement_mm":float(np.max(np.linalg.norm(delta,axis=1)))*1000,
            "wrist_zone":int(np.count_nonzero(wrist>.30))}


def add_face_keys(body):
    basis=body.data.shape_keys.key_blocks[0]
    for kind in ("Blink_L","Blink_R","Smile_L","Smile_R","Brow_L","Brow_R","Jaw"):
        key=body.shape_key_add(name="NR_"+kind,from_mix=False)
        for i,seed in enumerate(basis.data):
            x,y,z=seed.co
            # Local anatomical envelopes, mirrored rather than driving the whole head.
            side=1 if kind.endswith("_L") else -1
            front=float(ease(.077,.114,-y))
            dz=dy=0.0
            if kind.startswith("Blink"):
                region=math.exp(-(((x-side*.0295)/.019)**2+((z-1.534)/.008)**2))*front
                dz=-.0073*region if z>1.532 else .0025*region
            elif kind.startswith("Smile"):
                region=math.exp(-(((x-side*.023)/.016)**2+((z-1.472)/.012)**2))*front
                dz=.0043*region;dy=-.0011*region
            elif kind.startswith("Brow"):
                region=math.exp(-(((x-side*.028)/.019)**2+((z-1.557)/.012)**2))*front
                dz=.0044*region
            else:
                region=math.exp(-((x/.023)**2+((z-1.458)/.014)**2))*front*float(1-ease(1.468,1.471,z))
                dz=-.0040*region
            if abs(dz)+abs(dy)>1e-7:
                key.data[i].co+=Vector((0,dy,dz))


def add_surface_layer(body, arm, mat_slots, name, margin, cloth_offset, trim, copy_psd=True):
    """Clip across mesh edges, interleaving shared cut points; don't paint extremities by height alone."""
    src=body.data
    points=[]; owner=[]; owner_map={}; faces=[]
    def store(local):
        ids, scalars, co, normal = local
        key=tuple(sorted((i,round(w,6)) for i,w in zip(ids,scalars) if w>1e-7))
        if key in owner_map:return owner_map[key]
        k=len(points);owner_map[key]=k;owner.append((ids,scalars,co))
        points.append(co+normal.normalized()*cloth_offset(co))
        return k
    for poly in src.polygons:
        ids=list(poly.vertices)
        v=[((i,),(1.0,),src.vertices[i].co.copy(),src.vertices[i].normal.copy()) for i in ids]
        cuts=[];prev=v[-1];old=margin(*prev[2])
        for cur in v:
            cur_m=margin(*cur[2])
            if (old>=0)!=(cur_m>=0):
                k,l=0.,1.
                for _ in range(12):
                    mid=(k+l)*.5
                    c=prev[2].lerp(cur[2],mid)
                    if (margin(*c)>=0)==(old>=0):k=mid
                    else:l=mid
                t=(k+l)*.5
                cuts.append(((prev[0][0],cur[0][0]),(1-t,t),prev[2].lerp(cur[2],t),prev[3].lerp(cur[3],t)))
            if cur_m>=0:cuts.append(cur)
            old=cur_m;prev=cur
        if len(cuts)>=3:
            face=list(dict.fromkeys(store(p) for p in cuts))
            if len(face)>=3:faces.append(face)
    m=bpy.data.meshes.new(name)
    m.from_pydata(points,[],faces);m.update()
    obj=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(obj)
    paint=None
    skin_source=src.color_attributes.get("NrityaSkin") if name.startswith("Face fitted") else None
    skin_attr=m.color_attributes.new(name="NrityaSkin",type="FLOAT_COLOR",domain="POINT") if skin_source else None
    if len(mat_slots)>1:
        base=mat_slots[0].copy();base.name=name+" | fabric tones"
        attr=base.node_tree.nodes.new("ShaderNodeVertexColor");attr.layer_name="TailoredFabric"
        n=base.node_tree.nodes.get("Principled BSDF")
        base.node_tree.links.new(attr.outputs["Color"],n.inputs["Base Color"])
        paint=m.color_attributes.new(name="TailoredFabric",type="FLOAT_COLOR",domain="POINT")
        color1=np.array(mat_slots[0].diffuse_color)
        color2=np.array(mat_slots[1].diffuse_color)
        m.materials.append(base)
    else:m.materials.append(mat_slots[0])
    for face in m.polygons:face.use_smooth=True
    for g in body.vertex_groups:obj.vertex_groups.new(name=g.name)
    for j,(ids,mix,co) in enumerate(owner):
        weights={}
        for i,w in zip(ids,mix):
            for g in src.vertices[i].groups:weights[g.group]=weights.get(g.group,0)+w*g.weight
        top=sorted(weights.items(),key=lambda pair:-pair[1])[:4]
        total=sum(w for _,w in top)
        for group,w in top:
            if w>0:obj.vertex_groups[group].add([j],w/total,"REPLACE")
        if skin_attr is not None and skin_source is not None:
            skin_attr.data[j].color=sum((Vector(skin_source.data[i].color)*w for i,w in zip(ids,mix)),Vector((0,0,0,0)))
        if paint is not None:
            v=float(trim(*co))
            paint.data[j].color=(color1*(1-v)+color2*v).tolist()
    obj.parent=arm
    mod=obj.modifiers.new("Inherited 75-bone skin","ARMATURE");mod.object=arm;mod.use_deform_preserve_volume=True
    if copy_psd:
        obj.shape_key_add(name="Basis")
        keys=src.shape_keys.key_blocks
        for k in keys:
            if not k.name.startswith("PSD_Axilla"):continue
            target=obj.shape_key_add(name=k.name)
            base=obj.data.shape_keys.key_blocks[0]
            for j,(ids,mix,_) in enumerate(owner):
                displacement = sum(((k.data[i].co-keys[0].data[i].co)*w for i,w in zip(ids,mix)),Vector((0,0,0)))
                target.data[j].co=base.data[j].co+displacement
            drv=target.driver_add("value").driver;drv.type="AVERAGE"
            var=drv.variables.new();var.type="SINGLE_PROP"
            var.targets[0].id_type="KEY";var.targets[0].id=src.shape_keys
            var.targets[0].data_path='key_blocks["'+k.name+'"].value'
    return obj

def bind_mesh(obj, arm, bone):
    obj.parent=arm
    group=obj.vertex_groups.new(name=bone)
    group.add(list(range(len(obj.data.vertices))),1,"REPLACE")
    mod=obj.modifiers.new("Follow character","ARMATURE");mod.object=arm
    for p in obj.data.polygons:p.use_smooth=True
    return obj


def add_head_sphere(arm, mat, name, location, scale, head="DEF-spine.006"):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=16,radius=1)
    o=bpy.context.object;o.name=name
    for v in o.data.vertices:
        for j in range(3): v.co[j]=v.co[j]*scale[j]+location[j]
    o.data.update();o.data.materials.append(mat)
    return bind_mesh(o,arm,head)


def refit_eyes(body,arm):
    # Source eye shader uses a Blender-only ramp. Export physically colored iris meshes instead.
    eye_mat,p=make_mat("Nritya | brown iris and sclera",(.32,.26,.24),.24)
    attr=eye_mat.node_tree.nodes.new("ShaderNodeVertexColor");attr.layer_name="IrisColor"
    eye_mat.node_tree.links.new(attr.outputs["Color"],p.inputs["Base Color"])
    p.inputs["Coat Weight"].default_value=.18
    p.inputs["Specular IOR Level"].default_value=.37
    for sign,side in ((1.0,"L"),(-1.0,"R")):
        original=bpy.data.objects[f"Eye_{side}"]
        original.hide_set(True);original.hide_render=True
        center=(sign*.0295,-.1208,1.5324)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=40,radius=1)
        obj=bpy.context.object;obj.name=f"Iris_{side}"
        color=obj.data.color_attributes.new(name="IrisColor",type="FLOAT_COLOR",domain="POINT")
        for v in obj.data.vertices:
            x,y,z=v.co
            # Polar direction is toward face front (-Y). Use coherent fine radial color, not a decal.
            radius=(x*x+y*y)**.5
            phi=math.atan2(y,x)
            white=np.array([.61,.53,.47])
            brown=np.array([.115,.055,.028])*(1+.15*math.cos(26*phi)+.12*math.sin(44*phi))
            if z>0:
                pupil=1-float(ease(.224,.266,radius))
                iris=1-float(ease(.55,.61,radius))
                ring=float(ease(.46,.58,radius))
                value=(white*(1-iris)+(brown*(1-ring*.59))*iris)*(1-pupil)+np.array([.012,.009,.008])*pupil
            else:value=white
            color.data[v.index].color=(*value.tolist(),1)
            v.co=(center[0]+x*.0130,center[1]-z*.0136,center[2]+y*.0122)
        obj.data.update();obj.data.materials.append(eye_mat)
        bind_mesh(obj,arm,f"DEF-eye.{side}")
    for name in ("UpperTeeth","LowerTeeth"):
        for v in bpy.data.objects[name].data.vertices:v.co.y+=.011
    return

def open_orbits_and_keep_rig(body, arm):
    # Open two clear orbital apertures on the chosen mesh, not on an unrelated head.
    def scalp_margin(x,y,z):
        dx=abs(x)-.0295
        a=math.sqrt((dx/.0137)**2+((z-(1.5327+.040*dx))/.0068)**2)
        return max((a-1)*.009,(y+.115))
    result=add_surface_layer(body,arm,[body.data.materials[0]],"Face fitted | skin source",scalp_margin,lambda _:0.0,lambda *_:0.0)
    body.name="HumanBody_R01_SculptBackup"
    body.hide_render=True;body.hide_set(True)
    result.name=BODY
    result.data.name="HumanBody_Production_Mesh_Fitted"
    return result

def wardrobe(body,arm):
    silk,sp=make_mat("Nritya | midnight peacock",(.014,.145,.162),.55)
    sp.inputs["Sheen Weight"].default_value=.2
    silk_base=tuple(sp.inputs["Base Color"].default_value)
    pants,_=make_mat("Nritya | tapered rehearsal silk",(.018,.080,.089),.59)
    gold,_=make_mat("Nritya | woven antique copper",(.39,.19,.066),.43,.41)
    hair,hp=make_mat("Nritya | brushed black hair",(.016,.010,.008),.44)
    if "Anisotropic" in hp.inputs:
        hp.inputs["Anisotropic"].default_value=.34
    brow,_=make_mat("Nritya | eyebrows",(.031,.015,.012),.71)
    dot,_=make_mat("Nritya | vermilion bindi",(.35,.022,.016),.58)
    def neckline(x,y):
        return 1.346-.081*float(ease(.019,.103,-y))+.035*float(ease(.072,.14,abs(x)))
    def topmask(x,y,z):
        arm_limit=.174+.067*float(ease(1.050,1.106,z))
        return min(z-.958,neckline(x,y)-z,arm_limit-abs(x))
    def toptrim(x,y,z):
        return .53*(1-float(ease(.004,.024,topmask(x,y,z))))
    add_surface_layer(body,arm,[silk,gold],"Rehearsal costume | blouse",topmask,lambda _: .008,toptrim)
    def lowercut(x,y,z):
        return min(z-.152,.984-z,.276-abs(x))
    def lowertrim(x,y,z):
        return .62*(1-float(ease(.006,.027,min(z-.152,.984-z))))
    add_surface_layer(body,arm,[pants,gold],"Rehearsal costume | fitted dhoti",lowercut,lambda v:.011+.006*float(ease(.5,.85,v.z)),lowertrim)
    def hairline(x,y):return 1.51+.067*float(ease(.022,.110,-y))-.012*float(ease(.045,.074,abs(x)))
    add_surface_layer(body,arm,[hair],"Hair | center-part sculpt",lambda x,y,z:min(z-hairline(x,y),.0775-abs(x),.105-y),lambda v:.007+.003*float(ease(1.54,1.65,v.z)),lambda *_:False,False)
    add_head_sphere(arm,hair,"Hair | tied bun",(0.0,.083,1.562),(.048,.049,.046))
    m=body.data
    tree=BVHTree.FromPolygons([v.co for v in m.vertices],[f.vertices for f in m.polygons])
    def surface(x,z):
        hit,*_=tree.ray_cast(Vector((x,-.40,z)),Vector((0,1,0)),.5)
        return None if hit is None else hit.y-.0022
    for sign,tag in ((1,"L"),(-1,"R")):
        verts=[];faces=[]
        for j in range(21):
            t=j/20
            x=sign*(.009+.045*t)
            z=1.557+.008*math.sin(math.pi*t)-.005*t
            width=(.0004+.0019*math.sin(math.pi*t))*(1-.43*t)
            for s in (-1,1):
                zz=z+s*width
                yy=surface(x,zz)
                if yy is None: yy=-.116
                verts.append((x,yy,zz))
            if j:faces.append((2*j-2,2*j,2*j+1,2*j-1))
        me=bpy.data.meshes.new("Brow "+tag);me.from_pydata(verts,[],faces);me.update()
        ob=bpy.data.objects.new("Brow "+tag,me);bpy.context.collection.objects.link(ob);me.materials.append(brow)
        bind_mesh(ob,arm,"DEF-spine.006")
    bindi_y=surface(0.0,1.563)
    if bindi_y is not None:
        add_head_sphere(arm,dot,"Forehead | small bindi",(0,bindi_y,1.563),(.0024,.0006,.0025))
    # Earrings are scaled to the lobe and follow the head; no large face overlays.
    for sign,tag in ((1,"L"),(-1,"R")):
        add_head_sphere(arm,gold,"Ear | small metal stud "+tag,(sign*.071,-.033,1.515),(.0038,.0048,.0054))
    return silk_base


def camera_at(name,location,focus,scale):
    data=bpy.data.cameras.new(name);data.type="ORTHO";data.ortho_scale=scale
    obj=bpy.data.objects.new(name,data);bpy.context.collection.objects.link(obj)
    obj.location=location;obj.rotation_euler=(Vector(focus)-obj.location).to_track_quat("-Z","Y").to_euler()
    return obj


def lookdev():
    s=bpy.context.scene
    for o in s.objects:
        if o.type=="LIGHT":o.hide_render=True
    s.render.engine="BLENDER_EEVEE"
    s.render.resolution_x,s.render.resolution_y,s.render.resolution_percentage=810,890,100
    s.render.image_settings.file_format="PNG"
    s.view_settings.view_transform="AgX"
    if s.world is None:s.world=bpy.data.worlds.new("Nritya stage world")
    s.world.use_nodes=True
    k=s.world.node_tree.nodes.get("Background")
    k.inputs["Color"].default_value=(.22,.28,.39,1)
    k.inputs["Strength"].default_value=.45
    for name,loc,strength,color,size in (
        ("Nritya key",(-2.4,-3.6,3.7),360,(1,.92,.83),3.0),
        ("Nritya fill",(2.7,-2.6,2.3),225,(.72,.86,1),3.0),
        ("Nritya edge",(1.7,1.8,3.2),285,(1,.81,.61),2.1)):
        data=bpy.data.lights.new(name,"AREA");data.energy,data.color,data.shape,data.size=strength,color,"DISK",size
        obj=bpy.data.objects.new(name,data);bpy.context.collection.objects.link(obj);obj.location=loc
        obj.rotation_euler=(Vector((0,0,1))-obj.location).to_track_quat("-Z","Y").to_euler()
    return {
        "front":camera_at("01 | Front",(0,-4.5,1.45),(0,-.03,.84),1.92),
        "quarter":camera_at("02 | Three-quarter",(2.3,-4.2,1.55),(0,-.025,.83),1.93),
        "side":camera_at("03 | Side",(4.5,-.10,1.36),(0,-.04,.83),1.93),
        "face":camera_at("04 | Portrait",(.10,-3.4,1.55),(0,-.10,1.535),.31),
    }


def show_pose(pose, specs, ctrl):
    _reset_rig(ctrl)
    specs[pose]()
    bpy.context.view_layer.update()


def measurement(body,ctrl,specs):
    deps=bpy.context.evaluated_depsgraph_get()
    loops=np.array([tuple(e.vertices) for e in body.data.edges],np.int32)
    show_pose("U01_neutral_apose",specs,ctrl)
    def positions():
        eo=body.evaluated_get(deps)
        m=eo.to_mesh()
        out=np.array([tuple(v.co) for v in m.vertices])
        eo.to_mesh_clear()
        return out
    rest=positions()
    base=np.linalg.norm(rest[loops[:,1]]-rest[loops[:,0]],axis=1)
    good=base>0.0006
    report={}
    for name in ("U04_arm_elev_140","U05_elbow_flexion","U07_wrist_flexion","U09_pataka_arm","L02_araimandi","L05_demi_pointe"):
        show_pose(name,specs,ctrl)
        pts=positions()
        dist=np.linalg.norm(pts[loops[:,1]]-pts[loops[:,0]],axis=1)
        ratios=dist[good]/base[good]
        report[name]={"finite":bool(np.isfinite(pts).all()),"p95_skin_edge_stretch":round(float(np.percentile(ratios,95)),4),
                      "max_skin_edge_stretch":round(float(np.max(ratios)),4),"bounds_z":np.round(np.quantile(pts[:,2],[0,1]),4).tolist()}
    show_pose("U01_neutral_apose",specs,ctrl)
    return report


def render(s,camera,path):
    s.camera=camera
    s.render.filepath=str(path)
    bpy.ops.render.render(write_still=True)


def main():
    out=Path(sys.argv[sys.argv.index("--")+1]);rev=sys.argv[sys.argv.index("--")+2]
    src=Path(bpy.data.filepath)
    if src.name!="nritya-redesign-study-r01.blend":raise ValueError("Expected the exact owner-selected Blender file")
    start_digest=hashlib.sha256(src.read_bytes()).hexdigest()
    blend=out/f"nritya-human-dancer-{rev}.blend"
    glb=out/f"nritya-human-dancer-{rev}.glb"
    if blend.exists() or glb.exists():raise FileExistsError("Use a fresh revision")
    body=bpy.data.objects[BODY];arm=bpy.data.objects[ARM];ctrl=bpy.data.objects[CONTROL]
    if len(arm.data.bones)!=75 or len(body.data.vertices)!=16218:raise ValueError("Wrong selected body rig")
    s=bpy.context.scene
    specs={pid:fn for pid,_,fn,_,_ in build_pose_specs(ctrl,arm,_compute_hand_rest_axes(ctrl))}
    before=measurement(body,ctrl,specs)
    sculpt=sculpt_body(body,arm)
    apply_mesh_appearance(body)
    body=open_orbits_and_keep_rig(body,arm)
    refit_eyes(body,arm);add_face_keys(body);wardrobe(body,arm)
    after=measurement(body,ctrl,specs)
    if any(not v["finite"] for v in after.values()):raise ValueError("Invalid deformed body")
    visible_model_names={BODY,"Iris_L","Iris_R","UpperTeeth","LowerTeeth","Tongue"}
    export_objs=[arm,*[o for o in s.objects if o.parent==arm and o.type=="MESH" and
                       (o.name in visible_model_names or o.name.startswith(("Rehearsal costume","Hair |","Brow ","Forehead |","Ear |")))]]
    for obj in export_objs:
        obj.hide_set(False);obj.hide_render=False;obj.hide_viewport=False
    bpy.ops.object.select_all(action="DESELECT")
    for obj in export_objs:obj.select_set(True)
    bpy.context.view_layer.objects.active=arm
    bpy.ops.export_scene.gltf(filepath=str(glb),export_format="GLB",export_yup=True,
                              use_selection=True,export_skins=True,export_morph=True,export_animations=False,
                              export_morph_normal=False,export_morph_tangent=False)
    cameras=lookdev()
    s.camera=cameras["quarter"]
    s.timeline_markers.new("Rest model")
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active=body
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                a=area.spaces.active
                a.overlay.show_overlays=False;a.shading.type="MATERIAL"
                a.region_3d.view_perspective="CAMERA"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    print("VISIBLE_REVIEW_READY",blend,flush=True)
    for tag,cam in cameras.items():render(s,cam,out/f"human-{rev}-{tag}.png")
    show_pose("L02_araimandi",specs,ctrl)
    render(s,cameras["quarter"],out/f"human-{rev}-araimandi.png")
    show_pose("U09_pataka_arm",specs,ctrl)
    focus=arm.pose.bones["DEF-f_middle.01.L"].head
    handcam=camera_at("05 | Pataka close-up",focus+Vector((.33,-1.7,.65)),focus+Vector((.013,-.008,0)),.23)
    render(s,handcam,out/f"human-{rev}-pataka.png")
    show_pose("U07_wrist_flexion",specs,ctrl)
    focus=arm.pose.bones["DEF-f_middle.01.L"].head
    handcam=camera_at("06 | Wrist close-up",focus+Vector((.40,-1.60,.65)),focus,.25)
    render(s,handcam,out/f"human-{rev}-wrist.png")
    if hashlib.sha256(src.read_bytes()).hexdigest()!=start_digest:raise RuntimeError("Selection source changed during the run")
    (out/f"human-{rev}-body-validation.json").write_text(json.dumps({
        "source":src.name,"source_sha256":start_digest,"skin_bones":75,"sculpt":sculpt,
        "pose_surface_before":before,"pose_surface_after":after,"export":glb.name,
        "real_stage_glb_bytes":glb.stat().st_size},indent=2))
    print("VERDICT: PASS",flush=True)

if __name__=="__main__":main()
