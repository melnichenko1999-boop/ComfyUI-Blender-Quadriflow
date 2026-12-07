import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid

import folder_paths
import numpy as np
import torch
import trimesh as trimesh_lib

try:
    from comfy_api.latest._util.geometry_types import MESH as ComfyMesh
except ImportError:
    ComfyMesh = None

log = logging.getLogger("BlenderQuadriflow")
NODE_DIR = os.path.dirname(os.path.abspath(__file__))


def _write_binary_ply(filepath, vertices, faces):
    verts = np.ascontiguousarray(vertices, dtype="<f4")
    fcs = np.ascontiguousarray(faces, dtype="<i4")

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        f"element face {len(fcs)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    face_dtype = np.dtype([("count", "u1"), ("indices", "<i4", (3,))])
    face_struct = np.empty(len(fcs), dtype=face_dtype)
    face_struct["count"] = 3
    face_struct["indices"] = fcs

    with open(filepath, "wb") as f:
        f.write(header)
        verts.tofile(f)
        face_struct.tofile(f)


def _find_blender_executable(custom_path=""):
    if custom_path:
        cleaned = str(custom_path).strip().strip('"').strip("'")
        if cleaned and os.path.isfile(cleaned):
            return cleaned

    env_path = os.environ.get("BLENDER_EXECUTABLE")
    if env_path and os.path.isfile(env_path):
        return env_path

    which_path = shutil.which("blender")
    if which_path:
        return which_path

    candidates = [
        r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
        r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe",
    ]
    for drive in ("C", "D", "E", "F", "G"):
        candidates.append(rf"{drive}:\SteamLibrary\steamapps\common\Blender\blender.exe")
        candidates.append(rf"{drive}:\Steam\steamapps\common\Blender\blender.exe")

    for ver in ("5.3", "5.2", "5.1", "5.0", "4.5", "4.4", "4.3", "4.2", "4.1"):
        candidates.append(rf"C:\Program Files\Blender Foundation\Blender {ver}\blender.exe")

    candidates.extend([
        "/usr/local/bin/blender",
        "/usr/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ])

    for path in candidates:
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Blender executable not found. Укажите путь в поле blender_path или установите Blender."
    )


def _find_instant_meshes(custom_path=""):
    if custom_path:
        cleaned = str(custom_path).strip().strip('"').strip("'")
        if cleaned and os.path.isfile(cleaned):
            return cleaned

    env_path = os.environ.get("INSTANT_MESHES_EXECUTABLE")
    if env_path and os.path.isfile(env_path):
        return env_path

    which_path = shutil.which("Instant Meshes") or shutil.which("instant-meshes")
    if which_path:
        return which_path

    candidates = [
        os.path.join(NODE_DIR, "Instant Meshes.exe"),
        os.path.join(NODE_DIR, "InstantMeshes.exe"),
        os.path.join(NODE_DIR, "instant-meshes"),
        r"C:\Program Files\Instant Meshes\Instant Meshes.exe",
        r"C:\Tools\Instant Meshes\Instant Meshes.exe",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        "Instant Meshes executable not found. Укажите путь в поле instant_meshes_path или положите бинарник в папку ноды."
    )


# ---------------------------------------------------------------------------
# Preset system
# ---------------------------------------------------------------------------

PRESETS = {
    "Speed": {
        "engine": "instant_meshes",
        "max_input_faces": 28000,
        "target_mult": 0.85,
        "pre_smooth": 1,
        "post_relax": 2,
        "shrinkwrap_strength": 0.55,
        "feature_weight": 0.40,
        "join_triangles": True,
        "aggressive_cleanup": False,
    },
    "Balanced": {
        "engine": "instant_meshes",
        "max_input_faces": 48000,
        "target_mult": 1.00,
        "pre_smooth": 2,
        "post_relax": 4,
        "shrinkwrap_strength": 0.70,
        "feature_weight": 0.55,
        "join_triangles": True,
        "aggressive_cleanup": True,
    },
    "High Quality": {
        "engine": "instant_meshes",
        "max_input_faces": 75000,
        "target_mult": 1.10,
        "pre_smooth": 3,
        "post_relax": 5,
        "shrinkwrap_strength": 0.80,
        "feature_weight": 0.65,
        "join_triangles": True,
        "aggressive_cleanup": True,
    },
    "Even Topology": {
        "engine": "instant_meshes",
        "max_input_faces": 42000,
        "target_mult": 0.90,
        "pre_smooth": 3,
        "post_relax": 8,
        "shrinkwrap_strength": 0.60,
        "feature_weight": 0.45,
        "join_triangles": True,
        "aggressive_cleanup": True,
    },
    "Max Detail": {
        "engine": "blender_quadriflow",
        "max_input_faces": 100000,
        "target_mult": 1.15,
        "pre_smooth": 1,
        "post_relax": 2,
        "shrinkwrap_strength": 0.90,
        "feature_weight": 0.80,
        "join_triangles": True,
        "aggressive_cleanup": False,
    },
}


BLENDER_SCRIPT = r"""
import bpy
import bmesh
import math
import os
import subprocess
import sys
import time
from mathutils import Vector

t_start = time.perf_counter()

def log_step(msg):
    print(f"[Blender +{time.perf_counter() - t_start:.2f}s] {msg}", flush=True)

args = sys.argv[sys.argv.index("--") + 1:]
(
    input_ply_path,
    output_tri_ply_path,
    output_quad_ply_path,
    output_wire_png_path,
    stats_path,
    workdir,
    remesh_engine,
    instant_meshes_exe,
    target_quads,
    max_input_faces,
    preserve_boundary,
    preserve_sharp,
    sharp_angle_deg,
    shrinkwrap_recover,
    symmetry,
    center_mode,
    normalize_scale,
    render_wireframe,
    open_blender_ui,
    seed,
    pre_smooth_iter,
    post_relax_iter,
    shrinkwrap_strength,
    feature_weight,
    do_join_triangles,
    aggressive_cleanup,
) = args

target_quads = int(target_quads)
max_input_faces = int(max_input_faces)
preserve_boundary = preserve_boundary == "1"
preserve_sharp = preserve_sharp == "1"
sharp_angle_rad = math.radians(float(sharp_angle_deg))
shrinkwrap_recover = shrinkwrap_recover == "1"
symmetry = symmetry == "1"
normalize_scale = normalize_scale == "1"
render_wireframe = render_wireframe == "1"
open_blender_ui = open_blender_ui == "1"
seed = int(seed)
pre_smooth_iter = int(pre_smooth_iter)
post_relax_iter = int(post_relax_iter)
shrinkwrap_strength = float(shrinkwrap_strength)
feature_weight = float(feature_weight)
do_join_triangles = do_join_triangles == "1"
aggressive_cleanup = aggressive_cleanup == "1"

def set_active_mesh(obj):
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

def apply_scale_and_centering(obj, do_normalize, c_mode):
    set_active_mesh(obj)
    if do_normalize:
        max_d = max(obj.dimensions)
        if max_d > 1e-8:
            s = 1.0 / max_d
            obj.scale = (s, s, s)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    if c_mode != "none" and obj.data.vertices:
        coords = [v.co for v in obj.data.vertices]
        min_x = min(c.x for c in coords)
        max_x = max(c.x for c in coords)
        min_y = min(c.y for c in coords)
        max_y = max(c.y for c in coords)
        min_z = min(c.z for c in coords)
        max_z = max(c.z for c in coords)

        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5
        if c_mode == "center_all":
            cz = (min_z + max_z) * 0.5
        elif c_mode == "center_xy_bottom_z":
            cz = min_z
        else:
            cz = 0.0

        for v in obj.data.vertices:
            v.co.x -= cx
            v.co.y -= cy
            v.co.z -= cz
        obj.data.update()

def get_bbox_center_and_diag(obj):
    if not obj.data.vertices:
        return Vector((0.0, 0.0, 0.0)), 1.0
    bbox_corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    min_v = Vector((min(c.x for c in bbox_corners), min(c.y for c in bbox_corners), min(c.z for c in bbox_corners)))
    max_v = Vector((max(c.x for c in bbox_corners), max(c.y for c in bbox_corners), max(c.z for c in bbox_corners)))
    center = (min_v + max_v) * 0.5
    diag = max((max_v - min_v).length, 0.1)
    return center, diag

def adaptive_voxel_cap(obj, max_faces):
    current_faces = len(obj.data.polygons)
    if max_faces <= 0 or current_faces <= max_faces:
        return 0.0

    set_active_mesh(obj)
    diag = max(float(obj.dimensions.length), 1.0e-5)
    surface_area = max(float(sum(p.area for p in obj.data.polygons)), diag * diag * 0.1)
    voxel_size = math.sqrt(surface_area / max(float(max_faces) * 0.9, 1000.0))
    voxel_size = max(diag * 1.0e-4, min(voxel_size, diag * 0.08))

    for attempt in range(1, 8):
        obj.data.remesh_voxel_size = voxel_size
        obj.data.remesh_voxel_adaptivity = 0.0
        bpy.ops.object.voxel_remesh()
        new_faces = len(obj.data.polygons)
        log_step(f"Voxel cap attempt {attempt}: voxel_size={voxel_size:.6g} -> {new_faces} faces (limit={max_faces})")
        if new_faces <= max_faces * 1.15 or new_faces == 0:
            break
        ratio = math.sqrt(float(new_faces) / float(max_faces))
        voxel_size *= max(ratio * 1.08, 1.25)

    return voxel_size

def _edge_direction(face, edge):
    for loop in face.loops:
        if loop.edge == edge:
            return 1 if loop.vert == edge.verts[0] else -1
    return 0

def orient_faces_consistently(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    local_flips = 0
    outward_flips = 0
    conflict_count = 0
    try:
        if bm.faces:
            flip_state = {}
            for seed_face in bm.faces:
                if seed_face in flip_state:
                    continue
                flip_state[seed_face] = False
                stack = [seed_face]
                while stack:
                    face = stack.pop()
                    for edge in face.edges:
                        if len(edge.link_faces) != 2:
                            continue
                        other = edge.link_faces[0] if edge.link_faces[1] == face else edge.link_faces[1]
                        d1 = _edge_direction(face, edge)
                        d2 = _edge_direction(other, edge)
                        if d1 == 0 or d2 == 0:
                            continue
                        expected = bool(flip_state[face]) ^ (d1 == d2)
                        if other not in flip_state:
                            flip_state[other] = expected
                            stack.append(other)
                        elif bool(flip_state[other]) != expected:
                            conflict_count += 1

            to_flip = [face for face, should_flip in flip_state.items() if should_flip]
            if to_flip:
                bmesh.ops.reverse_faces(bm, faces=to_flip)
                local_flips = len(to_flip)

            unseen = set(bm.faces)
            while unseen:
                seed_face = unseen.pop()
                component = {seed_face}
                stack = [seed_face]
                while stack:
                    face = stack.pop()
                    for edge in face.edges:
                        for linked_face in edge.link_faces:
                            if linked_face in unseen:
                                unseen.remove(linked_face)
                                component.add(linked_face)
                                stack.append(linked_face)

                component_edges = {edge for face in component for edge in face.edges}
                is_closed = bool(component_edges) and all(
                    len(edge.link_faces) == 2 for edge in component_edges
                )
                if not is_closed:
                    continue

                component_verts = list({vert for face in component for vert in face.verts})
                if not component_verts:
                    continue
                origin = sum((v.co for v in component_verts), start=component_verts[0].co * 0.0) / len(component_verts)
                signed_volume = 0.0
                for face in component:
                    coords = [loop.vert.co - origin for loop in face.loops]
                    if len(coords) < 3:
                        continue
                    p0 = coords[0]
                    for i in range(1, len(coords) - 1):
                        signed_volume += p0.dot(coords[i].cross(coords[i + 1])) / 6.0

                if signed_volume < 0.0:
                    bmesh.ops.reverse_faces(bm, faces=list(component))
                    outward_flips += len(component)

        loose = [v for v in bm.verts if not v.link_edges]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.validate(clean_customdata=True)
        obj.data.update()
    finally:
        bm.free()
    return local_flips + outward_flips, conflict_count

def mesh_cleanup(obj, aggressive=False):
    # Remove degenerates, short edges, non-manifold junk
    set_active_mesh(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        # Remove loose verts
        loose = [v for v in bm.verts if not v.link_edges]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")

        # Remove zero-area / degenerate faces
        degenerates = []
        for f in bm.faces:
            if f.calc_area() < 1e-12:
                degenerates.append(f)
        if degenerates:
            bmesh.ops.delete(bm, geom=degenerates, context="FACES")

        # Dissolve very short edges
        if bm.edges:
            lengths = [e.calc_length() for e in bm.edges]
            if lengths:
                median_len = sorted(lengths)[len(lengths) // 2]
                thresh = median_len * (0.02 if aggressive else 0.008)
                short = [e for e in bm.edges if e.calc_length() < thresh]
                if short:
                    bmesh.ops.dissolve_edges(bm, edges=short, use_verts=True, use_face_split=False)

        if bm.faces:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.validate(clean_customdata=True)
        obj.data.update()
    finally:
        bm.free()

def apply_smooth(obj, iterations, factor=0.5):
    if iterations <= 0:
        return
    set_active_mesh(obj)
    mod = obj.modifiers.new(name="TempSmooth", type="SMOOTH")
    mod.factor = factor
    mod.iterations = iterations
    bpy.ops.object.modifier_apply(modifier=mod.name)

def relax_mesh(obj, iterations):
    # Simple edge-length relaxation via smooth + slight shrink
    if iterations <= 0:
        return
    set_active_mesh(obj)
    # Use Laplacian smooth-like behaviour via repeated smooth with low factor
    for i in range(iterations):
        mod = obj.modifiers.new(name=f"Relax{i}", type="SMOOTH")
        mod.factor = 0.35
        mod.iterations = 1
        bpy.ops.object.modifier_apply(modifier=mod.name)

def join_triangles_to_quads(obj, aggressive=False):
    set_active_mesh(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        # Beauty join
        angle_face = math.radians(40.0 if aggressive else 25.0)
        angle_shape = math.radians(60.0 if aggressive else 40.0)
        bmesh.ops.join_triangles(
            bm,
            faces=list(bm.faces),
            angle_face_threshold=angle_face,
            angle_shape_threshold=angle_shape,
        )
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()

def run_instant_meshes(obj, exe_path, target_faces):
    im_in = os.path.join(workdir, "im_in.obj")
    im_out = os.path.join(workdir, "im_out.obj")

    set_active_mesh(obj)
    bpy.ops.wm.obj_export(
        filepath=im_in,
        export_selected_objects=True,
        export_triangulated_mesh=True,
        export_uv=False,
        export_normals=False,
        export_materials=False,
    )
    cmd = [
        exe_path,
        im_in,
        "-o", im_out,
        "-f", str(target_faces),
        "-t", str(os.cpu_count() or 16),
        "-S", "2",
        "-D",
    ]
    if preserve_boundary:
        cmd.append("-b")
    if preserve_sharp:
        cmd.extend(["-c", str(float(sharp_angle_deg))])

    log_step(f"Running Instant Meshes ({os.cpu_count() or 16} threads) -> target {target_faces} quads...")
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if res.returncode != 0 or not os.path.isfile(im_out):
        raise RuntimeError(f"Instant Meshes failed (code {res.returncode}):\n{res.stdout}")

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.object.delete(use_global=False)

    bpy.ops.wm.obj_import(filepath=im_out)
    new_objs = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name != "HighPolyRef"]
    if not new_objs:
        raise RuntimeError("Instant Meshes produced empty OBJ")

    bpy.ops.object.select_all(action="DESELECT")
    for part in new_objs:
        part.select_set(True)
    bpy.context.view_layer.objects.active = new_objs[0]
    if len(new_objs) > 1:
        bpy.ops.object.join()

    retopo_obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    orient_faces_consistently(retopo_obj)
    log_step(f"Instant Meshes finished -> {len(retopo_obj.data.polygons)} polygons")
    return retopo_obj

def run_blender_quadriflow(obj):
    set_active_mesh(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        if preserve_sharp:
            for e in bm.edges:
                if e.calc_face_angle(0.0) >= sharp_angle_rad:
                    e.seam = True
                    e.smooth = False
        if bm.faces:
            bmesh.ops.triangulate(bm, faces=list(bm.faces), quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()

    set_active_mesh(obj)
    min_short_edge_axis_delta = None
    short_edges_count = 0
    for edge in obj.data.edges:
        v0 = obj.data.vertices[edge.vertices[0]].co
        v1 = obj.data.vertices[edge.vertices[1]].co
        dx, dy, dz = abs(v0.x - v1.x), abs(v0.y - v1.y), abs(v0.z - v1.z)
        max_axis_delta = max(dx, dy, dz)
        if dx <= 1.0e-4 and dy <= 1.0e-4 and dz <= 1.0e-4:
            short_edges_count += 1
            if min_short_edge_axis_delta is None or max_axis_delta < min_short_edge_axis_delta:
                min_short_edge_axis_delta = max_axis_delta

    scale_factor = (
        max(1.0, (1.25e-4 / min_short_edge_axis_delta))
        if short_edges_count and min_short_edge_axis_delta and min_short_edge_axis_delta > 0.0
        else 1.0
    )

    scale_center = None
    if scale_factor != 1.0 and obj.data.vertices:
        coords = [v.co.copy() for v in obj.data.vertices]
        min_co = [min(co[i] for co in coords) for i in range(3)]
        max_co = [max(co[i] for co in coords) for i in range(3)]
        scale_center = tuple((min_co[i] + max_co[i]) * 0.5 for i in range(3))
        for vertex in obj.data.vertices:
            for i in range(3):
                vertex.co[i] = scale_center[i] + (vertex.co[i] - scale_center[i]) * scale_factor
        obj.data.update()

    log_step(f"Starting Blender QuadriFlow on {len(obj.data.polygons)} triangles -> target {target_quads} quads...")
    try:
        result = bpy.ops.object.quadriflow_remesh(
            mode="FACES",
            target_faces=target_quads,
            use_preserve_boundary=preserve_boundary,
            use_preserve_sharp=preserve_sharp,
            use_mesh_symmetry=symmetry,
            preserve_attributes=False,
            smooth_normals=False,
            seed=seed,
        )
    finally:
        if scale_center is not None:
            inv_scale = 1.0 / scale_factor
            for vertex in obj.data.vertices:
                for i in range(3):
                    vertex.co[i] = scale_center[i] + (vertex.co[i] - scale_center[i]) * inv_scale
            obj.data.update()

    log_step(f"QuadriFlow finished: {result} -> {len(obj.data.polygons)} polygons")
    return result

# --- Pipeline Execution ---

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

log_step("Importing binary PLY...")
bpy.ops.wm.ply_import(filepath=input_ply_path)
mesh_objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not mesh_objects:
    raise RuntimeError("PLY import produced no mesh objects")

bpy.ops.object.select_all(action="DESELECT")
for part in mesh_objects:
    part.select_set(True)
bpy.context.view_layer.objects.active = mesh_objects[0]
if len(mesh_objects) > 1:
    bpy.ops.object.join()

obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bpy.ops.object.mode_set(mode="OBJECT")
log_step(f"Imported mesh: {len(obj.data.vertices)} verts, {len(obj.data.polygons)} faces")

# Нормализация и центрирование ДО ретопологии и сохранения HighPolyRef
apply_scale_and_centering(obj, normalize_scale, center_mode)

ref_obj = None
ref_data = None
if shrinkwrap_recover:
    ref_data = obj.data.copy()
    ref_obj = bpy.data.objects.new("HighPolyRef", ref_data)
    bpy.context.collection.objects.link(ref_obj)
    ref_obj.hide_render = True
    log_step("Saved normalized HighPolyRef for Shrinkwrap recovery")

# Pre-cleanup + pre-smooth (важно для ровности)
mesh_cleanup(obj, aggressive=aggressive_cleanup)
if pre_smooth_iter > 0:
    log_step(f"Pre-smooth: {pre_smooth_iter} iterations")
    apply_smooth(obj, pre_smooth_iter, factor=0.45)

voxel_size_used = adaptive_voxel_cap(obj, max_input_faces)

mesh_diagonal = max(float(obj.dimensions.length), 1.0e-6)
merge_distance = max(mesh_diagonal * 1.0e-6, 1.0e-9)
bm = bmesh.new()
bm.from_mesh(obj.data)
try:
    if bm.verts:
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=merge_distance)
    open_edges = [e for e in bm.edges if e.is_boundary]
    if open_edges:
        bmesh.ops.holes_fill(bm, edges=open_edges, sides=64)
    if bm.faces:
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.normal_update()
    bm.to_mesh(obj.data)
    obj.data.update()
finally:
    bm.free()

orient_faces_consistently(obj)
mesh_cleanup(obj, aggressive=False)

if remesh_engine == "instant_meshes":
    method_used = "instant_meshes"
    obj = run_instant_meshes(obj, instant_meshes_exe, target_quads)
else:
    method_used = "blender_quadriflow"
    qf_res = run_blender_quadriflow(obj)
    if not qf_res or "FINISHED" not in qf_res:
        raise RuntimeError(f"Blender QuadriFlow failed: {qf_res}")

# Post-process for even topology
if do_join_triangles:
    log_step("Joining triangles to quads...")
    join_triangles_to_quads(obj, aggressive=aggressive_cleanup)

if post_relax_iter > 0:
    log_step(f"Post-relax: {post_relax_iter} iterations")
    relax_mesh(obj, post_relax_iter)

mesh_cleanup(obj, aggressive=aggressive_cleanup)

if shrinkwrap_recover and ref_obj is not None:
    log_step(f"Applying Shrinkwrap recovery (strength≈{shrinkwrap_strength:.2f})...")
    set_active_mesh(obj)

    # Pre-smooth before project
    pre_s = max(1, int(1 + (1.0 - shrinkwrap_strength) * 2))
    apply_smooth(obj, pre_s, factor=0.4)

    mod = obj.modifiers.new(name="DetailRecover", type="SHRINKWRAP")
    mod.target = ref_obj
    mod.wrap_method = "NEAREST_SURFACEPOINT"
    mod.wrap_mode = "ON_SURFACE"
    # Blender doesn't expose strength directly on Shrinkwrap the same way,
    # so we approximate by post-mixing / extra smooth controlled by strength.
    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Post smooth inversely proportional to desired strength
    post_s = max(0, int((1.0 - shrinkwrap_strength) * 3))
    if post_s > 0:
        apply_smooth(obj, post_s, factor=0.3)

    bpy.data.objects.remove(ref_obj, do_unlink=True)
    bpy.data.meshes.remove(ref_data, do_unlink=True)
    log_step("Shrinkwrap applied")

# Финальное выравнивание
apply_scale_and_centering(obj, normalize_scale, center_mode)

# Final light relax after shrinkwrap to restore evenness
if post_relax_iter > 0 and shrinkwrap_recover:
    relax_mesh(obj, max(1, post_relax_iter // 3))

for poly in obj.data.polygons:
    poly.use_smooth = True
obj.data.update()

# Stats
quad_count = sum(1 for p in obj.data.polygons if len(p.vertices) == 4)
tri_count = sum(1 for p in obj.data.polygons if len(p.vertices) == 3)
total_faces = len(obj.data.polygons)
quad_ratio = (quad_count / total_faces * 100.0) if total_faces else 0.0

# Simple edge length variation
edge_lengths = []
for e in obj.data.edges:
    v0 = obj.data.vertices[e.vertices[0]].co
    v1 = obj.data.vertices[e.vertices[1]].co
    edge_lengths.append((v0 - v1).length)
if edge_lengths:
    mean_len = sum(edge_lengths) / len(edge_lengths)
    var = sum((l - mean_len) ** 2 for l in edge_lengths) / len(edge_lengths)
    cv = (math.sqrt(var) / mean_len * 100.0) if mean_len > 1e-12 else 0.0
else:
    cv = 0.0

with open(stats_path, "w", encoding="ascii") as f:
    f.write(f"{quad_count}\n{method_used}\n{voxel_size_used:.12g}\n{quad_ratio:.2f}\n{cv:.2f}\n{tri_count}\n")

# Пакетная запись QUAD PLY
quad_vertices = [v.co for v in obj.data.vertices]
quad_faces = [p.vertices for p in obj.data.polygons]

ply_lines = [
    "ply",
    "format ascii 1.0",
    f"element vertex {len(quad_vertices)}",
    "property float x",
    "property float y",
    "property float z",
    f"element face {len(quad_faces)}",
    "property list uchar int vertex_indices",
    "end_header",
]
ply_lines.extend(f"{v.x:.6f} {v.y:.6f} {v.z:.6f}" for v in quad_vertices)
ply_lines.extend(f"{len(face)} {' '.join(str(i) for i in face)}" for face in quad_faces)

with open(output_quad_ply_path, "w", encoding="ascii") as f:
    f.write("\n".join(ply_lines) + "\n")

if render_wireframe:
    log_step("Rendering wireframe preview image...")
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = output_wire_png_path

    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.72, 0.76, 0.82)
    scene.display.shading.show_object_outline = True
    scene.display.shading.show_wireframe = True
    scene.display.shading.wireframe_color_type = "SINGLE"
    scene.display.shading.wireframe_color = (0.12, 0.14, 0.18)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    bbox_center, diag_len = get_bbox_center_and_diag(obj)
    cam_obj.location = bbox_center + Vector((diag_len * 1.25, -diag_len * 1.25, diag_len * 0.75))
    direction = bbox_center - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    bpy.ops.render.render(write_still=True)
    log_step("Wireframe render complete")

set_active_mesh(obj)
bpy.ops.wm.ply_export(
    filepath=output_tri_ply_path,
    export_selected_objects=True,
    export_triangulated_mesh=True,
    export_uv=False,
    export_normals=False,
    export_colors="NONE",
)
log_step("All Blender steps complete")

if open_blender_ui:
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            for space in area.spaces:
                if space.type == "VIEW_3D":
                    space.overlay.show_wireframes = True
                    space.overlay.wireframe_threshold = 1.0
"""


def _load_polygon_ply(path):
    with open(path, "r", encoding="ascii") as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise RuntimeError("Unexpected EOF in polygon PLY header")
            stripped = line.strip()
            header.append(stripped)
            if stripped == "end_header":
                break

        vertex_count = face_count = 0
        for line in header:
            parts = line.split()
            if len(parts) == 3 and parts[0] == "element":
                if parts[1] == "vertex":
                    vertex_count = int(parts[2])
                elif parts[1] == "face":
                    face_count = int(parts[2])

        vertices = np.empty((vertex_count, 3), dtype=np.float32)
        for i in range(vertex_count):
            parts = f.readline().split()
            vertices[i] = (float(parts[0]), float(parts[1]), float(parts[2]))

        faces = []
        for _ in range(face_count):
            parts = [int(x) for x in f.readline().split()]
            n = parts[0]
            faces.append(tuple(parts[1 : 1 + n]))

    return {"vertices": vertices, "faces": faces}


def _as_single_trimesh(value):
    if isinstance(value, trimesh_lib.Trimesh):
        mesh = value
    elif isinstance(value, trimesh_lib.Scene):
        geometries = [
            g for g in value.geometry.values() if isinstance(g, trimesh_lib.Trimesh)
        ]
        if not geometries:
            raise TypeError("TRIMESH input contains no triangle mesh geometry")
        mesh = trimesh_lib.util.concatenate(geometries)
    else:
        raise TypeError("Expected trimesh.Trimesh or trimesh.Scene")

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Input mesh is empty")
    return mesh


def _safe_int(val, default=0):
    try:
        s = str(val).strip()
        return int(float(s)) if s else default
    except (ValueError, TypeError):
        return default


def _safe_float(val, default=0.0):
    try:
        s = str(val).strip()
        return float(s) if s else default
    except (ValueError, TypeError):
        return default


class BlenderQuadriflow:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trimesh": ("TRIMESH",),
                "quality_mode": (
                    ["Balanced", "Speed", "High Quality", "Even Topology", "Max Detail", "Custom"],
                    {"default": "Balanced"},
                ),
                "remesh_engine": (
                    ["auto", "blender_quadriflow", "instant_meshes"],
                    {"default": "auto"},
                ),
                "target_quads": ("INT", {"default": 25000, "min": 100, "max": 1000000, "step": 500}),
                "preserve_boundary": ("BOOLEAN", {"default": True}),
                "preserve_sharp": ("BOOLEAN", {"default": True}),
                "sharp_angle_deg": ("FLOAT", {"default": 40.0, "min": 5.0, "max": 120.0, "step": 1.0}),
                "shrinkwrap_recover": ("BOOLEAN", {"default": True}),
                "symmetry": ("BOOLEAN", {"default": False}),
                "center_mode": (["center_xy_bottom_z", "center_all", "center_xy", "none"],),
                "normalize_scale": ("BOOLEAN", {"default": True}),
                "render_wireframe": ("BOOLEAN", {"default": True}),
                "open_blender_ui": ("BOOLEAN", {"default": False}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 1000000}),
            },
            "optional": {
                "blender_path": ("STRING", {"default": ""}),
                "instant_meshes_path": ("STRING", {"default": ""}),
                # Manual overrides (mainly for Custom mode)
                "max_input_faces": ("INT", {"default": 50000, "min": 5000, "max": 500000, "step": 5000}),
                "pre_smooth_iterations": ("INT", {"default": 2, "min": 0, "max": 10}),
                "post_relax_iterations": ("INT", {"default": 4, "min": 0, "max": 15}),
                "shrinkwrap_strength": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05}),
                "feature_weight": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("TRIMESH", "INT", "INT", "STRING", "QUAD_MESH", "IMAGE")
    RETURN_NAMES = ("trimesh", "quad_count", "triangle_count", "report", "quad_mesh", "wireframe_image")
    FUNCTION = "remesh"
    CATEGORY = "3D/Remesh"

    def remesh(
        self,
        trimesh,
        quality_mode,
        remesh_engine,
        target_quads,
        preserve_boundary,
        preserve_sharp,
        sharp_angle_deg,
        shrinkwrap_recover,
        symmetry,
        center_mode,
        normalize_scale,
        render_wireframe,
        open_blender_ui,
        seed,
        blender_path="",
        instant_meshes_path="",
        max_input_faces=50000,
        pre_smooth_iterations=2,
        post_relax_iterations=4,
        shrinkwrap_strength=0.70,
        feature_weight=0.55,
    ):
        t0 = time.perf_counter()
        source = _as_single_trimesh(trimesh)
        target_quads = _safe_int(target_quads, 25000)
        seed = _safe_int(seed, 0)

        # Resolve preset
        if quality_mode in PRESETS:
            preset = PRESETS[quality_mode]
            engine = preset["engine"] if remesh_engine == "auto" else remesh_engine
            max_faces = preset["max_input_faces"]
            target = max(100, int(target_quads * preset["target_mult"]))
            pre_smooth = preset["pre_smooth"]
            post_relax = preset["post_relax"]
            sw_strength = preset["shrinkwrap_strength"]
            feat_w = preset["feature_weight"]
            do_join = preset["join_triangles"]
            aggr_clean = preset["aggressive_cleanup"]
        else:
            # Custom
            engine = "instant_meshes" if remesh_engine == "auto" else remesh_engine
            max_faces = _safe_int(max_input_faces, 50000)
            target = target_quads
            pre_smooth = _safe_int(pre_smooth_iterations, 2)
            post_relax = _safe_int(post_relax_iterations, 4)
            sw_strength = _safe_float(shrinkwrap_strength, 0.70)
            feat_w = _safe_float(feature_weight, 0.55)
            do_join = True
            aggr_clean = True

        # Force engine if user explicitly chose one
        if remesh_engine != "auto":
            engine = remesh_engine

        blender = _find_blender_executable(blender_path)
        im_exe = _find_instant_meshes(instant_meshes_path) if engine == "instant_meshes" else ""

        with tempfile.TemporaryDirectory(prefix="comfy_quadriflow_") as workdir:
            input_ply = os.path.join(workdir, "input.ply")
            output_tri_ply = os.path.join(workdir, "output_tri.ply")
            output_quad_ply = os.path.join(workdir, "output_quad.ply")
            output_wire_png = os.path.join(workdir, "wireframe.png")
            stats_path = os.path.join(workdir, "stats.txt")
            script_path = os.path.join(workdir, "quadriflow_script.py")

            _write_binary_ply(input_ply, source.vertices, source.faces)
            t_export = time.perf_counter() - t0
            log.info(
                "[Blender Quadriflow] Mode=%s Engine=%s | Exported %d faces in %.2fs",
                quality_mode, engine, len(source.faces), t_export,
            )

            with open(script_path, "w", encoding="utf-8") as f:
                f.write(BLENDER_SCRIPT)

            command = [blender]
            if not open_blender_ui:
                command.append("--background")
            command.extend([
                "--python",
                script_path,
                "--",
                input_ply,
                output_tri_ply,
                output_quad_ply,
                output_wire_png,
                stats_path,
                workdir,
                str(engine),
                im_exe,
                str(target),
                str(max_faces),
                "1" if preserve_boundary else "0",
                "1" if preserve_sharp else "0",
                str(float(sharp_angle_deg)),
                "1" if shrinkwrap_recover else "0",
                "1" if symmetry else "0",
                str(center_mode),
                "1" if normalize_scale else "0",
                "1" if render_wireframe else "0",
                "1" if open_blender_ui else "0",
                str(seed),
                str(pre_smooth),
                str(post_relax),
                f"{sw_strength:.4f}",
                f"{feat_w:.4f}",
                "1" if do_join else "0",
                "1" if aggr_clean else "0",
            ])

            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            output_lines = []
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean_line = line.rstrip()
                    output_lines.append(clean_line)
                    if "[Blender +" in clean_line or "Error" in clean_line or "Traceback" in clean_line:
                        log.info(clean_line)
                proc.wait(timeout=900)
            except subprocess.TimeoutExpired as exc:
                proc.kill()
                raise RuntimeError("Blender Quadriflow timed out after 15 minutes") from exc

            if proc.returncode != 0 or not os.path.isfile(output_tri_ply) or not os.path.isfile(output_quad_ply):
                details = "\n".join(output_lines[-60:])
                raise RuntimeError("Blender Quadriflow failed:\n" + details)

            with open(stats_path, "r", encoding="ascii") as f:
                stats_lines = f.read().splitlines()
            quad_count = int(stats_lines[0].strip())
            method_used = stats_lines[1].strip() if len(stats_lines) > 1 else engine
            voxel_size_used = float(stats_lines[2]) if len(stats_lines) > 2 else 0.0
            quad_ratio = float(stats_lines[3]) if len(stats_lines) > 3 else 0.0
            edge_cv = float(stats_lines[4]) if len(stats_lines) > 4 else 0.0
            tri_left = int(stats_lines[5]) if len(stats_lines) > 5 else 0

            result = _as_single_trimesh(trimesh_lib.load(output_tri_ply, force="mesh", process=False))
            quad_mesh = _load_polygon_ply(output_quad_ply)

            if render_wireframe and os.path.isfile(output_wire_png):
                from PIL import Image
                img = Image.open(output_wire_png).convert("RGB")
                img_np = np.asarray(img, dtype=np.float32) / 255.0
                wire_tensor = torch.from_numpy(img_np).unsqueeze(0)
            else:
                wire_tensor = torch.zeros((1, 64, 64, 3), dtype=torch.float32)

        elapsed = time.perf_counter() - t0
        triangle_count = len(result.faces)
        deviation = (quad_count - target) / max(target, 1) * 100.0

        report = (
            "BLENDER HQ RETOPOLOGY REPORT\n"
            "============================\n"
            f"Mode:          {quality_mode}\n"
            f"Engine:        {method_used}\n"
            f"Total Time:    {elapsed:.2f}s (PLY export: {t_export:.2f}s)\n"
            f"Target Quads:  {target:,}\n"
            f"Actual Quads:  {quad_count:,} ({deviation:+.2f}%)\n"
            f"Triangles left:{tri_left:,}\n"
            f"Quad Ratio:    {quad_ratio:.1f}%\n"
            f"Edge Length CV:{edge_cv:.1f}%  (lower = more even)\n"
            f"Triangles out: {triangle_count:,}\n"
            f"Voxel Size:    {voxel_size_used:.6g}\n"
            f"Pre-smooth:    {pre_smooth}  |  Post-relax: {post_relax}\n"
            f"Shrinkwrap:    {'ON' if shrinkwrap_recover else 'OFF'} (str={sw_strength:.2f})"
        )
        return (result, quad_count, triangle_count, report, quad_mesh, wire_tensor)


def _tensor_to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _get_count(value, default):
    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return int(np.asarray(value).reshape(-1)[0])


class MeshToTrimesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mesh": ("MESH",)}}

    RETURN_TYPES = ("TRIMESH",)
    RETURN_NAMES = ("trimesh",)
    FUNCTION = "convert"
    CATEGORY = "3D/Conversion"

    def convert(self, mesh):
        if mesh is None:
            raise ValueError("Входной MESH пустой")
        vertices = _tensor_to_numpy(mesh.vertices)
        faces = _tensor_to_numpy(mesh.faces)
        if vertices.ndim == 3:
            vertices = vertices[0]
        if faces.ndim == 3:
            faces = faces[0]
        v_cnt = _get_count(getattr(mesh, "vertex_counts", None), len(vertices))
        f_cnt = _get_count(getattr(mesh, "face_counts", None), len(faces))
        vertices = np.asarray(vertices[:v_cnt], dtype=np.float64)
        faces = np.asarray(faces[:f_cnt], dtype=np.int64)
        return (trimesh_lib.Trimesh(vertices=vertices, faces=faces, process=False),)


class TrimeshToMesh:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"trimesh": ("TRIMESH",)}}

    RETURN_TYPES = ("MESH",)
    RETURN_NAMES = ("mesh",)
    FUNCTION = "convert"
    CATEGORY = "3D/Conversion"

    def convert(self, trimesh):
        if trimesh is None:
            raise ValueError("Входной TRIMESH пустой")
        if isinstance(trimesh, trimesh_lib.Scene):
            trimesh = trimesh_lib.util.concatenate(tuple(trimesh.geometry.values()))
        vertices = np.asarray(trimesh.vertices, dtype=np.float32)
        faces = np.asarray(trimesh.faces, dtype=np.int64)
        v_tensor = torch.from_numpy(vertices.copy()).unsqueeze(0)
        f_tensor = torch.from_numpy(faces.copy()).unsqueeze(0)
        if ComfyMesh is not None:
            return (ComfyMesh(vertices=v_tensor, faces=f_tensor),)
        raise RuntimeError("ComfyMesh class unavailable in this ComfyUI build")


def _fmt_coord(val):
    s = f"{val:.5f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


class SaveQuadMeshOBJ:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "quad_mesh": ("QUAD_MESH",),
                "filename_prefix": ("STRING", {"default": "quadriflow_quads"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("obj_path",)
    FUNCTION = "save"
    CATEGORY = "3D/Conversion"
    OUTPUT_NODE = True

    def save(self, quad_mesh, filename_prefix):
        if not isinstance(quad_mesh, dict):
            raise TypeError("QUAD_MESH must be a dict")
        vertices = np.asarray(quad_mesh.get("vertices"), dtype=np.float64)
        faces = quad_mesh.get("faces") or []

        safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "", str(filename_prefix)).strip(".") or "quadriflow_quads"
        output_dir = folder_paths.get_output_directory()
        os.makedirs(output_dir, exist_ok=True)

        unique_tag = f"{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        filename = f"{safe_prefix}_{unique_tag}.obj"
        output_path = os.path.join(output_dir, filename)

        lines = ["# QuadriFlow polygon-preserving export (Three.js optimized)"]
        lines.extend(
            f"v {_fmt_coord(v[0])} {_fmt_coord(v[1])} {_fmt_coord(v[2])}"
            for v in vertices
        )
        lines.extend(
            "f " + " ".join(str(int(i) + 1) for i in face)
            for face in faces
        )

        with open(output_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

        abs_path = os.path.abspath(output_path)
        return {"ui": {"text": [abs_path]}, "result": (abs_path,)}


NODE_CLASS_MAPPINGS = {
    "BlenderQuadriflow": BlenderQuadriflow,
    "MeshToTrimesh": MeshToTrimesh,
    "TrimeshToMesh": TrimeshToMesh,
    "SaveQuadMeshOBJ": SaveQuadMeshOBJ,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BlenderQuadriflow": "Blender Quadriflow Remesh",
    "MeshToTrimesh": "MESH to TRIMESH",
    "TrimeshToMesh": "TRIMESH to MESH",
    "SaveQuadMeshOBJ": "Save Quad Mesh (OBJ)",
}
