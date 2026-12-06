import logging
import os
import subprocess
import tempfile

import trimesh as trimesh_lib

log = logging.getLogger("BlenderQuadriflow")


BLENDER_SCRIPT = r"""
import bpy
import bmesh
import sys

args = sys.argv[sys.argv.index("--") + 1:]
(
    input_path,
    output_path,
    stats_path,
    target_quads,
    preserve_boundary,
    preserve_sharp,
    symmetry,
    seed,
) = args

target_quads = int(target_quads)
preserve_boundary = preserve_boundary == "1"
preserve_sharp = preserve_sharp == "1"
symmetry = symmetry == "1"
seed = int(seed)

# Start from an empty scene.
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

# Import the source mesh.
bpy.ops.wm.obj_import(filepath=input_path)
mesh_objects = [
    obj for obj in bpy.context.scene.objects
    if obj.type == "MESH"
]
if not mesh_objects:
    raise RuntimeError("OBJ import produced no mesh objects")

# Join imported mesh parts into one object.
bpy.ops.object.select_all(action="DESELECT")
for obj in mesh_objects:
    obj.select_set(True)
bpy.context.view_layer.objects.active = mesh_objects[0]
if len(mesh_objects) > 1:
    bpy.ops.object.join()

obj = bpy.context.view_layer.objects.active
if obj is None or obj.type != "MESH" or len(obj.data.vertices) == 0:
    raise RuntimeError("Imported mesh is empty")

# Apply object transforms before remeshing.
bpy.ops.object.transform_apply(
    location=True,
    rotation=True,
    scale=True,
)
bpy.ops.object.mode_set(mode="OBJECT")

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
if "FINISHED" not in result:
    raise RuntimeError(
        "Blender Quadriflow did not finish: " + repr(result)
    )

# Count true quad polygons before triangulation.
quad_count = sum(
    1 for polygon in obj.data.polygons
    if len(polygon.vertices) == 4
)
with open(stats_path, "w", encoding="ascii") as stats_file:
    stats_file.write(str(quad_count))

# Triangulate for ComfyUI TRIMESH compatibility.
bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.triangulate(
    bm,
    faces=list(bm.faces),
    quad_method="BEAUTY",
    ngon_method="BEAUTY",
)
bm.to_mesh(obj.data)
bm.free()
obj.data.update()

# Write ASCII PLY to avoid exporter-version differences.
vertices = [vertex.co.copy() for vertex in obj.data.vertices]
faces = [tuple(polygon.vertices) for polygon in obj.data.polygons]

with open(output_path, "w", encoding="ascii") as output_file:
    output_file.write("ply\nformat ascii 1.0\n")
    output_file.write("element vertex %d\n" % len(vertices))
    output_file.write(
        "property float x\n"
        "property float y\n"
        "property float z\n"
    )
    output_file.write("element face %d\n" % len(faces))
    output_file.write(
        "property list uchar int vertex_indices\nend_header\n"
    )
    for vertex in vertices:
        output_file.write(
            "%.9g %.9g %.9g\n" % (vertex.x, vertex.y, vertex.z)
        )
    for face in faces:
        output_file.write(
            "%d %s\n" % (
                len(face),
                " ".join(str(index) for index in face),
            )
        )
"""


def _as_single_trimesh(value):
    """Normalize a TRIMESH input or Scene to one trimesh.Trimesh."""
    if isinstance(value, trimesh_lib.Trimesh):
        mesh = value.copy()
    elif isinstance(value, trimesh_lib.Scene):
        geometries = [
            geometry.copy()
            for geometry in value.geometry.values()
            if isinstance(geometry, trimesh_lib.Trimesh)
        ]
        if not geometries:
            raise TypeError(
                "TRIMESH input contains no triangle mesh geometry"
            )
        mesh = trimesh_lib.util.concatenate(geometries)
    else:
        raise TypeError(
            "Blender Quadriflow expects trimesh.Trimesh or trimesh.Scene "
            "from compatible Hi3D nodes"
        )

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Input mesh is empty")
    return mesh


class BlenderQuadriflow:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trimesh": ("TRIMESH",),
                "target_quads": (
                    "INT",
                    {
                        "default": 10000,
                        "min": 100,
                        "max": 1000000,
                        "step": 100,
                        "display": "number",
                    },
                ),
                "preserve_boundary": ("BOOLEAN", {"default": True}),
                "preserve_sharp": ("BOOLEAN", {"default": False}),
                "symmetry": ("BOOLEAN", {"default": False}),
                "seed": (
                    "INT",
                    {"default": 0, "min": 0, "max": 1000000},
                ),
            }
        }

    RETURN_TYPES = ("TRIMESH", "INT", "INT", "STRING")
    RETURN_NAMES = (
        "trimesh",
        "quad_count",
        "triangle_count",
        "report",
    )
    FUNCTION = "remesh"
    CATEGORY = "3D/Remesh"

    def remesh(
        self,
        trimesh,
        target_quads,
        preserve_boundary,
        preserve_sharp,
        symmetry,
        seed,
    ):
        source = _as_single_trimesh(trimesh)
        target_quads = int(target_quads)
        if target_quads < 1:
            raise ValueError("target_quads must be greater than zero")

        blender = os.environ.get(
            "BLENDER_EXECUTABLE",
            "/usr/local/bin/blender",
        )
        if not os.path.isfile(blender) or not os.access(blender, os.X_OK):
            raise FileNotFoundError(
                "Blender executable not found or not executable: "
                + blender
                + ". Set BLENDER_EXECUTABLE to its full path."
            )

        with tempfile.TemporaryDirectory(
            prefix="comfy_quadriflow_"
        ) as workdir:
            input_obj = os.path.join(workdir, "input.obj")
            output_ply = os.path.join(workdir, "quadriflow.ply")
            stats_path = os.path.join(workdir, "stats.txt")
            script_path = os.path.join(
                workdir,
                "quadriflow_script.py",
            )

            source.export(input_obj, file_type="obj")
            with open(script_path, "w", encoding="utf-8") as script_file:
                script_file.write(BLENDER_SCRIPT)

            command = [
                blender,
                "--background",
                "--python",
                script_path,
                "--",
                input_obj,
                output_ply,
                stats_path,
                str(target_quads),
                "1" if preserve_boundary else "0",
                "1" if preserve_sharp else "0",
                "1" if symmetry else "0",
                str(int(seed)),
            ]

            log.info(
                "[Blender Quadriflow] remeshing %d vertices / "
                "%d faces to approximately %d quads",
                len(source.vertices),
                len(source.faces),
                target_quads,
            )

            try:
                completed = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=900,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    "Blender Quadriflow timed out after 15 minutes"
                ) from exc

            if completed.returncode != 0 or not os.path.isfile(output_ply):
                details = (completed.stdout or "")[-12000:]
                raise RuntimeError(
                    "Blender Quadriflow failed. Blender output "
                    "(last lines):\n" + details
                )

            if not os.path.isfile(stats_path):
                details = (completed.stdout or "")[-12000:]
                raise RuntimeError(
                    "Quadriflow did not produce quad statistics.\n"
                    + details
                )

            with open(stats_path, "r", encoding="ascii") as stats_file:
                quad_count = int(stats_file.read().strip())

            result = trimesh_lib.load(
                output_ply,
                force="mesh",
                process=False,
            )
            result = _as_single_trimesh(result)

        if result.faces.ndim != 2 or result.faces.shape[1] != 3:
            raise RuntimeError(
                "Quadriflow output was not triangulated correctly"
            )

        triangle_count = int(len(result.faces))
        vertex_count = int(len(result.vertices))

        dimensions = result.bounds[1] - result.bounds[0]
        size_x, size_y, size_z = (
            float(value) for value in dimensions
        )
        deviation = (
            (quad_count - target_quads) / target_quads * 100.0
        )

        report = (
            "BLENDER QUADRIFLOW REPORT\n"
            "========================\n"
            f"Target Quads:  {target_quads:,}\n"
            f"Actual Quads:  {quad_count:,}\n"
            f"Triangles:     {triangle_count:,}\n"
            f"Vertices:      {vertex_count:,}\n"
            f"Deviation:     {deviation:+.2f}%\n"
            "------------------------\n"
            f"Dimensions X:  {size_x:.4f}\n"
            f"Dimensions Y:  {size_y:.4f}\n"
            f"Dimensions Z:  {size_z:.4f}"
        )

        log.info("[Blender Quadriflow]\n%s", report)

        return (
            result,
            int(quad_count),
            triangle_count,
            report,
        )


NODE_CLASS_MAPPINGS = {
    "BlenderQuadriflow": BlenderQuadriflow,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BlenderQuadriflow": "Blender Quadriflow Remesh",
}
