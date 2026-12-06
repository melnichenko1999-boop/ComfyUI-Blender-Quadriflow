# ComfyUI Blender Quadriflow

Custom ComfyUI node using Blender's built-in Quadriflow remesher.

## Requirements

- Blender 4.x/5.x with `bpy.ops.object.quadriflow_remesh`
- Python package `trimesh` in the ComfyUI Python environment
- A compatible upstream node that outputs `TRIMESH` (for example, Hi3D)

## Install

Extract this folder into:

`ComfyUI/custom_nodes/ComfyUI-Blender-Quadriflow`

Set `BLENDER_EXECUTABLE` to the Blender executable path if it is not
`/usr/local/bin/blender`.

Restart ComfyUI after installation.

## Inputs

- `trimesh`: TRIMESH input
- `target_quads`: approximate target quad count
- `preserve_boundary`
- `preserve_sharp`
- `symmetry`
- `seed`

## Outputs

- `trimesh`: triangulated TRIMESH output
- `quad_count`: actual number of quad polygons before triangulation
- `triangle_count`: actual number of triangles after triangulation
- `report`: text report with counts, target deviation and dimensions

Quadriflow's target is approximate; actual quad count may differ.
