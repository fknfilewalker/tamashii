"""Scene file loaders, one module per format, each with load(program, file, max_texture_size=0) -> Scene."""
from tamashii.loaders import falcor, fbx, gltf, mitsuba

# file ending -> loader, read by Scene.from_file and the Load Scene dialog
LOADERS = {
    ".xml": mitsuba.load,
    ".fbx": fbx.load,
    ".pyscene": falcor.load,
    ".gltf": gltf.load,
    ".glb": gltf.load,
}
