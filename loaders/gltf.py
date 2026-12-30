"""glTF 2.0 scenes."""
import base64
import copy
import functools
import math
import pathlib
import urllib.parse
import warnings
import numpy as np
import pygltflib
from tamashii._spy import spy
import tamashii.bsdfs as bsdfs
import tamashii.core as core
import tamashii.emitters as emitters
import tamashii.films as films
import tamashii.sensors as sensors
import tamashii.shapes as shapes
import tamashii.topology as topology
from tamashii.scene import Scene


def load(program: spy.ShaderProgram, file: pathlib.Path, max_texture_size: int = 0) -> Scene:
    scene = pygltflib.GLTF2.load(file)
    if scene is None:
        raise Exception(f"Failed to load scene from {file}")

    @functools.cache
    def buffer_data(index: int) -> bytes:
        """Decoded once: it may be base64 of the whole scene, with thousands of accessors."""
        return scene.get_data_from_buffer_uri(scene.buffers[index].uri)

    images: dict[tuple[int, bool], core.ImageResource] = {}

    def texture_image(texture: int, raw: bool = False) -> core.ImageResource:
        """Loaded once, sRGB decoded unless raw."""
        source = scene.textures[texture].source
        if (source, raw) not in images:
            image = scene.images[source]
            if image.uri is not None and not image.uri.startswith("data:"):
                bitmap = spy.Bitmap(str(file.parent / urllib.parse.unquote(image.uri)))
            else:
                if image.uri is not None:
                    data = base64.b64decode(image.uri.split(",", 1)[1])
                else:
                    bufferView = scene.bufferViews[image.bufferView]
                    offset = bufferView.byteOffset or 0
                    data = buffer_data(bufferView.buffer)[offset:offset + bufferView.byteLength]
                bitmap = spy.Bitmap.load_from_numpy(np.array(np.frombuffer(data, np.uint8)))
            images[source, raw] = core.ImageResource.from_image(program.device, bitmap, raw=raw, max_size=max_texture_size)
        return images[source, raw]

    bsdf_list = [] # aka materials
    normal_maps: list[core.Texture | None] = []
    for material in scene.materials:
        pbr = material.pbrMetallicRoughness or pygltflib.PbrMetallicRoughness()
        diffuse_color = pbr.baseColorFactor[0:3]
        diffuse_texture = None
        if pbr.baseColorTexture is not None:
            diffuse_texture = texture_image(pbr.baseColorTexture.index)
        bsdf_list.append(bsdfs.Diffuse(name=material.name, reflectance=core.Texture(diffuse_color, diffuse_texture)))
        normal = material.normalTexture
        scale = normal.scale if normal is not None and normal.scale is not None else 1.0
        normal_maps.append(core.Texture(spy.float3(scale, scale, 1.0), texture_image(normal.index, raw=True)) if normal is not None else None)
    if any(primitive.material is None for mesh in scene.meshes for primitive in mesh.primitives):
        bsdf_list.append(bsdfs.Diffuse(name="default", reflectance=core.Texture(spy.float3(1.0))))  # last
    _bsdfs = core.ResourceBuffer(program, bsdf_list)
    _bsdfs.upload()

    def load_accessor(index):
        accessor = scene.accessors[index]
        bufferView = scene.bufferViews[accessor.bufferView]

        dtype = np.dtype(np.float32)
        match accessor.componentType:
            case pygltflib.BYTE: 
                dtype = np.dtype(np.int8)
            case pygltflib.UNSIGNED_BYTE: 
                dtype = np.dtype(np.uint8)
            case pygltflib.SHORT: 
                dtype = np.dtype(np.int16)
            case pygltflib.UNSIGNED_SHORT: 
                dtype = np.dtype(np.uint16)
            case pygltflib.UNSIGNED_INT: 
                dtype = np.dtype(np.uint32)

        element_count = 1
        match accessor.type:
            case pygltflib.VEC2: 
                element_count = 2
            case pygltflib.VEC3: 
                element_count = 3
            case pygltflib.VEC4: 
                element_count = 4
            case pygltflib.MAT2: 
                element_count = 4
            case pygltflib.MAT3: 
                element_count = 9
            case pygltflib.MAT4: 
                element_count = 16

        stride = bufferView.byteStride if (bufferView.byteStride and bufferView.byteStride > 0) else (dtype.itemsize * element_count)
        return np.ndarray(
            shape=(accessor.count, element_count),
            dtype=dtype,
            buffer=buffer_data(bufferView.buffer),
            offset=(bufferView.byteOffset or 0) + (accessor.byteOffset or 0),
            strides=(stride, dtype.itemsize)
        )

    meshes = []
    for mesh in scene.meshes:
        meshes.append([])
        for i, primitive in enumerate(mesh.primitives):
            assert primitive.mode == pygltflib.TRIANGLES, "Only triangle primitives are supported"
            indices = load_accessor(primitive.indices).flatten().astype(np.uint32)
            vertices = load_accessor(primitive.attributes.POSITION).flatten()
            attributes = primitive.attributes
            none = np.zeros(0, dtype=np.float32)
            texcoords = load_accessor(attributes.TEXCOORD_0).flatten() if attributes.TEXCOORD_0 is not None else none
            normals = load_accessor(attributes.NORMAL).flatten() if attributes.NORMAL is not None else none
            normal_map = normal_maps[primitive.material] if primitive.material is not None else None
            corner_tangents = none
            if normal_map is not None and len(normals) and len(texcoords):  # glTF: no normals, no tangents
                corner_tangents = (load_accessor(attributes.TANGENT)[indices] if attributes.TANGENT is not None
                                   else topology.mikktspace(vertices, normals, texcoords, indices)).reshape(-1)
            meshes[-1].append(shapes.Mesh(name=f"{mesh.name}_{i}", bsdf=primitive.material if primitive.material is not None else len(bsdf_list) - 1, vertices=vertices, indices=indices,
                                          normals=normals, texcoords=texcoords, tangents=corner_tangents, normal_map=normal_map))

    lights = []
    if scene.extensions:
        if 'KHR_lights_punctual' in scene.extensions:
            for light in scene.extensions['KHR_lights_punctual']['lights']:
                match light['type']:
                    case 'point':
                        intensity = light.get('intensity', 1.0)
                        if True: # as_candela
                            # candela (lm/sr) to watt
                            candela = intensity
                            lumen = candela * math.pi * 4.0
                            watt = lumen / 683.0
                            intensity = watt
                        color = spy.float3(*light.get('color', (1.0, 1.0, 1.0)))
                        lights.append(emitters.Point(name=light.get('name', ''), color=color, profile=core.Texture[float](intensity)))
                    case _:
                        warnings.warn(f"{file.name}: {light['type']} light ignored", stacklevel=2)
                        lights.append(None)  # nodes name lights by index
        if 'EXT_lights_ies' in scene.extensions:
            for light in scene.extensions['EXT_lights_ies']['lights']:
                #TODO
                if 'uri' in light:
                    pass
                if 'bufferView' in light:
                    pass

    cameras = []
    for camera in scene.cameras:
        if camera.type == 'perspective':
            cameras.append(sensors.Perspective(name=camera.name, to_sensor=core.Transform(), film=films.HDRFilm(program.device), fov=spy.math.degrees(camera.perspective.yfov), fov_axis=sensors.FovAxis.Y))

    shape_list, emitter_list, sensor_list = [], [], []
    placed: set[int] = set()
    nodes = scene.nodes

    def traverse_graph(node: pygltflib.Node, transform: core.Transform):
        if node.translation is not None:
            transform = transform.translate(node.translation)
        if node.rotation is not None:
            transform = transform.rotate(node.rotation)
        if node.scale is not None:
            transform = transform.scale(node.scale)
        if node.matrix is not None:
            transform = transform.multiply(core.Transform(node.matrix))

        if node.mesh is not None:  # the first node places the meshes, later ones instance them
            first = node.mesh not in placed
            placed.add(node.mesh)
            for mesh in meshes[node.mesh]:
                if first:
                    mesh.to_world = spy.math.transpose(transform)
                    shape_list.append(mesh)
                else:
                    shape_list.append(shapes.Instance(mesh, to_world=transform, name=mesh.name))
        if node.camera is not None:
            sensor = cameras[node.camera]
            sensor.to_sensor = spy.math.transpose(spy.math.inverse(transform))
            to_world = spy.math.transpose(transform)
            sensor.eye = to_world[3].xyz
            sensor.up = to_world[1].xyz
            sensor.target = sensor.eye - to_world[2].xyz
            sensor_list.append(copy.deepcopy(sensor))
        if node.extensions:
            light = None
            if 'KHR_lights_punctual' in node.extensions:
                light = lights[node.extensions['KHR_lights_punctual']['light']]
            if 'EXT_lights_ies' in node.extensions:
                light = lights[node.extensions['EXT_lights_ies']['light']]
            if light is not None:
                light.to_world = spy.math.transpose(transform)
                emitter_list.append(copy.deepcopy(light))
        for child in node.children:
            traverse_graph(nodes[child], core.Transform(transform))

    for node in scene.scenes[0].nodes:
        traverse_graph(nodes[node], core.Transform())

    if len(sensor_list) == 0:
        sensor_list.append(sensors.Perspective.from_look_at(name="default_camera", eye=[0, 1.0, 1.0], target=[0, 0, 0], up=[0, 1, 0], film=films.HDRFilm(program.device), fov=45))

    return Scene.assemble(program, bsdf_list, shape_list, emitter_list, sensor_list)
