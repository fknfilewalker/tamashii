import math
import pathlib
import copy
from tamashii._spy import spy
import numpy as np
import tamashii.shapes as shapes
import tamashii.bsdfs as bsdfs
import tamashii.emitters as emitters
import tamashii.core as core
import tamashii.sensors as sensors
import tamashii.films as films
import tamashii.integrators as integrators

class Utils:
    @staticmethod
    def trimesh_transforms_to_slang_matrix(transform):
        return spy.float4x4(transform.astype(np.float32))

    @staticmethod
    def radiance_to_color_intensity(radiance: spy.float3):
        intensity = np.max([radiance.x, radiance.y, radiance.z])
        return radiance / intensity, intensity

class Scene():
    def __init__(self, program: spy.ShaderProgram):
        self.program = program
        self.sensors: core.ResourceBuffer[sensors.Sensor]
        self.bsdfs: core.ResourceBuffer[bsdfs.Bsdf]
        self.shapes: core.ResourceBuffer[shapes.Shape]
        self.emitters: core.ResourceBuffer[emitters.Emitter]
        self.acceleration_structure: shapes.AccelerationStructure
        self._bounding_sphere: spy.float4 | None = None  # center, radius; None until fitted to the shapes

    def update_shapes(self):
        self.shapes.upload()
        self.acceleration_structure.update_blas(self.shapes.entries)
        self.acceleration_structure.update_tlas(self.shapes.entries)
        self._bounding_sphere = None

    def update_as(self):
        self.acceleration_structure.update_blas(self.shapes.entries)
        self.acceleration_structure.update_tlas(self.shapes.entries)
        self._bounding_sphere = None

    def fit_lights(self):
        """Gives the lights at infinity the shapes' bounding sphere, fitted again after the shapes change.
        Every light holds the same float4, so a light that does not is new or stale."""
        if self._bounding_sphere is None:
            box = self.bounds() if len(self.shapes) else shapes.AABB(spy.float3(0.0), spy.float3(0.0))
            lo, hi = np.array([box.min[i] for i in range(3)]), np.array([box.max[i] for i in range(3)])
            self._bounding_sphere = spy.float4(*((lo + hi) * 0.5), max(float(np.linalg.norm(hi - lo)) * 0.5, 1e-3))
        stale = [e for e in self.emitters.entries if isinstance(e, emitters.Infinite) and e.bounds is not self._bounding_sphere]
        for light in stale:
            light.bounds = self._bounding_sphere
        if stale:
            self.emitters.upload()

    def get(self):
        self.fit_lights()
        return {
            "sensors": self.sensors.address_of(0),
            "as": self.acceleration_structure.tlas,
            "shapes": self.shapes.address_of(0),
            "emitters": self.emitters.address_of(0),
            "environment_emitter": next((self.emitters.address_of(i) for i, e in enumerate(self.emitters.entries) if isinstance(e, (emitters.Constant, emitters.HosekWilkie))), 0),
            "sensor_count": len(self.sensors),
            "shape_count": len(self.shapes),
            "emitter_count": len(self.emitters),
        }

    def bounds(self) -> shapes.AABB:
        result = shapes.AABB()
        for shape in self.shapes:
            result.combine(shape.bounds())
        return result

    @staticmethod
    def from_file(program: spy.ShaderProgram, file: str | pathlib.Path, max_texture_size: int = 0) -> "Scene":
        """Loads Mitsuba XML, FBX (binary or ASCII), Falcor .pyscene or glTF. FBX and .pyscene
        textures larger than max_texture_size are downscaled (0: no limit)."""
        file = pathlib.Path(file)
        if file.suffix.lower() == ".fbx":
            return Scene._from_fbx(program, file, max_texture_size)
        if file.suffix.lower() == ".pyscene":
            return Scene._from_pyscene(program, file, max_texture_size)
        if file.suffix == ".xml":
            import xml.etree.ElementTree as ET
            directory = file.parent.absolute()
            root = ET.parse(file).getroot()
    
            def parse_transform(element):
                # Mitsuba applies transforms in XML listing order (first listed = innermost, applied first to the object).
                # To build the matrix, each new transform pre-multiplies (left-multiplies) the accumulator.
                # E.g. <scale/><rotate/> → Rotate * Scale (scale object first, then rotate).
                transform = core.Transform()
                if (e := element.find('transform[@name="to_world"]')) is not None:
                    for child in reversed(list(e)):
                        match child.tag:
                            case 'matrix':
                                transform = transform.multiply(core.Transform(spy.math.float4x4(np.fromstring(child.get('value').replace(',', ' '), sep=' ', dtype=np.float32))))
                            case 'translate':
                                if (v := child.get('value')) is not None:
                                    vals = [float(x) for x in v.replace(',', ' ').split()]
                                    transform = transform.translate(spy.float3(*vals))
                                else:
                                    transform = transform.translate(spy.float3(float(child.get('x', '0')), float(child.get('y', '0')), float(child.get('z', '0'))))
                            case 'scale':
                                if (v := child.get('value')) is not None:
                                    vals = [float(x) for x in v.replace(',', ' ').split()]
                                    s = spy.float3(*vals) if len(vals) == 3 else spy.float3(vals[0])
                                    transform = transform.scale(s)
                                else:
                                    transform = transform.scale(spy.float3(float(child.get('x', '1')), float(child.get('y', '1')), float(child.get('z', '1'))))
                            case 'rotate':
                                transform = transform.rotate(spy.math.quat_from_angle_axis(spy.math.radians(float(child.get('angle', '0'))), spy.float3(float(child.get('x', '0')), float(child.get('y', '0')), float(child.get('z', '0')))))
                            case 'lookat':
                                target = spy.float3(*[float(x) for x in child.get('target').replace(',', ' ').split()])
                                origin = spy.float3(*[float(x) for x in child.get('origin').replace(',', ' ').split()])
                                up = spy.float3(*[float(x) for x in child.get('up').replace(',', ' ').split()])
                                transform = transform.multiply(core.Transform(spy.math.inverse(spy.math.matrix_from_look_at(origin, target, up, spy.math.Handedness.right_handed))))
                    return transform
                if (e := element.find("*[@name='position']")) is not None:
                    transform = transform.translate(spy.float3(float(e.get('x', '0')), float(e.get('y', '0')), float(e.get('z', '0'))))
                return transform
            
            # <default name=".." value=".."/>, referenced as $name in attribute values
            defaults = {e.get('name'): e.get('value', '') for e in root.findall('default')}

            def resolve(value: str | None) -> str:
                value = value or ''
                return defaults.get(value[1:], value) if value.startswith('$') else value

            def vec3(value: str | None) -> np.ndarray:
                vals = [float(x) for x in resolve(value).replace(',', ' ').split()]
                return np.array(vals * 3 if len(vals) == 1 else vals, dtype=np.float32)

            images = {}  # shared between the bsdfs that use the same file

            def parse_texture(element, default=0.5):
                if element is None:
                    return core.Texture(spy.float3(default))
                match element.tag:
                    case 'rgb' | 'float':
                        return core.Texture(spy.float3(*vec3(element.get('value', str(default)))))
                    case 'texture':
                        filename = resolve(element.find(".//string[@name='filename']").get('value'))
                        raw = element.find(".//boolean[@name='raw']")
                        raw = raw is not None and raw.get('value', 'false').lower() == 'true'
                        if (filename, raw) not in images:
                            images[filename, raw] = core.ImageResource.from_image(program.device, spy.Bitmap(str(directory / filename)), raw=raw)
                        return core.Texture(spy.float3(1), images[filename, raw])
                return core.Texture(spy.float3(default))

            def approximate(name, what):
                import warnings
                warnings.warn(f"{file.name}: bsdf '{name}': {what}", stacklevel=2)

            def parse_bsdf(element, name=''):
                if element is None:  # a shape without a bsdf: Mitsuba's default
                    return bsdfs.Diffuse(name=name, reflectance=core.Texture(spy.float3(0.5)))
                name = name or element.get('id', '')
                kind = element.get('type')
                if kind == 'mask':
                    approximate(name, "opacity ignored, rendered opaque")
                    return parse_bsdf(element.find('bsdf'), name)
                # wrappers: every surface is shaded from both sides, bump maps are not supported
                if kind in ('twosided', 'bumpmap'):
                    if kind == 'bumpmap':
                        approximate(name, "bump map ignored")
                    return parse_bsdf(element.find('bsdf'), name)

                def param(key):
                    return element.find(f"*[@name='{key}']")

                def number(key, default):
                    e = param(key)
                    if e is None:
                        return default
                    value = resolve(e.get('value'))
                    return bsdfs.Ior.get(value if e.tag == 'string' else float(value))

                def color(key, default):
                    e = param(key)
                    return vec3(e.get('value')) if e is not None and e.tag in ('rgb', 'float') else np.full(3, default, np.float32)

                # Mitsuba's alpha is the GGX alpha, the renderer squares its roughness
                roughness = core.Texture(math.sqrt(number('alpha', 0.1))) if kind.startswith('rough') else core.Texture(0.0)
                match kind:
                    case 'diffuse':
                        return bsdfs.Diffuse(name=name, reflectance=parse_texture(param('reflectance')))
                    case 'plastic' | 'roughplastic':
                        return bsdfs.Plastic(name=name, reflectance=parse_texture(param('diffuse_reflectance')), roughness=roughness,
                                             eta_i=core.Texture(number('ext_ior', bsdfs.Ior.air)),
                                             eta_t=core.Texture(number('int_ior', bsdfs.Ior.polypropylene)), layered=True,
                                             nonlinear=param('nonlinear') is not None and param('nonlinear').get('value') == 'true')
                    case 'conductor' | 'roughconductor':
                        # the renderer's conductor is Schlick on its reflectance: the complex IOR enters as
                        # its reflectance at normal incidence, times specular_reflectance
                        material = param('material')
                        material = resolve(material.get('value')) if material is not None else ('none' if param('eta') is None else '')
                        specular = spy.float3(*color('specular_reflectance', 1.0))
                        if material == 'none':  # a perfect mirror
                            eta, k, f0 = spy.float3(1.0), spy.float3(0.0), spy.float3(1.0)
                        else:
                            if not material:
                                eta, k = spy.float3(*color('eta', 0.0)), spy.float3(*color('k', 0.0))
                            else:
                                try:
                                    eta, k = bsdfs.ComplexIor.get(material)
                                except KeyError:
                                    approximate(name, f"unknown conductor '{material}', using Al")
                                    eta, k = bsdfs.ComplexIor.Al
                            f0 = bsdfs.ComplexIor.f0(eta, k)
                        return bsdfs.Conductor(name=name, reflectance=core.Texture(f0 * specular), roughness=roughness,
                                               eta=core.Texture(eta), k=core.Texture(k))
                    case 'dielectric' | 'roughdielectric' | 'thindielectric':
                        eta_i = number('ext_ior', bsdfs.Ior.air)
                        eta_t = number('int_ior', bsdfs.Ior.bk7)
                        transmittance = color('specular_transmittance', 1.0)
                        if not transmittance.any():
                            # no transmission: only the Fresnel reflection of the surface remains
                            f0 = bsdfs.Ior.f0(eta_i, eta_t)
                            return bsdfs.Conductor(name=name, reflectance=core.Texture(spy.float3(f0)), roughness=roughness)
                        if kind == 'thindielectric':
                            # a thin sheet does not bend light: pass straight through, loses its reflection
                            approximate(name, "thin dielectric rendered as a pass-through surface")
                            eta_t = eta_i
                        return bsdfs.Dielectric(name=name, reflectance=core.Texture(spy.float3(*transmittance)), roughness=roughness,
                                                eta_i=core.Texture(eta_i), eta_t=core.Texture(eta_t))
                approximate(name, f"unsupported type '{kind}', using a grey diffuse")
                return bsdfs.Diffuse(name=name, reflectance=core.Texture(spy.float3(0.5)))
            
            def parse_color(element):
                match element.tag:
                    case 'rgb': 
                        val = element.get('value', '0.5 0.5 0.5')
                        return spy.float3(*[float(x) for x in val.replace(',', ' ').split()])
                
                return spy.float3(0.5)  

            bsdf_list = []
            shape_list = []
            emitter_list = []
            sensor_list = []

            for child in root:
                if child.tag == 'bsdf':
                    bsdf = parse_bsdf(child)
                    bsdf_list.append(bsdf)
                    
                if child.tag == 'shape':
                    stype = child.get('type')
                    id = child.get('id', '')
                    bsdf_idx = len(bsdf_list)
                    if (ref := child.find('ref')) is not None:
                        bsdf_id = ref.get('id')
                        bsdf_idx = next((i for i, b in enumerate(bsdf_list) if b.name == bsdf_id), None)
                    else:
                        bsdf = parse_bsdf(child.find('bsdf'))
                        bsdf_list.append(bsdf)

                    emission = spy.float3(0)
                    if (emitter := child.find('emitter')) is not None:
                        val = emitter.find(".//rgb[@name='radiance']").get('value')
                        emission = spy.float3(*vec3(val))
                    
                    if stype in ['obj', 'ply']:
                        filename = child.find(".//string[@name='filename']").get('value')
                        if id == '':
                            id = filename
                        mesh = shapes.Mesh.from_file(name=id, file=directory / filename, bsdf=bsdf_idx, to_world=parse_transform(child))
                        mesh.emission = core.Texture(emission)
                        face_normals = child.find("boolean[@name='face_normals']")
                        if face_normals is not None and resolve(face_normals.get('value', 'false')).lower() == 'true':
                            mesh.normals = np.zeros(0, dtype=np.float32)  # flat shading from the geometric normal
                        if len(mesh.texcoords) > 0:
                            mesh.texcoords[1::2] = 1.0 - mesh.texcoords[1::2]
                        shape_list.append(mesh)
                    if stype == 'rectangle':
                        # Mitsuba rectangle is in XY plane ([-1,1]x[-1,1]), renderer rectangle is in XZ plane ([-0.5,0.5]x[-0.5,0.5])
                        # Rotate 90° around X to convert XY→XZ, scale by 2 to match Mitsuba's [-1,1] range
                        shape_list.append(shapes.Rectangle(name=id, emission=core.Texture(emission), scale=spy.float2(2), bsdf=bsdf_idx, to_world=core.Transform().multiply(parse_transform(child)).rotate(spy.math.quat_from_angle_axis(spy.math.radians(90), spy.float3(1,0,0)))))
                    if spy.math.any(spy.math.gt(emission, spy.float3(0))):
                        emitter_list.append(emitters.Area(name=id, shape=len(shape_list)-1))

                if child.tag == 'emitter':
                    etype = child.get('type')
                    id = child.get('id', '')
                    if etype == 'point':
                        color, intensity = Utils.radiance_to_color_intensity(parse_color(child.find("*[@name='intensity']")))
                        emitter_list.append(emitters.Point(name=id, color=color, profile=core.Texture[float](intensity), to_world=parse_transform(child)))
                    if etype == 'directional':  # delta light along `direction` or to_world's +z
                        irradiance = child.find("*[@name='irradiance']")
                        if (d := child.find("vector[@name='direction']")) is not None:
                            direction = spy.float3(*vec3(d.get('value'))) if d.get('value') is not None \
                                else spy.float3(*[float(resolve(d.get(a, '0'))) for a in 'xyz'])
                        else:
                            m = parse_transform(child)
                            direction = spy.float3(m[0][2], m[1][2], m[2][2])
                        emitter_list.append(emitters.Directional(name=id, direction=direction,
                                                                 irradiance=parse_color(irradiance) if irradiance is not None else spy.float3(1.0)))

                if child.tag == 'sensor':
                    stype = child.get('type')
                    id = child.get('id', '')
                    if stype == 'perspective':
                        width, height = 768, 576  # Mitsuba's film default
                        if (film_element := child.find('film')) is not None:
                            width = int(resolve(film_element.find("integer[@name='width']").get('value'))) if film_element.find("integer[@name='width']") is not None else width
                            height = int(resolve(film_element.find("integer[@name='height']").get('value'))) if film_element.find("integer[@name='height']") is not None else height
                        film = films.HDRFilm(program.device, width, height)
                        fov = 45.0
                        fov_element = child.find(".//float[@name='fov']")
                        if fov_element is not None:
                            fov = float(resolve(fov_element.get('value', '45.0')))
                        # Mitsuba measures the fov along x by default; also y, the smaller or larger image
                        # axis, or the diagonal (converted to x here)
                        fov_axis = child.find("string[@name='fov_axis']")
                        fov_axis = resolve(fov_axis.get('value')).lower() if fov_axis is not None else 'x'
                        if fov_axis == 'smaller':
                            fov_axis = 'x' if width <= height else 'y'
                        elif fov_axis == 'larger':
                            fov_axis = 'y' if width <= height else 'x'
                        elif fov_axis == 'diagonal':
                            fov = math.degrees(2.0 * math.atan(math.tan(math.radians(fov) * 0.5) * width / math.hypot(width, height)))
                            fov_axis = 'x'
                        axis = sensors.FovAxis.Y if fov_axis == 'y' else sensors.FovAxis.X
                        if (to_world_element := child.find("*[@name='to_world']")) is not None:
                            if (e := to_world_element.find('lookat')) is not None:
                                target = spy.float3(*[float(x) for x in e.get('target').replace(',', ' ').split()])
                                eye = spy.float3(*[float(x) for x in e.get('origin').replace(',', ' ').split()])
                                up = spy.float3(*[float(x) for x in e.get('up').replace(',', ' ').split()])
                                sensor_list.append(sensors.Perspective.from_look_at(name=id, eye=eye, target=target, up=up, film=film, fov=fov, fov_axis=axis))
                            else:
                                # Mitsuba camera looks along +Z, renderer along -Z; flip X and Z (180° around Y)
                                mitsuba_flip = spy.float4x4([-1,0,0,0,0,1,0,0,0,0,-1,0,0,0,0,1])
                                to_world = spy.math.mul(parse_transform(child), mitsuba_flip)
                                sensor_list.append(sensors.Perspective(name=id, to_sensor=spy.math.inverse(to_world), film=film, fov=fov, fov_axis=axis))
                        
            _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, bsdf_list)
            _bsdfs.upload()

            # Update shape bsdf addresses
            for shape in shape_list:
                shape.bsdf = _bsdfs.address_of(shape.bsdf)
            _shapes = core.ResourceBuffer[shapes.Shape](program, shape_list)
            _shapes.upload()

            _emitters = core.ResourceBuffer[emitters.Emitter](program, emitter_list)
            for emitter in emitter_list:
                if isinstance(emitter, emitters.Area):
                    emitter.shape = _shapes.address_of(emitter.shape)
            _emitters.upload()

            _sensors = core.ResourceBuffer[sensors.Sensor](program, sensor_list)
            _sensors.upload()

            _acceleration_structure = shapes.AccelerationStructure(program.device)
            _acceleration_structure.update_blas(_shapes.entries)
            _acceleration_structure.update_tlas(_shapes.entries)

            _scene = Scene(program)
            _scene.sensors = _sensors
            _scene.bsdfs = _bsdfs
            _scene.shapes = _shapes
            _scene.emitters = _emitters
            _scene.acceleration_structure = _acceleration_structure
            return _scene
        else:
            import pygltflib
            scene = pygltflib.GLTF2.load(file)
            if scene is None:
                raise Exception(f"Failed to load scene from {file}")

            image_list: list[core.ImageResource] = []
            for image in scene.images:
                if image.uri is not None:
                    image_list.append(core.ImageResource.from_image(program.device, spy.Bitmap(str(file.parent / image.uri))))
                elif image.bufferView is not None:
                    bufferView = scene.bufferViews[image.bufferView]
                    buffer = scene.buffers[bufferView.buffer]
                    data = scene.get_data_from_buffer_uri(buffer.uri)[bufferView.byteOffset:bufferView.byteOffset+bufferView.byteLength]
                    bitmap = spy.Bitmap.load_from_numpy(np.array(np.frombuffer(data, np.uint8)))
                    image_list.append(core.ImageResource.from_image(program.device, bitmap))

            texture_list = []
            for texture in scene.textures:
                texture_list.append(image_list[texture.source])
        
            bsdf_list = [] # aka materials
            for material in scene.materials:
                diffuse_color = material.pbrMetallicRoughness.baseColorFactor[0:3]
                diffuse_texture = None
                if material.pbrMetallicRoughness.baseColorTexture is not None:
                    diffuse_texture = texture_list[material.pbrMetallicRoughness.baseColorTexture.index]
                bsdf_list.append(bsdfs.Diffuse(name=material.name, reflectance=core.Texture(diffuse_color, diffuse_texture)))
            _bsdfs = core.ResourceBuffer(program, bsdf_list)
            _bsdfs.upload()

            def load_accessor(index):
                accessor = scene.accessors[index]
                bufferView = scene.bufferViews[accessor.bufferView]
                buffer = scene.buffers[bufferView.buffer]
                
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
                    buffer=scene.get_data_from_buffer_uri(buffer.uri),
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
                    texcoords = load_accessor(primitive.attributes.TEXCOORD_0).flatten() if primitive.attributes.TEXCOORD_0 is not None else {}
                    meshes[-1].append(shapes.Mesh(name=f"{mesh.name}_{i}", bsdf=primitive.material, vertices=vertices, indices=indices, texcoords=texcoords))

            lights = []
            if scene.extensions:
                if 'KHR_lights_punctual' in scene.extensions:
                    for light in scene.extensions['KHR_lights_punctual']['lights']:
                        match light['type']:
                            case 'point':
                                intensity = light['intensity']
                                if True: # as_candela
                                    # candela (lm/sr) to watt
                                    candela = intensity
                                    lumen = candela * math.pi * 4.0
                                    watt = lumen / 683.0
                                    intensity = watt
                                color = spy.float3(light['color'][0], light['color'][1], light['color'][2])
                                lights.append(emitters.Point(name=light['name'], color=color, profile=core.Texture[float](intensity)))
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
                
                if node.mesh is not None:
                    for mesh in meshes[node.mesh]:
                        mesh.to_world = spy.math.transpose(transform)
                        shape_list.append(copy.deepcopy(mesh))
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

            # Update shape bsdf addresses
            for shape in shape_list:
                shape.bsdf = _bsdfs.address_of(shape.bsdf)
            _shapes = core.ResourceBuffer[shapes.Shape](program, shape_list)
            _shapes.upload()

            _emitters = core.ResourceBuffer[emitters.Emitter](program, emitter_list)
            _emitters.upload()

            _sensors = core.ResourceBuffer[sensors.Sensor](program, sensor_list)
            _sensors.upload()

            _acceleration_structure = shapes.AccelerationStructure(program.device)
            _acceleration_structure.update_blas(_shapes.entries)
            _acceleration_structure.update_tlas(_shapes.entries)

            _scene = Scene(program)
            _scene.sensors = _sensors
            _scene.bsdfs = _bsdfs
            _scene.shapes = _shapes
            _scene.emitters = _emitters
            _scene.acceleration_structure = _acceleration_structure
            return _scene

    @staticmethod
    def _from_fbx(program: spy.ShaderProgram, file: pathlib.Path, max_texture_size: int,
                  doc=None, overrides: dict[str, dict] | None = None,
                  extra_emitters: list[emitters.Emitter] | None = None) -> "Scene":
        """overrides: material properties by material name, as Falcor's scene scripts set them."""
        import warnings
        import tamashii.fbx as fbx
        doc = doc if doc is not None else fbx.Document(file)
        overrides = overrides or {}
        device = program.device
        axes = doc.axis_system()
        unsupported: dict[str, list[str]] = {}  # feature -> names, one warning per feature

        def note(feature: str, name: str):
            unsupported.setdefault(feature, []).append(name)

        def number(p: dict, key: str, default: float) -> float:
            return float(p[key][0]) if p.get(key) else default

        def color(p: dict, key: str, default) -> np.ndarray:
            v = p.get(key)
            return np.array(v[:3] if v and len(v) >= 3 else default, dtype=np.float64)

        def texture_path(texture_id: int) -> pathlib.Path | None:
            node = doc.objects[texture_id]
            names = [node.value("RelativeFilename"), node.value("FileName")]
            for video_id, _ in doc.connected(texture_id, "Video"):
                names += [doc.objects[video_id].value("RelativeFilename"), doc.objects[video_id].value("Filename")]
            for name in names:
                if not name:
                    continue
                name = str(name).replace("\\", "/")
                base = pathlib.PurePosixPath(name).name
                for candidate in (file.parent / name, file.parent / base, file.parent / "textures" / base):
                    if candidate.is_file():
                        return candidate
            return None

        images: dict[pathlib.Path, tuple[core.ImageResource, bool]] = {}

        def color_bitmap(path: pathlib.Path) -> spy.Bitmap:
            """A color texture; DDS keeps sRGB values in plain UNORM formats."""
            bitmap = spy.Bitmap(str(path))
            if path.suffix.lower() == ".dds":
                bitmap.srgb_gamma = True
            return bitmap

        def image(texture_id: int) -> tuple[core.ImageResource, bool] | None:
            """The texture's image and whether its alpha cuts out parts of the surface."""
            path = texture_path(texture_id)
            if path is None:
                return None
            if path not in images:
                bitmap = color_bitmap(path)
                cutout = bitmap.channel_count == 4 and bitmap.component_type == spy.DataStruct.Type.uint8 \
                    and bool((np.asarray(bitmap)[..., 3] < 128).any())
                images[path] = (core.ImageResource.from_image(device, bitmap, max_size=max_texture_size), cutout)
            return images[path]

        def pixels(path: pathlib.Path) -> np.ndarray:
            """Linear RGB pixels of an image."""
            bitmap = color_bitmap(path)
            return np.array(bitmap.convert(spy.Bitmap.PixelFormat.rgb, spy.DataStruct.Type.float32, False))

        channels: dict[tuple[pathlib.Path, int, bool], tuple[float | core.ImageResource, float]] = {}

        def channel(texture_id: int, index: int, invert: bool = False) -> tuple[float | core.ImageResource, float] | None:
            """One channel of a data texture, stored values (no sRGB decoding): a constant if the
            texture is uniform, else an image; and the channel's mean."""
            path = texture_path(texture_id)
            if path is None:
                return None
            if (path, index, invert) not in channels:
                bitmap = spy.Bitmap(str(path))
                data = np.array(bitmap.convert(bitmap.pixel_format, spy.DataStruct.Type.float32, bitmap.srgb_gamma))
                data = data.reshape(data.shape[0], data.shape[1], -1)
                values = np.ascontiguousarray(data[..., min(index, data.shape[2] - 1)])
                if invert:
                    values = 1.0 - values
                if np.ptp(values) < 1.0 / 255.0:
                    channels[path, index, invert] = (float(values.mean()), float(values.mean()))
                else:
                    resized = spy.Bitmap(values)
                    if max_texture_size and max(resized.width, resized.height) > max_texture_size:
                        scale = max_texture_size / max(resized.width, resized.height)
                        resized = resized.resample(max(1, round(resized.width * scale)), max(1, round(resized.height * scale)))
                    channels[path, index, invert] = (core.ImageResource.from_numpy(device, np.array(resized)), float(values.mean()))
            return channels[path, index, invert]

        def scalar_texture(value: float | core.ImageResource) -> core.Texture:
            if isinstance(value, core.ImageResource):
                return core.Texture(1.0, value)
            return core.Texture(value)

        # materials, metal/rough: a metal conductor, a dielectric plastic coat or a transmissive
        # dielectric; diffuse without roughness information. Emission from the emissive color or
        # texture. Overrides (Falcor scene scripts) replace values.
        physical = "3dsMax|Parameters|"
        known_overrides = {"emissiveFactor", "roughness", "metallic", "indexOfRefraction", "specularTransmission",
                           "volumeAbsorption", "baseColor", "doubleSided", "nestedPriority"}
        bsdf_list: list[bsdfs.Bsdf] = []
        material_bsdf: dict[int, int] = {}
        material_emission: dict[int, tuple[np.ndarray, pathlib.Path | None]] = {}
        for id, node in doc.objects.items():
            if node.name != "Material":
                continue
            name = fbx.object_name(node.props[1])
            p = fbx.properties(node)
            o = overrides.get(name, {})
            for key in o.keys() - known_overrides:
                note(f"scene script material property '{key}' ignored", name)
            if "nestedPriority" in o:
                note("nested dielectric priority ignored", name)
            slots = {prop: texture for texture, prop in doc.connected(id, "Texture")}

            base = slots.get("DiffuseColor", slots.get(physical + "base_color_map"))
            loaded = image(base) if base is not None else None
            if base is not None and loaded is None:
                note("missing texture", name)
            factor = number(p, "DiffuseFactor", 1.0)
            if "baseColor" in o:
                reflectance = core.Texture(spy.float3(*list(o["baseColor"])[:3]))
            elif loaded is not None:  # a connected texture replaces the color
                reflectance = core.Texture(spy.float3(factor), loaded[0])
                if loaded[1]:
                    note("cutout opacity (base color alpha), rendered opaque", name)
            else:
                reflectance = core.Texture(spy.float3(*(color(p, "DiffuseColor", (0.8, 0.8, 0.8)) * factor)))

            # roughness and metalness: 3ds Max Physical maps or values, or the occlusion, roughness,
            # metalness channels packed in the specular map (Lumberyard/Falcor convention, e.g. Bistro)
            roughness: float | core.ImageResource | None = None
            metalness = 0.0
            if physical + "roughness" in p or physical + "roughness_map" in slots:
                invert = bool(number(p, physical + "roughness_inv", 0.0))
                r = channel(slots[physical + "roughness_map"], 0, invert) if physical + "roughness_map" in slots else None
                roughness = r[0] if r is not None else (1.0 - number(p, physical + "roughness", 0.0) if invert else number(p, physical + "roughness", 0.0))
                m = channel(slots[physical + "metalness_map"], 0) if physical + "metalness_map" in slots else None
                metalness = m[1] if m is not None else number(p, physical + "metalness", 0.0)
            elif "SpecularColor" in slots and (r := channel(slots["SpecularColor"], 1)) is not None:
                roughness = r[0]
                m = channel(slots["SpecularColor"], 2)
                metalness = m[1] if m is not None else 0.0
            if "roughness" in o:
                roughness = float(o["roughness"])
            if "metallic" in o:
                metalness = float(o["metallic"])

            # transmission: Falcor's specular transmission, a scalar FBX opacity or 3ds Max transparency
            # (transparency maps are cutouts, not supported)
            if "specularTransmission" in o:
                transmissive = float(o["specularTransmission"]) > 0.0
            else:
                transmissive = (number(p, "Opacity", 1.0) < 1.0 and "TransparentColor" not in slots) or \
                    (number(p, physical + "transparency", 0.0) > 0.0 and physical + "transparency_map" not in slots)
            if any(s in slots for s in ("TransparentColor", physical + "transparency_map", physical + "cutout_map")):
                note("transparency/cutout map, rendered opaque", name)

            material_bsdf[id] = len(bsdf_list)
            if transmissive:
                eta = float(o.get("indexOfRefraction", number(p, physical + "trans_ior", 1.5)))
                if "volumeAbsorption" in o:
                    # no participating media: the absorption over ~2.5 cm per refraction tints the surface
                    tint = np.exp(-np.array(list(o["volumeAbsorption"])[:3], dtype=np.float64) * 0.025)
                elif "specularTransmission" in o:
                    tint = np.ones(3)
                else:
                    tint = color(p, "TransparentColor", (1, 1, 1)) * number(p, "TransparencyFactor", 1.0) if "TransparentColor" in p else np.ones(3)
                if bool(number(p, physical + "thin_walled", 0.0)):
                    note("thin walled glass, rendered as a pass-through surface", name)
                    eta = bsdfs.Ior.air
                bsdf_list.append(bsdfs.Dielectric(name=name, reflectance=core.Texture(spy.float3(*tint)),
                                                  roughness=core.Texture(roughness if isinstance(roughness, float) else 0.0),
                                                  eta_i=core.Texture(bsdfs.Ior.air), eta_t=core.Texture(eta)))
            elif roughness is not None and metalness >= 0.5:
                bsdf_list.append(bsdfs.Conductor(name=name, reflectance=reflectance, roughness=scalar_texture(roughness)))
            elif roughness is not None:
                bsdf_list.append(bsdfs.Plastic(name=name, reflectance=reflectance, roughness=scalar_texture(roughness),
                                               eta_i=core.Texture(bsdfs.Ior.air), eta_t=core.Texture(1.5)))
            else:
                bsdf_list.append(bsdfs.Diffuse(name=name, reflectance=reflectance))

            emissive = slots.get("EmissiveColor")
            emissive_path = texture_path(emissive) if emissive is not None else None
            emission = np.full(3, number(p, "EmissiveFactor", 1.0)) if emissive_path is not None \
                else color(p, "EmissiveColor", (0, 0, 0)) * number(p, "EmissiveFactor", 1.0)
            material_emission[id] = (emission * float(o.get("emissiveFactor", 1.0)), emissive_path)

            if any(s in slots for s in ("NormalMap", "Bump", physical + "bump_map", physical + "normalCamera")):
                note("normal/bump map", name)

        default_bsdf: list[int] = []

        def fallback_bsdf() -> int:
            if not default_bsdf:
                default_bsdf.append(len(bsdf_list))
                bsdf_list.append(bsdfs.Diffuse(name="default", reflectance=core.Texture(spy.float3(0.5))))
            return default_bsdf[0]

        emissive_pixels: dict[pathlib.Path, np.ndarray] = {}

        def split_emissive(geo: fbx.Geometry, triangles: np.ndarray, emission: np.ndarray, path: pathlib.Path | None):
            """(triangles, emission) parts: an emissive texture is sampled at the triangle centres
            and its lit triangles emit their area weighted mean, the renderer's emission being
            constant per shape."""
            if path is None:
                return [(triangles, emission)]
            if path not in emissive_pixels:
                emissive_pixels[path] = pixels(path)
            texture = emissive_pixels[path]
            if geo.uvs is None:
                return [(triangles, emission * texture.reshape(-1, 3).mean(axis=0))]
            uv = geo.uvs[geo.corners[triangles]].mean(axis=1)
            h, w = texture.shape[:2]
            x = np.clip((np.mod(uv[:, 0], 1.0) * w).astype(np.int64), 0, w - 1)
            y = np.clip((np.mod(1.0 - uv[:, 1], 1.0) * h).astype(np.int64), 0, h - 1)
            texel = texture[y, x] * emission
            lit = texel.max(axis=1) > 1e-3
            if not lit.any():
                return [(triangles, np.zeros(3))]
            p = geo.positions[geo.corners[triangles[lit]]]
            area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
            mean = (texel[lit] * area[:, None]).sum(axis=0) / max(area.sum(), 1e-12)
            return [(triangles[~lit], np.zeros(3)), (triangles[lit], mean)]

        # meshes: one per material (and emission) of a model; a geometry used again with the
        # same materials becomes instances of the first meshes
        shape_list: list[shapes.Shape] = []
        emitter_list: list[emitters.Emitter] = []
        built: dict[tuple, list[shapes.Mesh]] = {}
        bounds: list[np.ndarray] = []  # world space corners of the shapes' boxes
        box = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64)
        for id, node in doc.objects.items():
            if node.name != "Model":
                continue
            geometries = [g for g, _ in doc.connected(id, "Geometry") if len(doc.objects[g].props) > 2 and doc.objects[g].props[2] == "Mesh"]
            if not geometries:
                continue
            name = fbx.object_name(node.props[1])
            materials = [m for m, _ in doc.connected(id, "Material")]
            world = axes @ doc.world_transform(id) @ fbx.geometric_transform(node)
            to_world = core.Transform(spy.float4x4(world.astype(np.float32)))
            for geometry in geometries:
                key = (geometry, tuple(materials))
                if key in built:
                    for mesh in built[key]:
                        shape_list.append(shapes.Instance(mesh, to_world=to_world, name=name))
                        lo, hi = np.array(mesh.vertices).reshape(-1, 3).min(axis=0), np.array(mesh.vertices).reshape(-1, 3).max(axis=0)
                        bounds.append((lo + box * (hi - lo)) @ world[:3, :3].T + world[:3, 3])
                        if spy.math.any(spy.math.gt(mesh.emission.factor, spy.float3(0))):
                            emitter_list.append(emitters.Area(name=name, shape=len(shape_list) - 1))
                    continue
                geo = fbx.Geometry(doc.objects[geometry])
                lo, hi = geo.positions.min(axis=0), geo.positions.max(axis=0)
                bounds.append((lo + box * (hi - lo)) @ world[:3, :3].T + world[:3, 3])
                built[key] = []
                for slot in np.unique(geo.materials):
                    material = materials[slot] if 0 <= slot < len(materials) else None
                    bsdf = material_bsdf[material] if material is not None and material in material_bsdf else fallback_bsdf()
                    emission, emissive_path = material_emission.get(material, (np.zeros(3), None))
                    triangles = np.flatnonzero(geo.materials == slot)
                    for part, emit in split_emissive(geo, triangles, emission, emissive_path) if emission.max() > 0 else [(triangles, np.zeros(3))]:
                        if len(part) == 0:
                            continue
                        vertices, indices, normals, uvs = geo.submesh(part)
                        if uvs is not None:
                            uvs = uvs.copy()
                            uvs[:, 1] = 1.0 - uvs[:, 1]  # FBX has its uv origin at the bottom left
                        mesh = shapes.Mesh(name=f"{name}_{slot}", bsdf=bsdf, vertices=vertices.reshape(-1), indices=indices,
                                           normals=normals.reshape(-1) if normals is not None else np.zeros(0, dtype=np.float32),
                                           texcoords=uvs.reshape(-1) if uvs is not None else np.zeros(0, dtype=np.float32),
                                           emission=core.Texture(spy.float3(*emit)), to_world=to_world)
                        shape_list.append(mesh)
                        built[key].append(mesh)
                        if emit.max() > 0:
                            emitter_list.append(emitters.Area(name=mesh.name, shape=len(shape_list) - 1))

        # cameras and lights, placed by their models
        points = np.concatenate(bounds) if bounds else np.zeros((1, 3))
        lo, hi = points.min(axis=0), points.max(axis=0)
        sensor_list: list[sensors.Sensor] = []
        for id, node in doc.objects.items():
            if node.name != "NodeAttribute" or len(node.props) < 3 or node.props[2] not in ("Camera", "Light"):
                continue
            models = [m for m, _ in doc.connected(id, "Model", children=False)]
            if not models:
                continue
            model = doc.objects[models[0]]
            name = fbx.object_name(model.props[1])
            world = axes @ doc.world_transform(models[0]) @ fbx.geometric_transform(model)
            p = fbx.properties(node)
            if node.props[2] == "Light":
                kind = int(number(p, "LightType", 0))
                if kind in (0, 2):  # point, spot
                    if kind == 2:
                        note("spot cone, rendered as a point light", name)
                    intensity = number(p, "Intensity", 100.0) / 100.0  # FBX intensities are percentages
                    emitter_list.append(emitters.Point(name=name, color=spy.float3(*color(p, "Color", (1, 1, 1))),
                                                       profile=core.Texture[float](intensity),
                                                       to_world=core.Transform().translate(world[:3, 3].tolist())))
                elif kind == 1:  # directional: shines along the model's -y axis
                    intensity = number(p, "Intensity", 100.0) / 100.0
                    emitter_list.append(emitters.Directional(name=name, direction=spy.float3(*(world[:3, :3] @ np.array([0.0, -1.0, 0.0]))),
                                                             irradiance=spy.float3(*(color(p, "Color", (1, 1, 1)) * intensity))))
                else:
                    note({3: "area light", 4: "volume light"}.get(kind, "light type"), name)
                continue
            width, height = int(number(p, "AspectWidth", 0)), int(number(p, "AspectHeight", 0))
            film = films.HDRFilm(device, width, height) if width > 0 and height > 0 else films.HDRFilm(device)
            mode = int(number(p, "ApertureMode", 2))
            if mode == 3:  # from the focal length (mm) and the film gate (inches) fitted to the image
                focal = number(p, "FocalLength", 34.89)
                gate_width, gate_height = number(p, "FilmWidth", 0.816) * 25.4, number(p, "FilmHeight", 0.612) * 25.4
                fit = int(number(p, "GateFit", 0))  # none, vertical, horizontal, fill, overscan, stretch
                wider = film.aspect() > gate_width / gate_height
                if fit == 2 or (fit == 3 and wider) or (fit == 4 and not wider):
                    fov, axis = math.degrees(2.0 * math.atan(gate_width / (2.0 * focal))), sensors.FovAxis.X
                else:
                    fov, axis = math.degrees(2.0 * math.atan(gate_height / (2.0 * focal))), sensors.FovAxis.Y
            elif mode == 0:
                fov, axis = number(p, "FieldOfViewY", 25.115), sensors.FovAxis.Y
            else:
                fov, axis = number(p, "FieldOfView", 25.115), sensors.FovAxis.X if mode == 1 else sensors.FovAxis.Y
            camera = world @ fbx.euler((0.0, -90.0, 0.0))  # FBX cameras look along +X
            camera[:3, :3] /= np.linalg.norm(camera[:3, :3], axis=0)
            to_world = spy.float4x4(camera.astype(np.float32))
            sensor_list.append(sensors.Perspective(name=name, to_sensor=spy.math.inverse(to_world), film=film, fov=fov, fov_axis=axis))

        if not sensor_list:  # no camera: stand at one end of the longer horizontal axis, looking along it
            center, extent = (lo + hi) * 0.5, hi - lo
            along = 0 if extent[0] >= extent[2] else 2
            eye = center.copy()
            eye[along] -= 0.25 * extent[along]
            eye[1] = lo[1] + 0.15 * extent[1]
            target = center.copy()
            target[1] = eye[1]
            sensor_list.append(sensors.Perspective.from_look_at(name="default_camera", eye=eye.tolist(), target=target.tolist(), up=[0, 1, 0],
                                                                film=films.HDRFilm(device), fov=60))

        for feature, names in unsupported.items():
            shown = ", ".join(names[:4]) + (", ..." if len(names) > 4 else "")
            warnings.warn(f"{file.name}: {feature} on {len(names)} ({shown})", stacklevel=3)

        emitter_list += extra_emitters or []
        _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, bsdf_list)
        _bsdfs.upload()
        for shape in shape_list:
            shape.bsdf = _bsdfs.address_of(shape.bsdf)
        _shapes = core.ResourceBuffer[shapes.Shape](program, shape_list)
        _shapes.upload()
        for emitter in emitter_list:
            if isinstance(emitter, emitters.Area):
                emitter.shape = _shapes.address_of(emitter.shape)
        _emitters = core.ResourceBuffer[emitters.Emitter](program, emitter_list)
        _emitters.upload()
        _sensors = core.ResourceBuffer[sensors.Sensor](program, sensor_list)
        _sensors.upload()
        _acceleration_structure = shapes.AccelerationStructure(device)
        _acceleration_structure.update_blas(_shapes.entries)
        _acceleration_structure.update_tlas(_shapes.entries)

        _scene = Scene(program)
        _scene.sensors = _sensors
        _scene.bsdfs = _bsdfs
        _scene.shapes = _shapes
        _scene.emitters = _emitters
        _scene.acceleration_structure = _acceleration_structure
        return _scene

    @staticmethod
    def _from_pyscene(program: spy.ShaderProgram, file: pathlib.Path, max_texture_size: int) -> "Scene":
        """A Falcor scene script. It runs against a stand-in for Falcor's scene builder, with a few
        builtins and no imports, which records the imported scene, the environment map and the
        material changes."""
        import builtins
        import warnings
        import tamashii.fbx as fbx

        class Material:
            defaults = {"emissiveFactor": 1.0}
            name: str
            changes: dict

            def __init__(self, name: str):
                object.__setattr__(self, "name", name)
                object.__setattr__(self, "changes", {})

            def __getattr__(self, key):
                changes = object.__getattribute__(self, "changes")
                if key in changes:
                    return changes[key]
                if key in Material.defaults:
                    return Material.defaults[key]
                raise AttributeError(f"material property '{key}' is read before it is set")

            def __setattr__(self, key, value):
                object.__getattribute__(self, "changes")[key] = value

        class EnvMap:
            def __init__(self, path: str):
                self.path, self.intensity, self.tint, self.rotation = path, 1.0, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0)

        class SceneBuilder:
            def __init__(self):
                self.imports: list[pathlib.Path] = []
                self.documents: dict[pathlib.Path, fbx.Document] = {}
                self.materials: list[Material] = []
                self.envMap: EnvMap | None = None

            def importScene(self, name: str, *args, **kwargs):
                path = file.parent / name
                self.imports.append(path)
                if path.suffix.lower() == ".fbx":
                    self.documents[path] = fbx.Document(path)
                    self.materials += [Material(fbx.object_name(o.props[1])) for o in self.documents[path].objects.values() if o.name == "Material"]

            def getMaterial(self, name: str) -> Material:
                material = next((m for m in self.materials if m.name == name), None)
                if material is None:
                    raise KeyError(f"{file.name}: no material '{name}'")
                return material

        def vector(*values):
            return tuple(float(v) for v in values)

        allowed = ("abs", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "print", "range", "round", "str", "tuple", "zip")
        builder = SceneBuilder()
        exec(compile(file.read_text(encoding="utf-8"), str(file), "exec"),
             {"__builtins__": {name: getattr(builtins, name) for name in allowed}, "sceneBuilder": builder,
              "EnvMap": EnvMap, "float2": vector, "float3": vector, "float4": vector})
        if not builder.imports:
            raise ValueError(f"{file.name} imports no scene")
        if len(builder.imports) > 1:
            warnings.warn(f"{file.name}: only the first of {len(builder.imports)} imported scenes is loaded", stacklevel=3)
        path = builder.imports[0]
        if path.suffix.lower() != ".fbx":
            raise ValueError(f"{file.name}: only FBX scenes can be imported, not {path.name}")

        extra: list[emitters.Emitter] = []
        if (env := builder.envMap) is not None:
            bitmap = spy.Bitmap(str(file.parent / env.path)).convert(spy.Bitmap.PixelFormat.rgb, spy.DataStruct.Type.float32, False)
            if max_texture_size and bitmap.width > 2 * max_texture_size:
                bitmap = bitmap.resample(2 * max_texture_size, max(1, round(bitmap.height * 2 * max_texture_size / bitmap.width)))
            radiance = np.array(bitmap) * float(env.intensity) * np.array(env.tint, dtype=np.float32)
            tensor = core.create_or_resize_tensor_typed(program.device, None, np.ascontiguousarray(radiance, dtype=np.float32), "float3")
            assert tensor is not None, "empty environment map"
            environment = emitters.Constant(name="environment", radiance=core.Texture(spy.float3(1.0), core.ImageResource(tensor)))
            # Falcor measures the lat-long map's azimuth from -z, the renderer from +x
            environment.to_world = spy.math.transpose(spy.float4x4([0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1]))
            if any(float(r) != 0.0 for r in env.rotation):
                warnings.warn(f"{file.name}: environment map rotation ignored", stacklevel=3)
            extra.append(environment)
        overrides = {m.name: dict(m.changes) for m in builder.materials if m.changes}
        return Scene._from_fbx(program, path, max_texture_size, doc=builder.documents[path], overrides=overrides, extra_emitters=extra)

    @staticmethod
    def test_scene(program: spy.ShaderProgram):
        _device = program.device
        _sensors = core.ResourceBuffer[sensors.Sensor](program, [
            sensors.Perspective.from_look_at(name="cam", eye=[0, 0.0, -4], target=[0, 0, 0], up=[0, 1, 0], film=films.HDRFilm(_device), fov=45)
        ])
        _sensors.upload()

        _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, [
            bsdfs.Diffuse(name="", reflectance=core.Texture(spy.float3(0.8, 0.2, 0.2))),
            bsdfs.Diffuse(name="", reflectance=core.Texture(spy.float3(0.2, 0.8, 0.2))),
        ])
        _bsdfs.upload()

        _shapes = core.ResourceBuffer[shapes.Shape](program, [
            shapes.Sphere(bsdf=_bsdfs.address_of(0), to_world=core.Transform().translate([1.0, 1.0, 1.0]), radius=0.5),
            shapes.Sphere(bsdf=_bsdfs.address_of(1), to_world=core.Transform().translate([-1.0, -1.0, 1.0]), radius=0.5),
            shapes.Mesh(bsdf=_bsdfs.address_of(0), vertices=np.array([0.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0, 1.0], dtype=np.float32), indices=np.array([0, 1, 2], dtype=np.uint32)),
            shapes.Mesh.from_file(bsdf=_bsdfs.address_of(1), file="_cache/mitsuba_scenes/scenes/meshes/bunny.ply", to_world=core.Transform().translate([0.0, -0.3, -2.0])),
            shapes.Mesh.from_file(bsdf=_bsdfs.address_of(0), file="_cache/mitsuba_scenes/scenes/meshes/sphere.obj", to_world=core.Transform().scale([0.1, 0.1, 0.1])),
            shapes.Sphere(bsdf=_bsdfs.address_of(0), radius=0.2, emission=core.Texture(spy.float3(40))),
            shapes.Rectangle(name="rect", bsdf=_bsdfs.address_of(0), to_world=core.Transform().translate([0.0, -1.0, 0.0])),
        ])
        _shapes.upload()

        _emitters = core.ResourceBuffer[emitters.Emitter](program, [
            # emitters.Point(name="", color=spy.float3(1.0, 1.0, 1.0), profile=core.Texture[float](6.0), to_world=core.Transform().translate([0.0, 0.0, -4.0])),
            # emitters.Constant(name="", radiance==core.Texture(spy.float3(0.5))),
            emitters.Area(name="", shape=_shapes.address_of(5)),
        ])
        _emitters.upload()

        _acceleration_structure = shapes.AccelerationStructure(_device)
        _acceleration_structure.update_blas(_shapes.entries)
        _acceleration_structure.update_tlas(_shapes.entries)
        
        _scene = Scene(program)
        _scene.sensors = _sensors
        _scene.bsdfs = _bsdfs
        _scene.shapes = _shapes
        _scene.emitters = _emitters
        _scene.acceleration_structure = _acceleration_structure
        return _scene

    @staticmethod
    def simple_shadow(program: spy.ShaderProgram):
        _device = program.device
        _sensors = core.ResourceBuffer[sensors.Sensor](program, [
            sensors.Perspective.from_look_at(name="cam", eye=[0, 1.1, -4], target=[0, 0, 0], up=[0, 1, 0], film=films.HDRFilm(_device), fov=60)
        ])
        _sensors.upload()

        _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, [
            bsdfs.Diffuse(name="", reflectance=core.Texture(spy.float3(1.0, 1.0, 1.0))),
        ])
        _bsdfs.upload()

        _shapes = core.ResourceBuffer[shapes.Shape](program, [
            shapes.Mesh(name="floor", bsdf=_bsdfs.address_of(0), vertices=np.array([10.0, 0.0, -10.0, -10.0, 0.0, -10.0, -10.0, 0.0, 10.0, 10.0, 0.0, 10.0], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Mesh(name="blocker", bsdf=_bsdfs.address_of(0), vertices=np.array([1.5, 1.0, -1.5, -1.5, 1.0, -1.5, -1.5, 1.0, 1.5], dtype=np.float32), indices=np.array([0, 1, 2], dtype=np.uint32)),
            shapes.Mesh(name="light", bsdf=_bsdfs.address_of(0), emission=core.Texture(spy.float3(1.0)), vertices=np.array([1.0, 2.0, -1.0, 1.0, 2.0, 1.0, -1.0, 2.0, 1.0, -1.0, 2.0, -1.0], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
        ])
        _shapes.upload()

        _emitters = core.ResourceBuffer[emitters.Emitter](program, [
            emitters.Area(name="", shape=_shapes.address_of(2)),
            # emitters.Constant(name="", radiance=spy.float3(0.5)),
        ])
        _emitters.upload()

        _acceleration_structure = shapes.AccelerationStructure(_device)
        _acceleration_structure.update_blas(_shapes.entries)
        _acceleration_structure.update_tlas(_shapes.entries)

        _scene = Scene(program)
        _scene.sensors = _sensors
        _scene.bsdfs = _bsdfs
        _scene.shapes = _shapes
        _scene.emitters = _emitters
        _scene.acceleration_structure = _acceleration_structure
        return _scene

    @staticmethod
    def hosek_wilkie(program: spy.ShaderProgram, turbidity: float = 3.0, scale: float = 0.02,
                     latitude: float = 48.21, longitude: float = 16.37, timezone: float = 1.0,
                     date: tuple[int, int, int] = (2025, 6, 21), hour: float = 12.0):
        """A sphere on a ground plane, lit only by the Hosek-Wilkie sky.

        Midsummer noon in Vienna by default. Move the sun later via `emitters["sky"]`.
        """
        _device = program.device
        _sensors = core.ResourceBuffer[sensors.Sensor](program, [
            sensors.Perspective.from_look_at(name="cam", eye=[0, 1.0, -5], target=[0, 0.8, 0], up=[0, 1, 0], film=films.HDRFilm(_device), fov=55)
        ])
        _sensors.upload()

        _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, [
            bsdfs.Diffuse(name="ground", reflectance=core.Texture(spy.float3(0.5))),
            bsdfs.Diffuse(name="sphere", reflectance=core.Texture(spy.float3(0.8, 0.3, 0.2))),
        ])
        _bsdfs.upload()

        _shapes = core.ResourceBuffer[shapes.Shape](program, [
            # huge: a plane's edge sits atan(eye height / extent) below the true
            # horizon, and the sky is black there, so a small one leaves a dark band
            shapes.Mesh(name="ground", bsdf=_bsdfs.address_of(0), vertices=np.array([1e4, 0.0, -1e4, -1e4, 0.0, -1e4, -1e4, 0.0, 1e4, 1e4, 0.0, 1e4], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Sphere(name="sphere", bsdf=_bsdfs.address_of(1), radius=0.8, to_world=core.Transform().translate([0.0, 0.8, 0.0])),
        ])
        _shapes.upload()

        _sky = emitters.HosekWilkie(turbidity=turbidity, scale=scale, name="sky", to_world=core.Transform().translate([0.0, 2.4, 0.0]))
        _sky.configure_from_time(latitude, longitude, timezone, *date, hour)
        _emitters = core.ResourceBuffer[emitters.Emitter](program, [_sky])
        _emitters.upload()

        _acceleration_structure = shapes.AccelerationStructure(_device)
        _acceleration_structure.update_blas(_shapes.entries)
        _acceleration_structure.update_tlas(_shapes.entries)

        _scene = Scene(program)
        _scene.sensors = _sensors
        _scene.bsdfs = _bsdfs
        _scene.shapes = _shapes
        _scene.emitters = _emitters
        _scene.acceleration_structure = _acceleration_structure
        return _scene

    @staticmethod
    def cornell_box(program: spy.ShaderProgram):
        _device = program.device
        _sensors = core.ResourceBuffer[sensors.Sensor](program, [
            sensors.Perspective.from_look_at(name="cam", eye=[278, 273, -800], target=[278, 273, 0], up=[0,1,0], film=films.HDRFilm(_device), fov=60)
        ])
        _sensors.upload()

        _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, [
            bsdfs.Diffuse(name="white", reflectance=core.Texture(spy.float3(1.0, 1.0, 1.0))),
            bsdfs.Diffuse(name="green", reflectance=core.Texture(spy.float3(0.0, 1.0, 0.0))),
            bsdfs.Diffuse(name="red", reflectance=core.Texture(spy.float3(1.0, 0.0, 0.0))),
        ])
        _bsdfs.upload()

        _shapes = core.ResourceBuffer[shapes.Shape](program, [
            shapes.Mesh(name="Floor", bsdf=_bsdfs.address_of(0), vertices=np.array([552.8, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 559.2, 549.6, 0.0, 559.2], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Mesh(name="Ceiling", bsdf=_bsdfs.address_of(0), vertices=np.array([556.0, 548.8, 0.0, 556.0, 548.8, 559.2, 0.0, 548.8, 559.2, 0.0, 548.8, 0.0], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Mesh(name="Back", bsdf=_bsdfs.address_of(0), vertices=np.array([549.6, 0.0, 559.2, 0.0, 0.0, 559.2, 0.0, 548.8, 559.2, 556.0, 548.8, 559.2], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Mesh(name="Right", bsdf=_bsdfs.address_of(1), vertices=np.array([0.0, 0.0, 559.2, 0.0, 0.0, 0.0, 0.0, 548.8, 0.0, 0.0, 548.8, 559.2], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Mesh(name="Left", bsdf=_bsdfs.address_of(2), vertices=np.array([552.8, 0.0, 0.0, 549.6, 0.0, 559.2, 556.0, 548.8, 559.2, 556.0, 548.8, 0.0], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
            shapes.Mesh(name="Tall Block", bsdf=_bsdfs.address_of(0), vertices=np.array([
                423.0, 330.0, 247.0, 265.0, 330.0, 296.0, 314.0, 330.0, 456.0, 472.0, 330.0, 406.0, 
                423.0, 0.0, 247.0, 423.0, 330.0, 247.0, 472.0, 330.0, 406.0, 472.0, 0.0, 406.0, 
                472.0, 0.0, 406.0, 472.0, 330.0, 406.0, 314.0, 330.0, 456.0, 314.0, 0.0, 456.0,
                314.0, 0.0, 456.0, 314.0, 330.0, 456.0, 265.0, 330.0, 296.0, 265.0, 0.0, 296.0,
                265.0, 0.0, 296.0, 265.0, 330.0, 296.0, 423.0, 330.0, 247.0, 423.0, 0.0, 247.0,
                ], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15, 16, 17, 18, 16, 18, 19], dtype=np.uint32)),
            shapes.Mesh(name="Short Block", bsdf=_bsdfs.address_of(0), vertices=np.array([ 
                130.0, 165.0, 65.0, 82.0, 165.0, 225.0, 240.0, 165.0, 272.0, 290.0, 165.0, 114.0,
                290.0, 0.0, 114.0, 290.0, 165.0, 114.0, 240.0, 165.0, 272.0, 240.0, 0.0, 272.0,
                130.0, 0.0, 65.0, 130.0, 165.0, 65.0, 290.0, 165.0, 114.0, 290.0, 0.0, 114.0,
                82.0, 0.0, 225.0, 82.0, 165.0, 225.0, 130.0, 165.0, 65.0, 130.0, 0.0, 65.0,
                240.0, 0.0, 272.0, 240.0, 165.0, 272.0, 82.0, 165.0, 225.0, 82.0, 0.0, 225.0,
                ], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15, 16, 17, 18, 16, 18, 19], dtype=np.uint32)),
            shapes.Mesh(name="Light", bsdf=_bsdfs.address_of(0), emission=core.Texture(spy.float3(5.0)), vertices=np.array([343.0, 548.7, 227.0, 343.0, 548.7, 332.0, 213.0, 548.7, 332.0, 213.0, 548.7, 227.0], dtype=np.float32), indices=np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)),
        ])
        _shapes.upload()

        _emitters = core.ResourceBuffer[emitters.Emitter](program, [
            emitters.Area(name="", shape=_shapes.address_of(7)),
        ])
        _emitters.upload()

        _acceleration_structure = shapes.AccelerationStructure(_device)
        _acceleration_structure.update_blas(_shapes.entries)
        _acceleration_structure.update_tlas(_shapes.entries)

        _scene = Scene(program)
        _scene.sensors = _sensors
        _scene.bsdfs = _bsdfs
        _scene.shapes = _shapes
        _scene.emitters = _emitters
        _scene.acceleration_structure = _acceleration_structure
        return _scene
