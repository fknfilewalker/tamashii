"""Mitsuba 3 XML scenes."""
import math
import pathlib
import warnings
import xml.etree.ElementTree as ET
import numpy as np
from tamashii._spy import spy
import tamashii.bsdfs as bsdfs
import tamashii.core as core
import tamashii.emitters as emitters
import tamashii.films as films
import tamashii.media as media
import tamashii.sensors as sensors
import tamashii.shapes as shapes
import tamashii.topology as topology
from tamashii.scene import Scene


def radiance_to_color_intensity(radiance: spy.float3):
    intensity = np.max([radiance.x, radiance.y, radiance.z])
    return radiance / intensity, intensity


def cube(flip: bool = False) -> dict:
    """Mitsuba's cube: [-1, 1]^3, a flat quad per face, normals outward (inward when flipped)."""
    vertices, normals, indices = [], [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3); n[axis] = sign
            u = np.zeros(3); u[(axis + 1) % 3] = 1.0
            v = np.cross(n, u)  # u x v = n: counter-clockwise seen from outside
            base = len(vertices)
            for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                vertices.append(n + a * u + b * v)
                normals.append(-n if flip else n)
            quad = [base, base + 1, base + 2, base, base + 2, base + 3]
            indices += quad[::-1] if flip else quad
    return dict(vertices=np.array(vertices, np.float32).flatten(), normals=np.array(normals, np.float32).flatten(),
                indices=np.array(indices, np.uint32))


def load(program: spy.ShaderProgram, file: pathlib.Path, max_texture_size: int = 0) -> Scene:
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

    def boolean(element, name: str) -> bool:
        e = element.find(f"boolean[@name='{name}']") if element is not None else None
        return e is not None and resolve(e.get('value', 'false')).lower() == 'true'

    def vec3(value: str | None) -> np.ndarray:
        vals = [float(x) for x in resolve(value).replace(',', ' ').split()]
        return np.array(vals * 3 if len(vals) == 1 else vals, dtype=np.float32)

    def scalar(element, name: str, default: float) -> float:
        e = element.find(f"float[@name='{name}']")
        return float(resolve(e.get('value'))) if e is not None else default

    def rgb(element, name: str, default: float) -> np.ndarray:
        e = element.find(f"*[@name='{name}']")
        return vec3(e.get('value')) if e is not None and e.tag in ('rgb', 'float') else np.full(3, default, np.float32)

    def xyz(element) -> np.ndarray:
        """A <point> or <vector>: value="x, y, z", or x, y and z."""
        if element.get('value') is not None:
            return vec3(element.get('value'))
        return np.array([float(resolve(element.get(a, '0'))) for a in 'xyz'], np.float32)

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
                    images[filename, raw] = core.ImageResource.from_image(program.device, spy.Bitmap(str(directory / filename)), raw=raw, max_size=max_texture_size)
                return core.Texture(spy.float3(1), images[filename, raw])
        return core.Texture(spy.float3(default))

    def approximate(name, what):
        warnings.warn(f"{file.name}: bsdf '{name}': {what}", stacklevel=2)

    def parse_bsdf(element, name='', maps=None):
        if element is None:  # a shape without a bsdf: Mitsuba's default
            return bsdfs.Diffuse(name=name, reflectance=core.Texture(spy.float3(0.5)))
        name = name or element.get('id', '')
        kind = element.get('type')
        if kind == 'mask':
            approximate(name, "opacity ignored, rendered opaque")
            return parse_bsdf(element.find('bsdf'), name, maps)
        # wrappers: every surface is shaded from both sides; bump maps are not supported
        if kind in ('twosided', 'bumpmap', 'normalmap'):
            texture = element.find('texture')
            if kind == 'bumpmap':
                approximate(name, "bump map ignored")
            elif kind == 'normalmap' and maps is not None and texture is not None:
                # Mitsuba's +y follows +v: image down
                maps['normal_map'] = parse_texture(texture)
                maps['normal_map'].factor = spy.float3(1.0, -1.0, 1.0)
            return parse_bsdf(element.find('bsdf'), name, maps)

        def param(key):
            return element.find(f"*[@name='{key}']")

        def number(key, default):
            e = param(key)
            if e is None:
                return default
            value = resolve(e.get('value'))
            return bsdfs.Ior.get(value if e.tag == 'string' else float(value))

        # Mitsuba's alpha is the GGX alpha, the renderer squares its roughness
        roughness = core.Texture(math.sqrt(number('alpha', 0.1))) if kind.startswith('rough') else core.Texture(0.0)
        match kind:
            case 'null':  # an index-matched boundary of a medium
                return bsdfs.Null(name=name)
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
                specular = spy.float3(*rgb(element, 'specular_reflectance', 1.0))
                if material == 'none':  # a perfect mirror
                    eta, k, f0 = spy.float3(1.0), spy.float3(0.0), spy.float3(1.0)
                else:
                    if not material:
                        eta, k = spy.float3(*rgb(element, 'eta', 0.0)), spy.float3(*rgb(element, 'k', 0.0))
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
                transmittance = rgb(element, 'specular_transmittance', 1.0)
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

    medium_list = []

    def parse_medium(element) -> int | None:
        """Index into medium_list of a <medium> or a <ref> to one; None without one or if it is unsupported."""
        if element is None:
            return None
        name, kind = element.get('id', ''), element.get('type')
        if element.tag == 'ref':
            return next((i for i, m in enumerate(medium_list) if m.name == name), None)
        if kind != 'homogeneous':
            warnings.warn(f"{file.name}: medium '{name}': type '{kind}' unsupported, ignored", stacklevel=2)
            return None
        g = 0.0
        if (phase := element.find('phase')) is not None:
            if phase.get('type') == 'hg':
                g = scalar(phase, 'g', 0.8)
            elif phase.get('type') != 'isotropic':
                warnings.warn(f"{file.name}: medium '{name}': phase '{phase.get('type')}' unsupported, isotropic", stacklevel=2)
        medium_list.append(media.Homogeneous(name=name, sigma_t=spy.float3(*rgb(element, 'sigma_t', 1.0)),
                                             albedo=spy.float3(*rgb(element, 'albedo', 0.75)), g=g, scale=scalar(element, 'scale', 1.0)))
        return len(medium_list) - 1

    bsdf_list = []
    shape_list = []
    emitter_list = []
    sensor_list = []

    bsdf_maps: list[dict] = []  # by bsdf index

    for child in root:
        if child.tag == 'medium':
            parse_medium(child)

        if child.tag == 'bsdf':
            bsdf_maps.append({})
            bsdf = parse_bsdf(child, maps=bsdf_maps[-1])
            bsdf_list.append(bsdf)

        if child.tag == 'shape':
            stype = child.get('type')
            id = child.get('id', '')
            bsdf_idx = len(bsdf_list)
            shape_count = len(shape_list)
            if (ref := next((r for r in child.findall('ref') if r.get('name') not in ('interior', 'exterior')), None)) is not None:
                bsdf_id = ref.get('id')
                bsdf_idx = next((i for i, b in enumerate(bsdf_list) if b.name == bsdf_id), None)
            else:
                bsdf_maps.append({})
                bsdf = parse_bsdf(child.find('bsdf'), maps=bsdf_maps[-1])
                bsdf_list.append(bsdf)
            maps = bsdf_maps[bsdf_idx] if bsdf_idx is not None else {}

            emission = spy.float3(0)
            if (emitter := child.find('emitter')) is not None:
                val = emitter.find(".//rgb[@name='radiance']").get('value')
                emission = spy.float3(*vec3(val))
            # area lights emit along the normal; two_sided is ours, Mitsuba rejects it
            two_sided = boolean(emitter, 'two_sided')
            flip = boolean(child, 'flip_normals')

            if stype in ['obj', 'ply']:
                filename = child.find(".//string[@name='filename']").get('value')
                if id == '':
                    id = filename
                mesh = shapes.Mesh.from_file(name=id, file=directory / filename, bsdf=bsdf_idx, to_world=parse_transform(child), flip_normals=flip)
                mesh.emission = core.Texture(emission)
                mesh.two_sided = two_sided
                mesh.normal_map = maps.get('normal_map')
                if boolean(child, 'face_normals'):
                    mesh.normals = np.zeros(0, dtype=np.float32)  # flat shading from the geometric normal
                if len(mesh.texcoords) > 0:
                    mesh.texcoords[1::2] = 1.0 - mesh.texcoords[1::2]
                if mesh.normal_map is not None and len(mesh.normals) and len(mesh.texcoords):
                    mesh.tangents = topology.angle_weighted_tangents(mesh.vertices, mesh.normals, mesh.texcoords, mesh.indices).reshape(-1)
                shape_list.append(mesh)
            if stype == 'rectangle':
                if maps:
                    approximate(bsdf_list[bsdf_idx].name, "normal map on a rectangle ignored")
                # Mitsuba rectangle is in XY plane ([-1,1]x[-1,1]), renderer rectangle is in XZ plane ([-0.5,0.5]x[-0.5,0.5])
                # Rotate 90° around X to convert XY→XZ (-90°: normal to -z), scale by 2 to match Mitsuba's [-1,1] range
                angle = -90 if flip else 90
                shape_list.append(shapes.Rectangle(name=id, emission=core.Texture(emission), two_sided=two_sided, scale=spy.float2(2), bsdf=bsdf_idx, to_world=core.Transform().multiply(parse_transform(child)).rotate(spy.math.quat_from_angle_axis(spy.math.radians(angle), spy.float3(1,0,0)))))
            if stype == 'sphere':
                center = child.find("point[@name='center']")
                if flip:
                    warnings.warn(f"{file.name}: sphere '{id}': flip_normals ignored", stacklevel=2)
                shape_list.append(shapes.Sphere(name=id, bsdf=bsdf_idx, radius=scalar(child, 'radius', 1.0),
                                                emission=core.Texture(emission), two_sided=two_sided,
                                                to_world=parse_transform(child).translate(spy.float3(*(xyz(center) if center is not None else (0, 0, 0))))))
            if stype == 'cube':
                shape_list.append(shapes.Mesh(name=id, bsdf=bsdf_idx, **cube(flip), emission=core.Texture(emission),
                                              two_sided=two_sided, to_world=parse_transform(child)))
            if len(shape_list) > shape_count:
                shape_list[-1].interior = parse_medium(child.find("*[@name='interior']"))
                shape_list[-1].exterior = parse_medium(child.find("*[@name='exterior']"))
            if spy.math.any(spy.math.gt(emission, spy.float3(0))):
                emitter_list.append(emitters.Area(name=id, shape=len(shape_list)-1))

        if child.tag == 'emitter':
            etype = child.get('type')
            id = child.get('id', '')
            if etype == 'point':
                color, intensity = radiance_to_color_intensity(parse_color(child.find("*[@name='intensity']")))
                emitter_list.append(emitters.Point(name=id, color=color, profile=core.Texture[float](intensity), to_world=parse_transform(child)))
            if etype == 'constant':
                radiance = child.find("*[@name='radiance']")
                emitter_list.append(emitters.Constant(name=id, radiance=core.Texture(spy.float3(*vec3(radiance.get('value') if radiance is not None else '1')))))
            if etype == 'directional':  # delta light along `direction` or to_world's +z
                irradiance = child.find("*[@name='irradiance']")
                if (d := child.find("vector[@name='direction']")) is not None:
                    direction = spy.float3(*xyz(d))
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
                    sensor_list[-1].medium = next((i for e in child if e.tag in ('medium', 'ref') and (i := parse_medium(e)) is not None), None)

    return Scene.assemble(program, bsdf_list, shape_list, emitter_list, sensor_list, medium_list)
