"""FBX scenes. A reader for binary (6.x/7.x) and ASCII files into one node tree, the FBX scene
semantics on top of it (objects, connections, properties, transforms, triangulated geometry),
and load(), which builds a Scene from them.

Node names, properties and children follow the file; object names are normalised to the ASCII
form "Class::Name" (binary stores "Name\\x00\\x01Class"). Array properties are numpy arrays.
"""
import math
import pathlib
import re
import struct
import warnings
import zlib
import numpy as np
from tamashii._spy import spy
import tamashii.bsdfs as bsdfs
import tamashii.core as core
import tamashii.emitters as emitters
import tamashii.films as films
import tamashii.sensors as sensors
import tamashii.shapes as shapes
from tamashii.scene import Scene


class Node:
    __slots__ = ("name", "props", "children")

    def __init__(self, name: str, props: list, children: list["Node"]):
        self.name = name
        self.props = props
        self.children = children

    def find(self, name: str) -> "Node | None":
        return next((c for c in self.children if c.name == name), None)

    def find_all(self, name: str) -> list["Node"]:
        return [c for c in self.children if c.name == name]

    def value(self, name: str, default=None):
        """The first property of the child `name`."""
        child = self.find(name)
        return child.props[0] if child is not None and child.props else default

    def __repr__(self):
        return f"Node({self.name}, {self.props[:3]}, {len(self.children)} children)"


_BINARY_MAGIC = b"Kaydara FBX Binary  \x00"
_ARRAY_TYPES = {ord("f"): np.float32, ord("d"): np.float64, ord("l"): np.int64, ord("i"): np.int32, ord("b"): np.bool_}
_SCALAR_TYPES = {ord("Y"): ("<h", 2), ord("C"): ("<?", 1), ord("I"): ("<i", 4), ord("F"): ("<f", 4),
                 ord("D"): ("<d", 8), ord("L"): ("<q", 8)}


def _binary_string(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    if "\x00\x01" in text:  # object names: "Name\x00\x01Class" -> "Class::Name"
        name, cls = text.split("\x00\x01", 1)
        return f"{cls}::{name}"
    return text


def _parse_binary(data: bytes) -> Node:
    version = struct.unpack_from("<I", data, 23)[0]
    header = struct.Struct("<QQQ" if version >= 7500 else "<III")
    unpack_from = struct.unpack_from

    def read_node(offset: int) -> tuple[Node | None, int]:
        end, prop_count, _ = header.unpack_from(data, offset)
        offset += header.size
        name_length = data[offset]
        offset += 1
        if end == 0:  # null record: end of a children list
            return None, offset
        name = data[offset:offset + name_length].decode("ascii")
        offset += name_length
        props = []
        for _ in range(prop_count):
            kind = data[offset]
            offset += 1
            if kind in _SCALAR_TYPES:
                fmt, size = _SCALAR_TYPES[kind]
                props.append(unpack_from(fmt, data, offset)[0])
                offset += size
            elif kind in _ARRAY_TYPES:
                count, encoding, length = unpack_from("<III", data, offset)
                offset += 12
                raw = data[offset:offset + length]
                offset += length
                if encoding == 1:
                    raw = zlib.decompress(raw)
                props.append(np.frombuffer(raw, dtype=_ARRAY_TYPES[kind], count=count))
            elif kind in (ord("S"), ord("R")):
                length = unpack_from("<I", data, offset)[0]
                offset += 4
                raw = data[offset:offset + length]
                offset += length
                props.append(_binary_string(raw) if kind == ord("S") else raw)
            else:
                raise ValueError(f"FBX: unknown property type {chr(kind)!r} in node {name}")
        children = []
        while offset < end:
            child, offset = read_node(offset)
            if child is None:
                break
            children.append(child)
        return Node(name, props, children), end

    root = Node("", [version], [])
    offset = 27
    while offset < len(data) - header.size:
        node, offset = read_node(offset)
        if node is None:
            break
        root.children.append(node)
    return root


_ASCII_VALUE = re.compile(r'"([^"]*)"|([^,\s][^,]*)')


def _ascii_value(token: str):
    token = token.strip()
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token


def _parse_ascii(text: str) -> Node:
    root = Node("", [0], [])
    stack = [root]
    pos, size = 0, len(text)
    while pos < size:
        end = text.find("\n", pos)
        if end < 0:
            end = size
        line = text[pos:end].strip()
        pos = end + 1
        if not line or line[0] == ";":
            continue
        if line[0] == "}":
            stack.pop()
            continue
        name, _, rest = line.partition(":")
        rest = rest.strip()
        if rest.startswith("*"):  # array: "Name: *count {" then "a: v,v,..." over many lines, then "}"
            close = text.find("}", pos)
            body = text[pos:close]
            body = body[body.find(":") + 1:]
            stack[-1].children.append(Node(name, [np.fromstring(body, sep=",")], []))
            pos = text.find("\n", close) + 1 or size
            continue
        opens = rest.endswith("{")
        if opens:
            rest = rest[:-1]
        props = [m.group(1) if m.group(1) is not None else _ascii_value(m.group(2)) for m in _ASCII_VALUE.finditer(rest)]
        node = Node(name, props, [])
        stack[-1].children.append(node)
        if opens:
            stack.append(node)
    return root


def read(file: str | pathlib.Path) -> Node:
    """The node tree of a binary or ASCII FBX file."""
    data = pathlib.Path(file).read_bytes()
    if data.startswith(_BINARY_MAGIC):
        return _parse_binary(data)
    return _parse_ascii(data.decode("utf-8", errors="replace"))


def object_name(full_name: str) -> str:
    """"Class::Name" -> "Name"."""
    return full_name.split("::", 1)[1] if "::" in full_name else full_name


def properties(node: Node | None) -> dict[str, list]:
    """The Properties70 (or Properties60) values of an object, by name."""
    result = {}
    if node is None:
        return result
    block = node.find("Properties70") or node.find("Properties60")
    if block is None:
        return result
    for p in block.children:
        if p.props:
            result[p.props[0]] = p.props[4:] if block.name == "Properties70" else p.props[3:]
    return result


def _vec(props: dict, name: str, default) -> np.ndarray:
    values = props.get(name)
    return np.array(values[:3] if values and len(values) >= 3 else default, dtype=np.float64)


def _translation(t) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = t
    return m


def _scaling(s) -> np.ndarray:
    return np.diag([s[0], s[1], s[2], 1.0])


def euler(degrees, order: int = 0) -> np.ndarray:
    """Rotation matrix of FBX Euler angles in degrees. The order enum names the axis applied
    first: 0 XYZ (the default, R = Rz Ry Rx), 1 XZY, 2 YZX, 3 YXZ, 4 ZXY, 5 ZYX, 6 spheric XYZ."""
    x, y, z = np.radians(degrees)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    axes = {
        "X": np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]]),
        "Y": np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]]),
        "Z": np.array([[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
    }
    sequence = ["XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX", "XYZ"][order if 0 <= order <= 6 else 0]
    m = np.eye(4)
    for axis in sequence:
        m = axes[axis] @ m
    return m


def local_transform(model: Node) -> np.ndarray:
    """A model's transform relative to its parent:
    T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1."""
    p = properties(model)
    active = bool(p.get("RotationActive", [0])[0])
    order = int(p.get("RotationOrder", [0])[0]) if active else 0
    rotation_pivot = _translation(_vec(p, "RotationPivot", (0, 0, 0)))
    scaling_pivot = _translation(_vec(p, "ScalingPivot", (0, 0, 0)))
    pre = euler(_vec(p, "PreRotation", (0, 0, 0))) if active else np.eye(4)
    post = euler(_vec(p, "PostRotation", (0, 0, 0))) if active else np.eye(4)
    return (_translation(_vec(p, "Lcl Translation", (0, 0, 0)))
            @ _translation(_vec(p, "RotationOffset", (0, 0, 0))) @ rotation_pivot
            @ pre @ euler(_vec(p, "Lcl Rotation", (0, 0, 0)), order) @ np.linalg.inv(post)
            @ np.linalg.inv(rotation_pivot)
            @ _translation(_vec(p, "ScalingOffset", (0, 0, 0))) @ scaling_pivot
            @ _scaling(_vec(p, "Lcl Scaling", (1, 1, 1))) @ np.linalg.inv(scaling_pivot))


def geometric_transform(model: Node) -> np.ndarray:
    """The offset of a model's own geometry (and attributes), not inherited by its children."""
    p = properties(model)
    return (_translation(_vec(p, "GeometricTranslation", (0, 0, 0)))
            @ euler(_vec(p, "GeometricRotation", (0, 0, 0)))
            @ _scaling(_vec(p, "GeometricScaling", (1, 1, 1))))


class Document:
    """The objects of an FBX file and the connections between them."""

    def __init__(self, file: str | pathlib.Path):
        self.file = pathlib.Path(file)
        self.root = read(self.file)
        self.settings = properties(self.root.find("GlobalSettings"))
        objects = self.root.find("Objects")
        self.objects: dict[int, Node] = {int(o.props[0]): o for o in objects.children if o.props} if objects else {}
        # connections in file order: material order on a model is the material index of its geometry
        self.children: dict[int, list[tuple[int, str]]] = {}
        self.parents: dict[int, list[tuple[int, str]]] = {}
        connections = self.root.find("Connections")
        for c in connections.children if connections else []:
            if len(c.props) < 3:
                continue
            child, parent = int(c.props[1]), int(c.props[2])
            prop = c.props[3] if len(c.props) > 3 else ""
            self.children.setdefault(parent, []).append((child, prop))
            self.parents.setdefault(child, []).append((parent, prop))
        self._world: dict[int, np.ndarray] = {}

    def connected(self, id: int, kind: str | None = None, children: bool = True) -> list[tuple[int, str]]:
        """Objects connected below (children) or above `id`, optionally of node kind `kind`."""
        links = (self.children if children else self.parents).get(id, [])
        return [(i, p) for i, p in links if i in self.objects and (kind is None or self.objects[i].name == kind)]

    def axis_system(self) -> np.ndarray:
        """Rotates the file's axes to right-handed Y up, Z towards the viewer, scaled to meters."""
        s = self.settings
        def axis(name: str, default: int):
            index = int(s.get(name, [default])[0])
            sign = int(s.get(name + "Sign", [1])[0])
            v = np.zeros(3)
            v[index] = sign
            return v
        right, up, front = axis("CoordAxis", 0), axis("UpAxis", 1), axis("FrontAxis", 2)
        m = np.eye(4)
        m[0, :3], m[1, :3], m[2, :3] = right, up, front
        meters = float(s.get("UnitScaleFactor", [1.0])[0]) / 100.0
        return _scaling((meters, meters, meters)) @ m

    def world_transform(self, model_id: int) -> np.ndarray:
        """A model's transform to the file's world space."""
        if model_id not in self._world:
            parent = next((i for i, _ in self.connected(model_id, "Model", children=False)), None)
            local = local_transform(self.objects[model_id])
            self._world[model_id] = local if parent is None else self.world_transform(parent) @ local
        return self._world[model_id]


def _layer(geometry: Node, element: str, values: str, index: str, components: int,
           vertex: np.ndarray, polygon: np.ndarray) -> np.ndarray | None:
    """A layer element (normals, uvs, ...) of the first layer, one value per polygon corner."""
    layer = next((e for e in geometry.find_all(element) if not e.props or int(e.props[0]) == 0), None)
    if layer is None or layer.find(values) is None:
        return None
    data = np.asarray(layer.value(values)).reshape(-1, components)
    mapping = layer.value("MappingInformationType", "ByPolygonVertex")
    reference = layer.value("ReferenceInformationType", "Direct")
    corners = len(vertex)
    if mapping == "ByPolygonVertex":
        lookup = np.arange(corners)
    elif mapping in ("ByVertex", "ByVertice"):
        lookup = vertex
    elif mapping == "ByPolygon":
        lookup = polygon
    else:  # AllSame
        lookup = np.zeros(corners, dtype=np.int64)
    if reference in ("IndexToDirect", "Index") and layer.find(index) is not None:
        lookup = np.asarray(layer.value(index)).astype(np.int64)[lookup]
    return data[lookup]


class Geometry:
    """A triangulated FBX mesh: per triangle corner positions, normals and uvs, and per triangle
    the material slot of the model it is attached to."""

    def __init__(self, node: Node):
        positions = np.asarray(node.value("Vertices")).reshape(-1, 3)
        polygon_vertex = np.asarray(node.value("PolygonVertexIndex")).astype(np.int64)
        last = polygon_vertex < 0  # the last corner of a polygon is stored as ~index
        vertex = np.where(last, ~polygon_vertex, polygon_vertex)
        starts = np.flatnonzero(np.concatenate(([True], last[:-1])))
        polygon = np.cumsum(np.concatenate(([0], last[:-1]))).astype(np.int64)
        sizes = np.diff(np.append(starts, len(vertex)))
        position_in_polygon = np.arange(len(vertex)) - starts[polygon]
        # fan triangulation: (first, c, c + 1) for the inner corners c of each polygon
        fan = np.flatnonzero((position_in_polygon >= 1) & (position_in_polygon <= sizes[polygon] - 2))
        self.corners = np.stack((starts[polygon[fan]], fan, fan + 1), axis=1)
        self.positions = positions[vertex]
        self.normals = _layer(node, "LayerElementNormal", "Normals", "NormalsIndex", 3, vertex, polygon)
        self.uvs = _layer(node, "LayerElementUV", "UV", "UVIndex", 2, vertex, polygon)
        material = _layer(node, "LayerElementMaterial", "Materials", "", 1, vertex, polygon)
        self.materials = (material[self.corners[:, 0], 0].astype(np.int64) if material is not None
                          else np.zeros(len(self.corners), dtype=np.int64))

    def submesh(self, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """(vertices, indices, normals, uvs) of the selected triangles (a mask or indices), with
        shared vertices merged."""
        corners = self.corners[triangles].reshape(-1)
        columns = [self.positions[corners]]
        if self.normals is not None:
            columns.append(self.normals[corners])
        if self.uvs is not None:
            columns.append(self.uvs[corners])
        attributes = np.ascontiguousarray(np.concatenate(columns, axis=1), dtype=np.float32)
        keys = attributes.view(np.dtype((np.void, attributes.dtype.itemsize * attributes.shape[1]))).reshape(-1)
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        unique = attributes[first]
        normals = unique[:, 3:6] if self.normals is not None else None
        uvs = unique[:, -2:] if self.uvs is not None else None
        return unique[:, :3], inverse.astype(np.uint32).reshape(-1), normals, uvs


def load(program: spy.ShaderProgram, file: pathlib.Path, max_texture_size: int = 0,
         doc: Document | None = None, overrides: dict[str, dict] | None = None,
         extra_emitters: list[emitters.Emitter] | None = None) -> Scene:
    """overrides: material properties by material name, as Falcor's scene scripts set them."""
    doc = doc if doc is not None else Document(file)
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
        name = object_name(node.props[1])
        p = properties(node)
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

    def split_emissive(geo: Geometry, triangles: np.ndarray, emission: np.ndarray, path: pathlib.Path | None):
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
        name = object_name(node.props[1])
        materials = [m for m, _ in doc.connected(id, "Material")]
        world = axes @ doc.world_transform(id) @ geometric_transform(node)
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
            geo = Geometry(doc.objects[geometry])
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
                                       emission=core.Texture(spy.float3(*emit)), to_world=to_world,
                                       two_sided=True)  # FBX does not say which side emits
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
        name = object_name(model.props[1])
        world = axes @ doc.world_transform(models[0]) @ geometric_transform(model)
        p = properties(node)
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
        camera = world @ euler((0.0, -90.0, 0.0))  # FBX cameras look along +X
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
    return Scene.assemble(program, bsdf_list, shape_list, emitter_list, sensor_list)
