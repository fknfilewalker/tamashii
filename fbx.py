"""FBX reader: binary (6.x/7.x) and ASCII files into one node tree, and the FBX scene semantics
on top of it (objects, connections, properties, transforms, triangulated geometry).

Node names, properties and children follow the file; object names are normalised to the ASCII
form "Class::Name" (binary stores "Name\\x00\\x01Class"). Array properties are numpy arrays.
"""
import math
import pathlib
import re
import struct
import zlib
import numpy as np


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


def load(file: str | pathlib.Path) -> Node:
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
        self.root = load(self.file)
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
