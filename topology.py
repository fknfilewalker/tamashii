"""Triangle mesh topology on plain arrays; no indices: every three vertices are a triangle.

Normal map tangents are per triangle corner: xyz along +u, w the bitangent side, b = w cross(n, t)
pointing to -v (image up)."""
import numpy as np
import numpy.typing as npt

FLT_MIN = np.float32(1.17549435e-38)


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _normalize(v, eps=0.0):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length > eps)


def _project(v, n):  # into the plane of n, normalized
    return _normalize(v - n * _dot(n, v)[..., None])


def triangles(indices: npt.ArrayLike, vertex_count: int) -> npt.NDArray[np.int64]:
    """Vertex indices, (T, 3)."""
    tri = np.asarray(indices).reshape(-1) if len(indices) else np.arange(vertex_count)
    return tri[:len(tri) // 3 * 3].astype(np.int64).reshape(-1, 3)


def vertex_areas(vertices: npt.NDArray[np.float32], tri: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
    """A third of the area of each vertex' triangles."""
    v0, v1, v2 = vertices[tri[:, 0]], vertices[tri[:, 1]], vertices[tri[:, 2]]
    area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) * 0.5
    return np.bincount(tri.reshape(-1), weights=np.repeat(area / 3.0, 3), minlength=len(vertices)).astype(np.float32)


def vertex_normals(vertices: npt.NDArray[np.float32], tri: npt.NDArray[np.int64]) -> npt.NDArray[np.float32]:
    """Unit normals, averaged over each vertex' triangles by corner angle."""
    P = vertices[tri]
    a, b = _normalize(np.roll(P, 1, axis=1) - P), _normalize(np.roll(P, -1, axis=1) - P)
    angles = np.arccos(np.clip(_dot(a, b), -1.0, 1.0))
    face = _normalize(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))
    normals = np.zeros_like(vertices)
    np.add.at(normals, tri, face[:, None] * angles[..., None])
    return _normalize(normals)


def _edges(tri):
    """Of each triangle edge (v0 v1, v1 v2, v2 v0), in that order: its unique edge, and the unique
    edges' first occurrence and vertices, numbered by first occurrence."""
    a, b = tri.reshape(-1), np.roll(tri, -1, axis=1).reshape(-1)
    key = np.minimum(a, b) * (tri.max(initial=0) + 1) + np.maximum(a, b)
    _, first, edge = np.unique(key, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    first = first[order]
    return rank[edge], first, np.stack([a[first], b[first]], axis=1)


def _last(edge, count):
    last = np.zeros(count, np.int64)
    np.maximum.at(last, edge, np.arange(len(edge)))
    return last


def neighbors(tri: npt.NDArray[np.int64]) -> npt.NDArray[np.int32]:
    """Triangle across each edge (v0 v1, v1 v2, v2 v0), or -1, (T, 3). Of more than two triangles on
    an edge, the first links to the last and the others to the first."""
    edge, first, _ = _edges(tri)
    linked = first[edge]
    linked[first] = _last(edge, len(first))
    return np.where(linked == np.arange(len(edge)), -1, linked // 3).astype(np.int32).reshape(-1, 3)


def _split(corner, mid):
    """The corners of the four triangles, from those of the old one and its edges' midpoints."""
    return np.stack([corner[:, 0], mid[:, 0], mid[:, 2], corner[:, 1], mid[:, 1], mid[:, 0],
                     corner[:, 2], mid[:, 2], mid[:, 1], mid[:, 0], mid[:, 1], mid[:, 2]], axis=1)


def subdivide(vertices: npt.NDArray[np.float32], tri: npt.NDArray[np.int64], smooth: bool = True):
    """Splits each triangle into four, by Loop subdivision or else flat. Returns the vertices, the
    triangles and the edges (E, 2) whose midpoints are the vertices appended to the old ones."""
    edge, first, ends = _edges(tri)
    middle = 0.5 * vertices[ends].sum(axis=1)
    old = vertices.copy()
    if smooth:
        uses = np.bincount(edge, minlength=len(ends))
        inner, border = uses > 1, uses == 1
        # edges: the vertices opposite the first two triangles pull the midpoint
        opposite = np.roll(tri, 1, axis=1).reshape(-1)
        other = opposite[_last(edge, len(ends))]
        middle[inner] = (0.375 * vertices[ends].sum(axis=1) + 0.125 * (vertices[opposite[first]] + vertices[other]))[inner]
        # inner vertices: weighted by valence
        def ring(edges):
            total, count = np.zeros_like(vertices), np.bincount(edges.reshape(-1), minlength=len(vertices))
            np.add.at(total, edges, vertices[edges[:, ::-1]])
            return total, count
        total, valence = ring(ends)
        beta = np.zeros(len(vertices), np.float32)
        used = valence > 0
        beta[used] = (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / valence[used])) ** 2) / valence[used]
        old = (1 - valence * beta)[:, None].astype(np.float32) * vertices + beta[:, None] * total
        # border vertices: only along the border; corners of several borders stay
        total, count = ring(ends[border])
        old[count > 0] = vertices[count > 0]
        along = count == 2
        old[along] = 0.75 * vertices[along] + 0.125 * total[along]
    split = _split(tri, edge.reshape(-1, 3) + len(vertices))
    return np.concatenate([old, middle]), split.reshape(-1, 3), ends


def split_vertices(values: npt.NDArray, edges: npt.NDArray[np.int64], vertex_count: int) -> npt.NDArray:
    """Flat per vertex values of the subdivided mesh: those of new vertices are blended."""
    values = values.reshape(vertex_count, -1)
    return np.concatenate([values, values[edges].mean(axis=1, dtype=values.dtype)]).reshape(-1)


def split_corners(values: npt.NDArray, width: int) -> npt.NDArray:
    """Flat per triangle corner values (width each) of the subdivided mesh."""
    corner = values.reshape(-1, 3, width)
    return _split(corner, (corner + np.roll(corner, -1, axis=1)) / 2).reshape(-1)


def _inputs(positions, normals, texcoords, indices):
    p = np.asarray(positions, np.float32).reshape(-1, 3)
    n = np.asarray(normals, np.float32).reshape(-1, 3)
    uv = np.asarray(texcoords, np.float32).reshape(-1, 2)
    return p, n, uv, triangles(indices, len(p))


def _uv_gradients(P, UV):
    """Per triangle: twice the signed uv area, and dp/du and dp/dv scaled by it."""
    d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    (u1, v1), (u2, v2) = (UV[:, 1] - UV[:, 0]).T, (UV[:, 2] - UV[:, 0]).T
    return u1 * v2 - v1 * u2, v2[:, None] * d1 - v1[:, None] * d2, u1[:, None] * d2 - u2[:, None] * d1


def _average(dpdu, P, N, target, count):
    """Triangle directions projected at each corner and averaged per target (T, 3), weighted by the
    corner angle; targets below 0 are skipped."""
    a = _project(np.roll(P, 1, axis=1) - P, N)
    b = _project(np.roll(P, -1, axis=1) - P, N)
    angles = np.arccos(np.clip(_dot(a, b), -1.0, 1.0))
    result = np.zeros((count, 3), np.float32)
    for k in range(3):
        ok = target[:, k] >= 0
        np.add.at(result, target[ok, k], _project(dpdu[ok], N[ok, k]) * angles[ok, k, None])
    return result


def triangle_tangents(positions: npt.ArrayLike, normals: npt.ArrayLike, texcoords: npt.ArrayLike, indices: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """One tangent per triangle; normals may be empty. 0 where the uvs have no area."""
    p, n, uv, tri = _inputs(positions, normals, texcoords, indices)
    P = p[tri]
    area, dpdu, _ = _uv_gradients(P, uv[tri])
    face = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    facing = _dot(n[tri].sum(axis=1), face) if len(n) else 1
    side = np.where(area * facing >= 0, np.float32(-1), np.float32(1))
    return np.repeat(np.c_[_normalize(dpdu * np.sign(area)[:, None]), side], 3, axis=0)


def angle_weighted_tangents(positions: npt.ArrayLike, normals: npt.ArrayLike, texcoords: npt.ArrayLike, indices: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """One tangent per vertex, averaged over its triangles by corner angle; the bitangent side is per
    triangle. Matches Mitsuba's Mesh::compute_tangents."""
    p, n, uv, tri = _inputs(positions, normals, texcoords, indices)
    P, N = p[tri], n[tri]
    corners = triangle_tangents(positions, normals, texcoords, indices).reshape(-1, 3, 4)
    has_surface = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]).any(axis=1)
    target = np.where((corners[:, 0, :3].any(axis=1) & has_surface)[:, None], tri, -1)
    tangents = _normalize(_average(corners[:, 0, :3], P, N, target, len(p)))[tri]
    averaged = tangents.any(axis=2)
    corners[averaged, :3] = tangents[averaged]
    return corners.reshape(-1, 4)


def _mikk_neighbors(welded: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Triangle across each edge (i, i + 1), of opposite direction, or -1 (BuildNeighborsFast)."""
    count = len(welded)
    a, b = welded.reshape(-1), np.roll(welded, -1, axis=1).reshape(-1)
    face, slot = np.repeat(np.arange(count), 3), np.tile(np.arange(3), count)
    lo, hi, forward = np.minimum(a, b), np.maximum(a, b), a < b
    order = np.lexsort((face, hi, lo))
    lo, hi, forward, face, slot = lo[order], hi[order], forward[order], face[order], slot[order]
    starts = np.flatnonzero(np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])])
    sizes = np.diff(np.r_[starts, len(lo)])
    neighbors = np.full((count, 3), -1, np.int64)
    pairs = starts[(sizes == 2)]
    pairs = pairs[forward[pairs] != forward[pairs + 1]]
    neighbors[face[pairs], slot[pairs]] = face[pairs + 1]
    neighbors[face[pairs + 1], slot[pairs + 1]] = face[pairs]
    for start, size in zip(starts[sizes > 2], sizes[sizes > 2]):
        for x in range(start, start + size):
            if neighbors[face[x], slot[x]] != -1:
                continue
            for y in range(x + 1, start + size):
                if forward[y] != forward[x] and neighbors[face[y], slot[y]] == -1:
                    neighbors[face[x], slot[x]], neighbors[face[y], slot[y]] = face[y], face[x]
                    break
    return neighbors


def _groups(welded, neighbors, orient, any_orient):
    """Group of each corner, -1 if none: the connected triangles of one uv orientation around a
    vertex (Build4RuleGroups, sequential: a triangle of any orientation joins the first group)."""
    welded, neighbors = welded.tolist(), neighbors.tolist()
    orient, any_orient = orient.tolist(), any_orient.tolist()
    assigned = [[-1, -1, -1] for _ in welded]
    group_orient = []
    for f in range(len(welded)):
        if any_orient[f]:
            continue
        for i in range(3):
            if assigned[f][i] != -1:
                continue
            g, vertex, o = len(group_orient), welded[f][i], orient[f]
            group_orient.append(o)
            assigned[f][i] = g
            stack = [neighbors[f][(i + 2) % 3], neighbors[f][i]]  # left (edge i) first
            while stack:
                t = stack.pop()
                if t < 0:
                    continue
                verts = welded[t]
                j = 0 if verts[0] == vertex else 1 if verts[1] == vertex else 2
                if assigned[t][j] != -1:
                    continue
                if any_orient[t] and assigned[t] == [-1, -1, -1]:
                    orient[t] = o
                if orient[t] != o:
                    continue
                assigned[t][j] = g
                stack.append(neighbors[t][(j + 2) % 3])
                stack.append(neighbors[t][j])
    return np.array(assigned, np.int64).reshape(-1, 3), np.array(group_orient, bool)


def mikktspace(positions: npt.ArrayLike, normals: npt.ArrayLike, texcoords: npt.ArrayLike, indices: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """MikkTSpace (Mikkelsen 2008), as the reference genTangSpaceDefault on triangles."""
    p, n, uv, tri = _inputs(positions, normals, texcoords, indices)
    P, N, UV = p[tri], n[tri], uv[tri]

    # weld identical corners
    key = np.ascontiguousarray(np.concatenate([P, N, UV], axis=2).reshape(-1, 8) + np.float32(0))  # -0 == 0
    welded = np.unique(key.view(np.dtype((np.void, key.dtype.itemsize * 8))).ravel(), return_inverse=True)[1].reshape(-1, 3)
    degenerate = (P == np.roll(P, 1, axis=1)).all(axis=2).any(axis=1)
    good = ~degenerate
    P, N, UV, vertices = P[good], N[good], UV[good], welded[good]

    area, dpdu, dpdv = _uv_gradients(P, UV)
    orient = area > 0
    len_u, len_v = np.linalg.norm(dpdu, axis=1), np.linalg.norm(dpdv, axis=1)
    has_area = np.abs(area) > FLT_MIN
    with np.errstate(divide='ignore', invalid='ignore'):
        any_orient = ~(has_area & (len_u / np.abs(area) > FLT_MIN) & (len_v / np.abs(area) > FLT_MIN))
    dpdu = _normalize(np.where(orient[:, None], dpdu, -dpdu), FLT_MIN)

    groups, group_orient = _groups(vertices, _mikk_neighbors(vertices), orient, any_orient)
    target = np.where(any_orient[:, None], -1, groups)
    tangents = _normalize(_average(dpdu, P, N, target, len(group_orient)), FLT_MIN)

    # w: MikkTSpace's bitangent follows +v, ours is image up, -v. Ungrouped corners keep its default
    corners = np.full((len(P), 3, 4), (1, 0, 0, 1), np.float32)
    grouped = groups >= 0
    corners[grouped, :3] = tangents[groups[grouped]]
    corners[grouped, 3] = np.where(group_orient[groups[grouped]], -1, 1)

    out = np.full((len(tri), 3, 4), (1, 0, 0, 1), np.float32)
    out[good] = corners
    if degenerate.any():  # these copy the first good corner of their vertex
        used, first_corner = np.unique(vertices, return_index=True)
        first = np.full(welded.max() + 1, -1)
        first[used] = first_corner
        source = np.where(degenerate[:, None], first[welded], -1)
        out[source >= 0] = corners.reshape(-1, 4)[source[source >= 0]]
    return out.reshape(-1, 4)
