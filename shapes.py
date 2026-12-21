from __future__ import annotations
from abc import abstractmethod
from tamashii._spy import spy
import tamashii.core as core
import numpy as np
import numpy.typing as npt
import tamashii.emitters as emitters

class AABB:
    min: spy.float3
    max: spy.float3

    def __init__(self, min: spy.float3 = spy.float3(float('inf')), max: spy.float3 = spy.float3(float('-inf'))):
        self.min = min
        self.max = max

    def combine(self, other: AABB):
        self.min = spy.float3(np.minimum(self.min, other.min))
        self.max = spy.float3(np.maximum(self.max, other.max))

    def transform(self, mat: 'spy.float4x4') -> AABB:
        # the center moves with mat (row vectors: p @ mat), the half extent with its absolute values
        m = mat.to_numpy()
        lo, hi = np.array(self.min, dtype=np.float64), np.array(self.max, dtype=np.float64)
        center = (lo + hi) * 0.5 @ m[:3, :3] + m[3, :3]
        extent = (hi - lo) * 0.5 @ np.abs(m[:3, :3])
        return AABB(spy.float3(*(center - extent)), spy.float3(*(center + extent)))


class Shape(core.Interface):
    INTERFACE = "IShape<float>"
    blas: spy.AccelerationStructure | None = None
    mask: int = 0xFF
    bsdf: int
    emission: core.Texture[spy.float3]  # radiance
    two_sided: bool = False  # emits from both sides
    to_world: 'spy.float4x4'
    to_world_tensor: spy.Tensor | None = None

    def bounds(self) -> AABB:
        return self.local_bounds().transform(self.to_world)

    @abstractmethod
    def local_bounds(self) -> AABB:
        pass

class Rectangle(Shape):

    def __init__(self, 
                 bsdf: int, 
                 scale: 'spy.float2param'=spy.float2(1.0),
                 emission: core.Texture[spy.float3]=core.Texture(spy.float3(0.0)), 
                 two_sided: bool=False,
                 to_world: core.Transform=core.Transform(), 
                 mask: int=0xFF,
                 name: str=""):
        self.name = name
        self.mask = mask
        self.to_world = spy.math.transpose(to_world.scale(spy.float3(scale[0], 1.0, scale[1])))
        self.bsdf = bsdf
        self.film = 0
        self.emission = emission
        self.two_sided = two_sided

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.bsdf = self.bsdf
        cursor.film = self.film
        self.emission.set(cursor.emission)
        cursor.two_sided = self.two_sided
        self.to_world_tensor = core.upload_transform(program, cursor, "to_world", self.to_world_tensor, self.to_world)
        bounds = self.local_bounds()
        cursor.aabb.min, cursor.aabb.max = bounds.min, bounds.max

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

    def local_bounds(self):
        return AABB(spy.float3(-0.5, 0.0, -0.5), spy.float3(0.5, 0.0, 0.5))

class Sphere(Shape):

    def __init__(self, 
                 bsdf: int, 
                 radius: float=0.5, 
                 emission: core.Texture[spy.float3]=core.Texture(spy.float3(0.0)), 
                 two_sided: bool=False,
                 to_world: core.Transform=core.Transform(), 
                 mask: int=0xFF,
                 name: str=""):
        self.name = name
        self.mask = mask
        self.to_world = spy.math.transpose(to_world.scale(spy.float3(2 * radius)))
        self.bsdf = bsdf
        self.film = 0
        self.emission = emission
        self.two_sided = two_sided

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.bsdf = self.bsdf
        self.emission.set(cursor.emission)
        cursor.two_sided = self.two_sided
        cursor.film = self.film
        self.to_world_tensor = core.upload_transform(program, cursor, "to_world", self.to_world_tensor, self.to_world)
        bounds = self.local_bounds()
        cursor.aabb.min, cursor.aabb.max = bounds.min, bounds.max

    def local_bounds(self):
        return AABB(spy.float3(-0.5), spy.float3(0.5))

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

class Mesh(Shape):

    def __init__(self, 
                 bsdf: int, 
                 vertices: npt.NDArray[np.float32], *, 
                 indices: npt.NDArray[np.uint32]=np.array([], dtype=np.uint32),
                 normals: npt.NDArray[np.uint32]=np.array([], dtype=np.uint32),
                 texcoords: npt.NDArray[np.uint32]=np.array([], dtype=np.uint32),
                 colors: npt.NDArray[np.float32]=np.array([], dtype=np.float32),
                 emission: core.Texture[spy.float3]=core.Texture(spy.float3(0.0)), 
                 two_sided: bool=False,
                 to_world: core.Transform=core.Transform(), 
                 mask: int=0xFF,
                 name: str=""):
        assert len(vertices), "Mesh needs at least one vertex"
        self.name = name
        self.mask = mask
        self.to_world = spy.math.transpose(to_world)
        self.bsdf = bsdf
        self.film = 0
        self.vertices = vertices
        self.indices = indices
        self.normals = normals
        self.texcoords = texcoords
        self.colors = colors
        self.vertex_count = len(vertices)//3
        self.emission = emission
        self.two_sided = two_sided
        self.index_count = len(indices)

        verts = vertices.reshape(-1, 3)
        self.aabb_min = spy.float3(*verts.min(axis=0))
        self.aabb_max = spy.float3(*verts.max(axis=0))

        primitive_count = self.index_count // 3 if self.index_count > 0 else self.vertex_count // 3
        triangles = (self.indices[:primitive_count * 3] if self.index_count > 0
                     else np.arange(primitive_count * 3)).astype(np.int64).reshape(-1, 3)
        v0, v1, v2 = verts[triangles[:, 0]], verts[triangles[:, 1]], verts[triangles[:, 2]]
        area = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1) * 0.5
        self.barycentric_areas = np.bincount(triangles.reshape(-1), weights=np.repeat(area / 3.0, 3),
                                             minlength=self.vertex_count).astype(np.float32)

        # Build neighbor adjacency: for each triangle, find the neighboring triangle
        # sharing each edge. neighbors[i] = (n01, n12, n20) where:
        #   n01 = triangle sharing edge (v0, v1), or -1
        #   n12 = triangle sharing edge (v1, v2), or -1
        #   n20 = triangle sharing edge (v2, v0), or -1
        # On an edge shared by more triangles, the first one (in triangle, edge order) links
        # to the last and every later one links to the first.
        a, b = triangles, np.roll(triangles, -1, axis=1)
        low, high = np.minimum(a, b).reshape(-1), np.maximum(a, b).reshape(-1)
        half_edges = np.arange(len(low))  # triangle * 3 + edge
        order = np.lexsort((half_edges, high, low))
        starts = np.ones(len(order), dtype=bool)
        starts[1:] = (low[order][1:] != low[order][:-1]) | (high[order][1:] != high[order][:-1])
        group_starts = np.flatnonzero(starts)
        group_ends = np.append(group_starts[1:], len(order))
        first, last = order[group_starts], order[group_ends - 1]
        neighbors = np.full(len(low), -1, dtype=np.int32)
        later = ~starts
        neighbors[order[later]] = first[np.cumsum(starts) - 1][later] // 3
        shared = group_ends - group_starts >= 2
        neighbors[first[shared]] = last[shared] // 3
        self.neighbors = neighbors

        # GPU vertex positions; attach gradients with spy's own API when needed:
        #   mesh.positions = mesh.positions.with_grads(zero=True)
        self.positions: spy.Tensor | None = None
        self.ibuffer: spy.Tensor | None = None
        self.nbuffer: spy.Tensor | None = None
        self.tcbuffer: spy.Tensor | None = None
        self.babuffer: spy.Tensor | None = None
        self.neighbuffer: spy.Tensor | None = None

    def subdivide(self, levels: int = 1, catmull_clark: bool = True):
        """
        Subdivides the mesh. 
        If catmull_clark=True, implements Loop Subdivision (Catmull-Clark equivalent for triangles).
        If catmull_clark=False, implements simple linear subdivision (adds geometry without smoothing).
        """

        if levels <= 0:
            return

        for level in range(levels):
            # 1. Reshape current vertices and ensure mesh is indexed
            V = self.vertices.reshape(-1, 3)
            if self.index_count > 0:
                T = self.indices.reshape(-1, 3)
            else:
                T = np.arange(self.vertex_count, dtype=np.uint32).reshape(-1, 3)
                
            num_v = V.shape[0]
            num_t = T.shape[0]
            
            edge_to_new_v = {}
            new_vertices = []
            
            # Adjacency tracking for original vertex updates
            adj = [set() for _ in range(num_v)]
            boundary_edges = [[] for _ in range(num_v)]
            
            # 2. Compute new edge vertices and build adjacency lists
            for i in range(num_t):
                for e in range(3):
                    vA = int(T[i, e])
                    vB = int(T[i, (e + 1) % 3])
                    vC = int(T[i, (e + 2) % 3])
                    
                    adj[vA].add(vB)
                    adj[vB].add(vA)
                    
                    key = (min(vA, vB), max(vA, vB))
                    if key not in edge_to_new_v:
                        neighbor_tri = self.neighbors[i * 3 + e]
                        
                        if catmull_clark and neighbor_tri != -1:
                            # Smoothed interior edge rule
                            nT = T[neighbor_tri]
                            vD = int([v for v in nT if v != vA and v != vB][0])
                            new_v = 0.375 * (V[vA] + V[vB]) + 0.125 * (V[vC] + V[vD])
                        else:
                            # Linear midpoint rule (used for boundaries, or if catmull_clark=False)
                            new_v = 0.5 * (V[vA] + V[vB])
                            
                        if neighbor_tri == -1:
                            boundary_edges[vA].append(vB)
                            boundary_edges[vB].append(vA)
                            
                        edge_to_new_v[key] = num_v + len(new_vertices)
                        new_vertices.append(new_v)
                        
            # 3. Compute smoothed positions for original vertices
            updated_V = np.zeros_like(V)
            for v in range(num_v):
                if not catmull_clark:
                    # Keep original positions for simple linear subdivision
                    updated_V[v] = V[v]
                elif len(boundary_edges[v]) >= 2:
                    # Boundary vertex rule
                    b1, b2 = boundary_edges[v][:2]
                    updated_V[v] = 0.75 * V[v] + 0.125 * (V[b1] + V[b2])
                else:
                    # Interior vertex rule
                    n = len(adj[v])
                    if n > 0:
                        beta = (1.0 / n) * (0.625 - (0.375 + 0.25 * np.cos(2.0 * np.pi / n))**2)
                        neighbor_sum = np.sum([V[nb] for nb in adj[v]], axis=0)
                        updated_V[v] = (1.0 - n * beta) * V[v] + beta * neighbor_sum
                    else:
                        updated_V[v] = V[v]
                        
            # Combine original updated vertices with newly generated edge vertices
            if new_vertices:
                all_V = np.vstack([updated_V, np.array(new_vertices, dtype=np.float32)])
            else:
                all_V = updated_V

            # 4. Form new triangles (1 original -> 4 new)
            new_T = []
            for i in range(num_t):
                v0, v1, v2 = int(T[i, 0]), int(T[i, 1]), int(T[i, 2])
                e01 = edge_to_new_v[(min(v0, v1), max(v0, v1))]
                e12 = edge_to_new_v[(min(v1, v2), max(v1, v2))]
                e20 = edge_to_new_v[(min(v2, v0), max(v2, v0))]
                
                new_T.extend([
                    [v0, e01, e20],
                    [v1, e12, e01],
                    [v2, e20, e12],
                    [e01, e12, e20]
                ])
                
            self.vertices = all_V.flatten()
            self.indices = np.array(new_T, dtype=np.uint32).flatten()
            self.vertex_count = len(all_V)
            self.index_count = len(self.indices)
            
            # 5. Rebuild neighbor adjacency for the new geometry
            primitive_count = self.index_count // 3
            self.neighbors = np.full((primitive_count, 3), -1, dtype=np.int32)
            edge_map = {}
            for i in range(primitive_count):
                tri_indices = (int(self.indices[i*3]), int(self.indices[i*3+1]), int(self.indices[i*3+2]))
                for e in range(3):
                    a, b = tri_indices[e], tri_indices[(e + 1) % 3]
                    key = (min(a, b), max(a, b))
                    if key in edge_map:
                        other_tri, other_edge = edge_map[key]
                        self.neighbors[i, e] = other_tri
                        self.neighbors[other_tri, other_edge] = i
                    else:
                        edge_map[key] = (i, e)
            self.neighbors = self.neighbors.flatten()

        # 6. Finalize bounds and recompute barycentric areas
        verts = self.vertices.reshape(-1, 3)
        self.aabb_min = spy.float3(*verts.min(axis=0))
        self.aabb_max = spy.float3(*verts.max(axis=0))
        
        self.barycentric_areas = np.zeros(self.vertex_count, dtype=np.float32)
        primitive_count = self.index_count // 3
        for i in range(primitive_count):
            idx0, idx1, idx2 = self.indices[i*3], self.indices[i*3+1], self.indices[i*3+2]
            v0, v1, v2 = verts[idx0], verts[idx1], verts[idx2]
            
            area = np.linalg.norm(np.cross(v1 - v0, v2 - v0)) * 0.5
            area_third = area / 3.0
            
            self.barycentric_areas[idx0] += area_third
            self.barycentric_areas[idx1] += area_third
            self.barycentric_areas[idx2] += area_third

    @staticmethod
    def from_file(bsdf: int, 
                  file: str, *, 
                  to_world: 'spy.float4x4param'=spy.float4x4().identity(),
                  mask: int=0xFF,
                  flip_normals: bool=False,
                  name: str=""):
        import trimesh
        mesh = trimesh.load(file)
        vertices = mesh.vertices.astype(np.float32).flatten()
        faces = mesh.faces[:, ::-1] if flip_normals else mesh.faces  # winding sets the geometric normal
        indices = faces.astype(np.uint32).flatten()
        normals = (-1.0 if flip_normals else 1.0) * mesh.vertex_normals.astype(np.float32).flatten()
        if hasattr(mesh.visual, 'uv'):
            texcoords = mesh.visual.uv.astype(np.float32).flatten()
        else:
            texcoords = np.zeros(0, dtype=np.float32)
        if hasattr(mesh.visual, 'vertex_colors'):
            # Convert 0-255 uint8 to 0.0-1.0 float32
            # We take [:3] if you only want RGB, or leave as is for RGBA
            colors = (mesh.visual.vertex_colors / 255.0).astype(np.float32).flatten()
        else:
            colors = np.ones(len(mesh.vertices) * 3, dtype=np.float32)
        return Mesh(name=name, bsdf=bsdf, vertices=vertices, indices=indices, normals=normals, texcoords=texcoords, to_world=to_world, mask=mask)

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.bsdf = self.bsdf
        cursor.film = self.film
        self.to_world_tensor = core.upload_transform(program, cursor, "to_world", self.to_world_tensor, self.to_world)
        self.emission.set(cursor.emission)
        cursor.two_sided = self.two_sided
        # cursor.colors = 0
        self.positions = core.upload_tensor(program, cursor, "positions", self.positions, self.vertices.reshape(-1, 3), "float3")
        self.ibuffer = core.upload_tensor(program, cursor, "indices", self.ibuffer, self.indices.reshape(-1, 3), "uint3")
        self.nbuffer = core.upload_tensor(program, cursor, "normals", self.nbuffer, self.normals.reshape(-1, 3), "float3")
        self.tcbuffer = core.upload_tensor(program, cursor, "texcoords_0", self.tcbuffer, self.texcoords.reshape(-1, 2), "float2")
        self.babuffer = core.upload_tensor(program, cursor, "barycentric_areas", self.babuffer, self.barycentric_areas.reshape(-1, 1), "float")
        self.neighbuffer = core.upload_tensor(program, cursor, "neighbors", self.neighbuffer, self.neighbors.reshape(-1, 3), "int3")

        if len(self.colors):
            self.cbuffer = core.create_or_resize_buffer(program.device, self.cbuffer, self.colors, "Mesh.color_buffer")
            cursor.colors = self.cbuffer.device_address

        cursor.aabb.min = self.aabb_min
        cursor.aabb.max = self.aabb_max

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

    def local_bounds(self):
        return AABB(self.aabb_min, self.aabb_max)

class Instance(Shape):
    """Another placement of `shape`: shares its geometry buffers and BLAS, with its own
    bsdf, emission, sidedness, transform and mask (defaulting to the shape's)."""

    def __init__(self,
                 shape: Shape,
                 bsdf: int | None=None,
                 emission: core.Texture[spy.float3] | None=None,
                 two_sided: bool | None=None,
                 to_world: core.Transform | None=None,
                 mask: int | None=None,
                 name: str=""):
        self.shape = shape
        self.bsdf = shape.bsdf if bsdf is None else bsdf
        self.emission = shape.emission if emission is None else emission
        self.two_sided = shape.two_sided if two_sided is None else two_sided
        self.to_world = shape.to_world if to_world is None else spy.math.transpose(to_world)
        self.mask = shape.mask if mask is None else mask
        self.name = name

    blas = property(lambda self: self.shape.blas)  # type: ignore[assignment]
    implementation_type_name = property(lambda self: self.shape.implementation_type_name)  # type: ignore[override]

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        self.shape.write(program, cursor)
        cursor.bsdf = self.bsdf
        self.emission.set(cursor.emission)
        cursor.two_sided = self.two_sided
        self.to_world_tensor = core.upload_transform(program, cursor, "to_world", self.to_world_tensor, self.to_world)

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

    def local_bounds(self):
        return self.shape.local_bounds()

class AccelerationStructure:
    def __init__(self, device: spy.Device):
        super().__init__()
        self.device = device
        self._blas_in_use: dict[int, spy.AccelerationStructure] = {}  # BLASes of the last TLAS build, by id
        self._retired_blas: list[spy.AccelerationStructure] = []  # of removed shapes, see update_tlas

        # build general blas 
        aux_data = np.array([-0.5, -0.5, -0.5, 0.5, 0.5, 0.5,
                            -0.5, 0.0, -0.5, 0.5, 0.0, 0.5,
                            -0.5, 0.0, -0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5,
                            0.5, 0.0, 0.5, 0.5, 0.0, -0.5, -0.5, 0.0, 0.5], dtype=np.float32)

        self.aux_buffer = device.create_buffer(
            usage=spy.BufferUsage.shader_resource,
            label="aux_buffer",
            data=aux_data,
        )

        blas_input = spy.AccelerationStructureBuildInputProceduralPrimitives({
            "aabb_buffers": [self.aux_buffer],
            "aabb_stride": 24,
            "primitive_count": 1,
            "flags": spy.AccelerationStructureGeometryFlags.opaque | spy.AccelerationStructureGeometryFlags.no_duplicate_any_hit_invocation,
        })

        blas_build_desc = spy.AccelerationStructureBuildDesc({
            "inputs": [blas_input],
        })

        blas_sizes = device.get_acceleration_structure_sizes(blas_build_desc)

        blas_scratch_buffer = device.create_buffer(
            size=blas_sizes.scratch_size,
            usage=spy.BufferUsage.unordered_access,
            label="blas_scratch_buffer",
        )

        self.unit_aabb_blas = device.create_acceleration_structure(
            kind=spy.AccelerationStructureKind.bottom_level,
            size=blas_sizes.acceleration_structure_size,
            label="blas_aabb",
        )
        command_encoder = device.create_command_encoder()
        command_encoder.build_acceleration_structure(
            desc=blas_build_desc, dst=self.unit_aabb_blas, src=None, scratch_buffer=blas_scratch_buffer
        )
        device.wait_for_submit(device.submit_command_buffer(command_encoder.finish()))

        # rect
        blas_input =  spy.AccelerationStructureBuildInputTriangles({
                "vertex_buffers": [{
                        "buffer": self.aux_buffer,
                        "offset": 2 * 24,
                    }],
                "vertex_format": spy.Format.rgb32_float,
                "vertex_count": 6,
                "vertex_stride": 12,
                "flags": spy.AccelerationStructureGeometryFlags.opaque | spy.AccelerationStructureGeometryFlags.no_duplicate_any_hit_invocation,
            })

        blas_build_desc = spy.AccelerationStructureBuildDesc({
            "inputs": [blas_input],
        })

        blas_sizes = device.get_acceleration_structure_sizes(blas_build_desc)

        blas_scratch_buffer = device.create_buffer(
            size=blas_sizes.scratch_size,
            usage=spy.BufferUsage.unordered_access,
            label="blas_scratch_buffer",
        )

        self.unit_rect_blas = device.create_acceleration_structure(
            kind=spy.AccelerationStructureKind.bottom_level,
            size=blas_sizes.acceleration_structure_size,
            label="blas_rect",
        )

        command_encoder = device.create_command_encoder()
        command_encoder.build_acceleration_structure(
            desc=blas_build_desc, dst=self.unit_rect_blas, src=None, scratch_buffer=blas_scratch_buffer
        )
        device.wait_for_submit(device.submit_command_buffer(command_encoder.finish()))

    def update_blas(self, shapes: list[Shape]):
        for i in range(len(shapes)):
            shape = shapes[i]
            if isinstance(shape, emitters.Area):
                shape = shape.shape
            if isinstance(shape, Instance):
                shape = shape.shape
            if not isinstance(shape, Mesh):
                continue
            
            blas_input_triangles = spy.AccelerationStructureBuildInputTriangles({
                "vertex_buffers": [shape.positions.storage],
                "vertex_format": spy.Format.rgb32_float,
                "vertex_count": shape.vertex_count,
                "vertex_stride": shape.vertices.itemsize * 3,
                "index_buffer": shape.ibuffer.storage if shape.ibuffer is not None else {},
                "index_format": spy.IndexFormat.uint32,
                "index_count": shape.index_count,
                "flags": spy.AccelerationStructureGeometryFlags.opaque | spy.AccelerationStructureGeometryFlags.no_duplicate_any_hit_invocation,
            })
            blas_build_desc = spy.AccelerationStructureBuildDesc({
                "inputs": [blas_input_triangles],
            })

            blas_sizes = self.device.get_acceleration_structure_sizes(blas_build_desc)

            blas_scratch_buffer = self.device.create_buffer(
                size=blas_sizes.scratch_size,
                usage=spy.BufferUsage.unordered_access,
                label="blas_scratch_buffer",
            )

            shape.blas = self.device.create_acceleration_structure(
                kind=spy.AccelerationStructureKind.bottom_level,
                size=blas_sizes.acceleration_structure_size,
                label="blas",
            )

            command_encoder = self.device.create_command_encoder()
            command_encoder.build_acceleration_structure(
                desc=blas_build_desc, dst=shape.blas, src=None, scratch_buffer=blas_scratch_buffer
            )
            self.device.wait_for_submit(self.device.submit_command_buffer(command_encoder.finish()))
            self.device.wait_for_idle()

    def update_tlas(self, shapes: list[Shape]):
        # slang-rhi's Metal backend nulls a freed acceleration structure in the list every TLAS build
        # hands to Metal, and the next build aborts. Keep the BLASes of removed or rebuilt shapes alive.
        in_use = {id(s.blas): s.blas for s in shapes if s.blas is not None}
        self._retired_blas += [b for key, b in self._blas_in_use.items() if key not in in_use]
        self._blas_in_use = in_use

        instance_list = self.device.create_acceleration_structure_instance_list(len(shapes))
        for i, shape in enumerate(shapes):
            geometry = shape
            if isinstance(geometry, Instance):
                geometry = geometry.shape
            if isinstance(geometry, Sphere):
                blas = self.unit_aabb_blas
                hit_index = 2
            elif isinstance(geometry, Rectangle):
                blas = self.unit_rect_blas
                hit_index = 1
            else:
                blas = geometry.blas
                hit_index = 0
            assert blas is not None, f"shape '{geometry.name}' has no BLAS, run update_blas first"

            instance_list.write(i, {
                "transform": spy.float3x4(spy.math.transpose(shape.to_world)),
                "instance_id": i,
                "instance_mask": shape.mask,
                "instance_contribution_to_hit_group_index": hit_index,
                "flags": spy.AccelerationStructureInstanceFlags.none,
                "acceleration_structure": blas.handle,
            })

        tlas_build_desc = spy.AccelerationStructureBuildDesc({
            "inputs": [instance_list.build_input_instances()],
        })

        tlas_sizes = self.device.get_acceleration_structure_sizes(tlas_build_desc)

        tlas_scratch_buffer = self.device.create_buffer(
            size=tlas_sizes.scratch_size,
            usage=spy.BufferUsage.unordered_access,
            label="tlas_scratch_buffer",
        )

        tlas = self.device.create_acceleration_structure(
            kind=spy.AccelerationStructureKind.top_level,
            size=tlas_sizes.acceleration_structure_size,
            label="tlas",
        )

        command_encoder = self.device.create_command_encoder()
        command_encoder.build_acceleration_structure(
            desc=tlas_build_desc, dst=tlas, src=None, scratch_buffer=tlas_scratch_buffer
        )
        self.device.wait_for_submit(self.device.submit_command_buffer(command_encoder.finish()))
        self.device.wait_for_idle()
        self.tlas = tlas

core.register_plugin(Rectangle, "shapes::Rectangle<float>")
core.register_plugin(Sphere, "shapes::Sphere<float>")
core.register_plugin(Mesh, "shapes::Mesh<float>")
