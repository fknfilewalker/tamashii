from __future__ import annotations
from abc import abstractmethod
from enum import IntFlag
from tamashii._spy import spy
import tamashii.core as core
import tamashii.topology as topology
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


class HitMask(IntFlag):
    Shapes = 0x01
    Lights = 0x02
    Sensors = 0x04


class Shape(core.Interface):
    INTERFACE = "IShape<float>"
    blas: spy.AccelerationStructure | None = None
    mask: int | None = None  # None: Lights for area lights, else Shapes
    bsdf: int
    emission: core.Texture[spy.float3]  # radiance
    two_sided: bool = False  # emits from both sides
    interior: int | None = None  # medium against the normal: index into Scene.assemble's media, then its address
    exterior: int | None = None  # medium along the normal, likewise
    film: int | None = None  # address of a film on the surface
    to_world: 'spy.float4x4'
    to_world_tensor: spy.Tensor | None = None

    def bounds(self) -> AABB:
        return self.local_bounds().transform(self.to_world)

    def is_emitter(self) -> bool:
        return spy.math.any(spy.math.gt(self.emission.factor, spy.float3(0.0)))

    def hit_mask(self) -> int:
        if self.mask is not None:
            return self.mask
        return HitMask.Lights if self.is_emitter() else HitMask.Shapes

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
                 mask: int | None=None,
                 interior: int | None=None,
                 exterior: int | None=None,
                 name: str=""):
        self.name = name
        self.mask = mask
        self.to_world = spy.math.transpose(to_world.scale(spy.float3(scale[0], 1.0, scale[1])))
        self.bsdf = bsdf
        self.interior, self.exterior = interior, exterior
        self.emission = emission
        self.two_sided = two_sided

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.bsdf = self.bsdf
        cursor.interior, cursor.exterior = self.interior, self.exterior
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
                 mask: int | None=None,
                 interior: int | None=None,
                 exterior: int | None=None,
                 name: str=""):
        self.name = name
        self.mask = mask
        self.to_world = spy.math.transpose(to_world.scale(spy.float3(2 * radius)))
        self.bsdf = bsdf
        self.interior, self.exterior = interior, exterior
        self.emission = emission
        self.two_sided = two_sided

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.bsdf = self.bsdf
        cursor.interior, cursor.exterior = self.interior, self.exterior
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
                 tangents: npt.NDArray[np.float32]=np.array([], dtype=np.float32),
                 colors: npt.NDArray[np.float32]=np.array([], dtype=np.float32),
                 emission: core.Texture[spy.float3]=core.Texture(spy.float3(0.0)), 
                 two_sided: bool=False,
                 normal_map: core.Texture[spy.float3] | None=None,
                 to_world: core.Transform=core.Transform(), 
                 mask: int | None=None,
                 interior: int | None=None,
                 exterior: int | None=None,
                 name: str=""):
        """normal_map: tangent space, stored values with +y up, needs texcoords; its factor (s, s, 1)
        scales the slope."""
        assert len(vertices), "Mesh needs at least one vertex"
        self.name = name
        self.mask = mask
        self.to_world = spy.math.transpose(to_world)
        self.bsdf = bsdf
        self.interior, self.exterior = interior, exterior
        self.vertices = vertices
        self.indices = indices
        self.normals = normals
        self.texcoords = texcoords
        self.tangents = tangents
        self.colors = colors
        self.emission = emission
        self.two_sided = two_sided
        self.normal_map = normal_map

        self._update_topology()

        # GPU vertex positions; attach gradients with spy's own API when needed:
        #   mesh.positions = mesh.positions.with_grads(zero=True)
        self.positions: spy.Tensor | None = None
        self.ibuffer: spy.Tensor | None = None
        self.nbuffer: spy.Tensor | None = None
        self.tcbuffer: spy.Tensor | None = None
        self.tbuffer: spy.Tensor | None = None
        self.babuffer: spy.Tensor | None = None
        self.neighbuffer: spy.Tensor | None = None

    def _update_topology(self):
        vertices = self.vertices.reshape(-1, 3)
        self.vertex_count, self.index_count = len(vertices), len(self.indices)
        self.aabb_min = spy.float3(*vertices.min(axis=0))
        self.aabb_max = spy.float3(*vertices.max(axis=0))
        triangles = topology.triangles(self.indices, len(vertices))
        self.barycentric_areas = topology.vertex_areas(vertices, triangles)
        self.neighbors = topology.neighbors(triangles).reshape(-1)

    def subdivide(self, levels: int = 1, smooth: bool = True):
        """Splits each triangle into four, levels times: Loop subdivision, or flat without smooth.
        Vertices a file doubles (uv seams, hard edges) are borders and stay creased."""
        vertices, triangles = self.vertices.reshape(-1, 3), topology.triangles(self.indices, self.vertex_count)
        for _ in range(levels):
            count = len(vertices)
            vertices, triangles, edges = topology.subdivide(vertices, triangles, smooth)
            for name in ("normals", "texcoords", "colors"):
                setattr(self, name, topology.split_vertices(getattr(self, name), edges, count))
            self.tangents = topology.split_corners(self.tangents, 4)
        self.vertices, self.indices = vertices.reshape(-1), triangles.astype(np.uint32).reshape(-1)
        if smooth and len(self.normals):
            self.normals = topology.vertex_normals(vertices, triangles).reshape(-1)
        self._update_topology()

    @staticmethod
    def from_file(bsdf: int, 
                  file: str, *, 
                  to_world: 'spy.float4x4param'=spy.float4x4().identity(),
                  mask: int | None=None,
                  interior: int | None=None,
                  exterior: int | None=None,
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
        return Mesh(name=name, bsdf=bsdf, vertices=vertices, indices=indices, normals=normals, texcoords=texcoords, to_world=to_world, mask=mask, interior=interior, exterior=exterior)

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.bsdf = self.bsdf
        cursor.interior, cursor.exterior = self.interior, self.exterior
        cursor.film = self.film
        self.to_world_tensor = core.upload_transform(program, cursor, "to_world", self.to_world_tensor, self.to_world)
        self.emission.set(cursor.emission)
        cursor.two_sided = self.two_sided
        if self.normal_map is not None and len(self.texcoords) and not len(self.tangents):
            self.tangents = topology.triangle_tangents(self.vertices, self.normals, self.texcoords, self.indices).reshape(-1)
        (self.normal_map or core.Texture(spy.float3(1.0))).set(cursor.normal_map)
        # cursor.colors = 0
        self.positions = core.upload_tensor(program, cursor, "positions", self.positions, self.vertices.reshape(-1, 3), "float3")
        self.ibuffer = core.upload_tensor(program, cursor, "indices", self.ibuffer, self.indices.reshape(-1, 3), "uint3")
        self.nbuffer = core.upload_tensor(program, cursor, "normals", self.nbuffer, self.normals.reshape(-1, 3), "float3")
        self.tcbuffer = core.upload_tensor(program, cursor, "texcoords_0", self.tcbuffer, self.texcoords.reshape(-1, 2), "float2")
        self.tbuffer = core.upload_tensor(program, cursor, "tangents", self.tbuffer, self.tangents.reshape(-1, 4), "float4")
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
        self.interior, self.exterior = shape.interior, shape.exterior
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
        cursor.interior, cursor.exterior = self.interior, self.exterior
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

            flags = spy.AccelerationStructureInstanceFlags.none
            if spy.math.determinant(shape.to_world) < 0:  # mirrored: front stays the side of the normal
                flags |= spy.AccelerationStructureInstanceFlags.triangle_front_counter_clockwise
            if shape.interior is not None or shape.exterior is not None:  # rays must not miss a medium's end
                flags |= spy.AccelerationStructureInstanceFlags.triangle_facing_cull_disable
            instance_list.write(i, {
                "transform": spy.float3x4(spy.math.transpose(shape.to_world)),
                "instance_id": i,
                "instance_mask": int(shape.hit_mask()),
                "instance_contribution_to_hit_group_index": hit_index,
                "flags": flags,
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
