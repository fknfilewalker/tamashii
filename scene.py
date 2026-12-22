import pathlib
from tamashii._spy import spy
import numpy as np
import tamashii.shapes as shapes
import tamashii.bsdfs as bsdfs
import tamashii.emitters as emitters
import tamashii.core as core
import tamashii.sensors as sensors
import tamashii.films as films
import tamashii.integrators as integrators
import tamashii.media as media

class Scene():
    def __init__(self, program: spy.ShaderProgram):
        self.program = program
        self.sensors: core.ResourceBuffer[sensors.Sensor]
        self.bsdfs: core.ResourceBuffer[bsdfs.Bsdf]
        self.shapes: core.ResourceBuffer[shapes.Shape]
        self.emitters: core.ResourceBuffer[emitters.Emitter]
        self.media: core.ResourceBuffer[media.Medium]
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
        """Loads Mitsuba XML, FBX (binary or ASCII), Falcor .pyscene or glTF, by the loader of the file's
        ending in tamashii.loaders.LOADERS. Textures larger than max_texture_size are downscaled (0: no limit)."""
        from tamashii.loaders import LOADERS  # not at the top: the loaders import Scene
        file = pathlib.Path(file)
        if (load := LOADERS.get(file.suffix.lower())) is None:
            raise ValueError(f"{file.name}: unsupported scene file, expected {', '.join(LOADERS)}")
        return load(program, file, max_texture_size)

    @staticmethod
    def assemble(program: spy.ShaderProgram, bsdf_list: list[bsdfs.Bsdf], shape_list: list[shapes.Shape],
                 emitter_list: list[emitters.Emitter], sensor_list: list[sensors.Sensor],
                 medium_list: list[media.Medium] | None = None) -> "Scene":
        """Uploads a loaded scene. Shapes name their bsdf, area emitters their shape, by list index;
        shapes their interior and exterior, sensors their medium, by index into medium_list (or None)."""
        _media = core.ResourceBuffer[media.Medium](program, medium_list or [])
        _media.upload()
        address = lambda index: None if index is None else _media.address_of(index)
        _bsdfs = core.ResourceBuffer[bsdfs.Bsdf](program, bsdf_list)
        _bsdfs.upload()
        for shape in shape_list:
            shape.bsdf = _bsdfs.address_of(shape.bsdf)
            shape.interior, shape.exterior = address(shape.interior), address(shape.exterior)
        for sensor in sensor_list:
            sensor.medium = address(sensor.medium)
        _shapes = core.ResourceBuffer[shapes.Shape](program, shape_list)
        _shapes.upload()
        for emitter in emitter_list:
            if isinstance(emitter, emitters.Area):
                emitter.shape = _shapes.address_of(emitter.shape)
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
        _scene.media = _media
        _scene.acceleration_structure = _acceleration_structure
        return _scene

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
