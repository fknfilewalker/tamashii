"""Falcor scene scripts (.pyscene): an FBX import with material changes and an environment map."""
import builtins
import pathlib
import warnings
import numpy as np
from tamashii._spy import spy
import tamashii.core as core
import tamashii.emitters as emitters
from tamashii.loaders import fbx
from tamashii.scene import Scene


def load(program: spy.ShaderProgram, file: pathlib.Path, max_texture_size: int = 0) -> Scene:
    """A Falcor scene script. It runs against a stand-in for Falcor's scene builder, with a few
    builtins and no imports, which records the imported scene, the environment map and the
    material changes."""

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
    return fbx.load(program, path, max_texture_size, doc=builder.documents[path], overrides=overrides, extra_emitters=extra)
