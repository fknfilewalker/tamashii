from enum import IntEnum
from tamashii._spy import spy
import tamashii.core as core

class MIS(IntEnum):
    Equal = 0
    Balanced = 1
    Power = 2


class Integrator(core.Interface):
    INTERFACE = "IIntegrator"


class Path(Integrator):

    def __init__(self,
                 max_depth: int = 0, rr_depth: int = 3, emitter_samples: bool = True, mis: MIS = MIS.Equal,
                 hide_emitters: bool = False, hide_backfaces: bool = False, name: str=""):
        self.name = name
        self.max_depth = max_depth
        self.rr_depth = rr_depth
        self.emitter_samples = emitter_samples
        self.mis = mis
        self.hide_emitters = hide_emitters
        self.hide_backfaces = hide_backfaces

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.max_depth = self.max_depth
        cursor.rr_depth = self.rr_depth
        cursor.emitter_samples = self.emitter_samples
        cursor.mis = int(self.mis)
        cursor.hide_emitters = self.hide_emitters
        cursor.hide_backfaces = self.hide_backfaces

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass


class VolPath(Path):
    """Path with participating media."""


class Ptracer(Integrator):

    def __init__(self, max_depth: int = 0, rr_depth: int = 3, hide_emitters: bool = False, hide_backfaces: bool = False, name: str=""):
        self.name = name
        self.max_depth = max_depth
        self.rr_depth = rr_depth
        self.hide_emitters = hide_emitters
        self.hide_backfaces = hide_backfaces

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.max_depth = self.max_depth
        cursor.rr_depth = self.rr_depth
        cursor.hide_emitters = self.hide_emitters
        cursor.hide_backfaces = self.hide_backfaces

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass


class VolPtracer(Ptracer):
    """Ptracer with participating media."""


class AOV(Integrator):
    class Mode(IntEnum):
        Albedo = 0
        Depth = 1
        TextureCoordinates = 2
        GeometricNormal = 3
        ShadingNormal = 4
        Emittance = 5
        Film = 6
        Primitives = 7

    def __init__(self, mode: Mode = Mode.Albedo, name: str=""):
        self.name = name
        self.mode = mode

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.mode = int(self.mode)

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass


core.register_plugin(Path, "integrators::Path")
core.register_plugin(VolPath, "integrators::VolPath")
core.register_plugin(Ptracer, "integrators::Ptracer")
core.register_plugin(VolPtracer, "integrators::VolPtracer")
core.register_plugin(AOV, "integrators::AOV")
