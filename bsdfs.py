from tamashii._spy import spy
import tamashii.core as core

class Bsdf(core.Interface):
    INTERFACE = "IBsdf<float>"

class Ior:
    """Real indices of refraction of dielectrics. The attributes are the table: get() looks names up
    with spaces as underscores ("flint glass" -> Ior.flint_glass).
    https://en.wikipedia.org/wiki/Refractive_index#Typical_values where Mitsuba has no value."""
    vacuum = 1.0
    air = 1.000277
    helium = 1.000036
    hydrogen = 1.000132
    water = 1.3330
    water_ice = 1.31
    ice = water_ice
    ethanol = 1.361
    acetone = 1.36
    fused_quartz = 1.458
    pyrex = 1.470
    acrylic_glass = 1.49
    polypropylene = 1.49
    bk7 = 1.5046
    glass = 1.52
    sodium_chloride = 1.544
    amber = 1.55
    pet = 1.5750
    flint_glass = 1.69
    sapphire = 1.77
    diamond = 2.419

    @classmethod
    def get(cls, value: str | float) -> float:
        """An index of refraction given as a number or by name."""
        if not isinstance(value, str):
            return float(value)
        ior = getattr(cls, value.lower().replace(" ", "_"), None)
        if not isinstance(ior, float):
            raise KeyError(f"unknown index of refraction '{value}'")
        return ior

    @staticmethod
    def f0(eta_i: float, eta_t: float) -> float:
        """Reflectance of a dielectric interface at normal incidence."""
        return ((eta_t - eta_i) / (eta_t + eta_i)) ** 2

class ComplexIor:
    """Complex indices of refraction (eta, k) of conductors in RGB, by their Mitsuba names. The
    attributes are the table, get() looks names up."""
    Ag = (spy.float3(0.155265, 0.116723, 0.138342), spy.float3(4.82835, 3.12225, 2.14696))
    Al = (spy.float3(1.65746, 0.880369, 0.521229), spy.float3(9.22387, 6.26952, 4.837))
    Au = (spy.float3(0.143119, 0.374957, 1.44248), spy.float3(3.98316, 2.38572, 1.60322))
    Cr = (spy.float3(4.36968, 2.9167, 1.6547), spy.float3(5.20643, 4.23136, 3.75495))
    Cu = (spy.float3(0.200438, 0.924033, 1.10221), spy.float3(3.91295, 2.45285, 2.14219))

    @classmethod
    def get(cls, name: str) -> tuple[spy.float3, spy.float3]:
        """(eta, k) of a named conductor."""
        ior = getattr(cls, name, None)
        if not isinstance(ior, tuple):
            raise KeyError(f"unknown conductor '{name}'")
        return ior

    @staticmethod
    def f0(eta: spy.float3, k: spy.float3) -> spy.float3:
        """Reflectance at normal incidence, ((eta - 1)^2 + k^2) / ((eta + 1)^2 + k^2)."""
        return ((eta - 1) * (eta - 1) + k * k) / ((eta + 1) * (eta + 1) + k * k)

class Diffuse(Bsdf):

    def __init__(self,
                 reflectance: core.Texture[spy.float3]=core.Texture(spy.float3(0.5)),
                 name: str=""):
        self.name = name
        self.reflectance = reflectance

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        self.reflectance.set(cursor.reflectance)

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

class Plastic(Bsdf):

    def __init__(self,
                 reflectance: core.Texture[spy.float3]=core.Texture(spy.float3(0.5)),
                 roughness: core.Texture[float]=core.Texture(0.5),
                 eta_i: core.Texture[float]=core.Texture(Ior.air),
                 eta_t: core.Texture[float]=core.Texture(Ior.glass),
                 layered: bool=False,
                 nonlinear: bool=False,
                 name: str=""):
        """layered: reflectance is the albedo of a diffuse substrate under the coating, else the visible
        diffuse colour. nonlinear: internal reflections shift the substrate's colour."""
        self.name = name
        self.reflectance = reflectance
        self.roughness = roughness
        self.eta_i = eta_i
        self.eta_t = eta_t
        self.layered = layered
        self.nonlinear = nonlinear

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        self.reflectance.set(cursor.reflectance)
        self.roughness.set(cursor.roughness)
        self.eta_i.set(cursor.eta_i)
        self.eta_t.set(cursor.eta_t)
        cursor.layered = self.layered
        cursor.nonlinear = self.nonlinear

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

class Dielectric(Bsdf):

    def __init__(self,
                 reflectance: core.Texture[spy.float3]=core.Texture(spy.float3(0.5)),
                 roughness: core.Texture[float]=core.Texture(0.5),
                 eta_i: core.Texture[float]=core.Texture(Ior.air),
                 eta_t: core.Texture[float]=core.Texture(Ior.glass),
                 name: str=""):
        self.name = name
        self.reflectance = reflectance
        self.roughness = roughness
        self.eta_i = eta_i
        self.eta_t = eta_t

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        self.reflectance.set(cursor.reflectance)
        self.roughness.set(cursor.roughness)
        self.eta_i.set(cursor.eta_i)
        self.eta_t.set(cursor.eta_t)

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

class Conductor(Bsdf):

    def __init__(self,
                 reflectance: core.Texture[spy.float3]=core.Texture(spy.float3(0.5)),
                 roughness: core.Texture[float]=core.Texture(0.5),
                 eta: core.Texture[spy.float3]=core.Texture(ComplexIor.Al[0]),
                 k: core.Texture[spy.float3]=core.Texture(ComplexIor.Al[1]),
                 name: str=""):
        self.name = name
        self.reflectance = reflectance
        self.roughness = roughness
        self.eta = eta
        self.k = k

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        self.reflectance.set(cursor.reflectance)
        self.roughness.set(cursor.roughness)
        self.eta.set(cursor.eta)
        self.k.set(cursor.k)

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

class Null(Bsdf):
    """An index-matched boundary: light passes straight through. Bounds media (shape interior/exterior)."""

    def __init__(self, name: str=""):
        self.name = name

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        pass

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

class ThinDielectric(Bsdf):
    """A thin sheet such as a window pane as a single surface: light reflects or passes without being bent."""

    def __init__(self,
                 reflectance: core.Texture[spy.float3]=core.Texture(spy.float3(1.0)),
                 roughness: core.Texture[float]=core.Texture(0.0),
                 eta_i: core.Texture[float]=core.Texture(Ior.air),
                 eta_t: core.Texture[float]=core.Texture(Ior.glass),
                 name: str=""):
        self.name = name
        self.reflectance = reflectance
        self.roughness = roughness
        self.eta_i = eta_i
        self.eta_t = eta_t

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        self.reflectance.set(cursor.reflectance)
        self.roughness.set(cursor.roughness)
        self.eta_i.set(cursor.eta_i)
        self.eta_t.set(cursor.eta_t)

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass

core.register_plugin(Diffuse, "bsdfs::Diffuse<float>")
core.register_plugin(Plastic, "bsdfs::Plastic<float>")
core.register_plugin(Dielectric, "bsdfs::Dielectric<float>")
core.register_plugin(Conductor, "bsdfs::Conductor<float>")
core.register_plugin(Null, "bsdfs::Null<float>")
core.register_plugin(ThinDielectric, "bsdfs::ThinDielectric<float>")
