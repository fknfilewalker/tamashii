"""Participating media: shapes bound them (interior, exterior), a sensor sits in one (medium).
integrators.Path renders them; a bsdfs.Null boundary does not scatter."""
from tamashii._spy import spy
import tamashii.core as core


class Medium(core.Interface):
    INTERFACE = "IMedium<float>"


class Homogeneous(Medium):

    def __init__(self,
                 sigma_t: 'spy.float3param | float' = 1.0,
                 albedo: 'spy.float3param | float' = 0.8,
                 g: float = 0.0,
                 scale: float = 1.0,
                 name: str = ""):
        """sigma_t: extinction per scene unit, times scale. albedo: scattering / extinction.
        g: Henyey-Greenstein asymmetry, 0 isotropic, > 0 forward."""
        self.name = name
        self.sigma_t = spy.float3(sigma_t)
        self.albedo = spy.float3(albedo)
        self.g = g
        self.scale = scale

    def write(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor | spy.ShaderCursor):
        cursor.sigma_t = self.sigma_t * self.scale
        cursor.albedo = self.albedo
        cursor.g = self.g

    def read(self, program: spy.ShaderProgram, cursor: spy.BufferElementCursor):
        pass


core.register_plugin(Homogeneous, "media::Homogeneous<float>")
