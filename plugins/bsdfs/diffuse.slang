implementing tamashii;

namespace bsdfs {
    public struct Diffuse<Real : floating_point> : IBsdf<Real>, IDifferentiable {
        public Texture<Spectrum<Real>> reflectance;

        public __init(Texture<Spectrum<Real>> reflectance) {
            this.reflectance = reflectance;
        }

        [Differentiable]
        public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si) {
            return reflectance.sample(si.sp.uv);
        }

        [Differentiable]
        public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff v3<Real> uvw) {
            BsdfSample<Real> sample;
            sample.wo = warp::square_to_cosine_hemisphere(uvw.xy);
            sample.pdf = warp::square_to_cosine_hemisphere_pdf(sample.wo);
            sample.wo_pdf = sample.pdf;
            sample.delta = false;
            sample.weight = reflectance.sample(si.sp.uv);
            return sample;
        }

        [Differentiable]
        public Spectrum<Real> eval(SurfaceInteraction<Real> si, v3<Real> wo) {
            return reflectance.sample(si.sp.uv) * constants<Real>::inv_pi * max(Real(0), wo.z);
        }

        [Differentiable]
        public Real pdf(SurfaceInteraction<Real> si, v3<Real> wo) {
            return max(warp::square_to_cosine_hemisphere_pdf(wo), Real(0)); // 0 below, as eval
        }
    };
}