implementing tamashii;

namespace bsdfs {
    // An index-matched boundary: light passes straight through. Bounds media (shape interior/exterior)
    public struct Null<Real : floating_point> : IBsdf<Real>, IDifferentiable {
        uint _pad; // an empty struct's dyn slot has no data field: its id would not upload

        public __init() { _pad = 0; }

        [Differentiable]
        public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si) {
            return Spectrum<Real>(Real(0));
        }

        [Differentiable]
        public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff v3<Real> uvw) {
            BsdfSample<Real> sample;
            sample.wo = -si.wi;
            sample.wo_pdf = Real(1);
            sample.weight = Spectrum<Real>(Real(1));
            sample.pdf = Real(1);
            sample.delta = true;
            return sample;
        }

        [Differentiable]
        public Spectrum<Real> eval(SurfaceInteraction<Real> si, v3<Real> wo) {
            return Spectrum<Real>(Real(0));
        }

        [Differentiable]
        public Real pdf(SurfaceInteraction<Real> si, v3<Real> wo) {
            return Real(0);
        }
    };

    // Light passes the surface without scattering
    public bool is_null<Real : floating_point>(IBsdf<Real>* bsdf) {
        IBsdf<Real> value = *bsdf;
        return value is Null<Real>;
    }
}
