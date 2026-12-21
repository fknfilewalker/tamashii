implementing tamashii;

namespace media {
    // Constant density, Henyey-Greenstein phase function
    public struct Homogeneous<Real : floating_point> : IMedium<Real>, IDifferentiable {
        public Spectrum<Real> sigma_t; // extinction, per scene unit
        public Spectrum<Real> albedo;  // scattering / extinction
        public Real g;                 // asymmetry: 0 isotropic, > 0 forward

        public __init(Spectrum<Real> sigma_t, Spectrum<Real> albedo, Real g = Real(0)) {
            this.sigma_t = sigma_t;
            this.albedo = albedo;
            this.g = g;
        }

        [Differentiable]
        public Spectrum<Real> transmittance(Ray<Real> ray, Real t) {
            return exp(-sigma_t * t);
        }

        // Sampled with detached parameters: derivatives come from the weight
        [Differentiable]
        public MediumSample<Real> sample_distance(Ray<Real> ray, Real t_max, no_diff uint channel, no_diff Real u) {
            let sigma = detach(sigma_t[channel]);
            MediumSample<Real> ms;
            ms.t = sigma > Real(0) ? -log(Real(1) - u) / sigma : t_max;
            ms.scattered = ms.t < t_max;
            if (!ms.scattered) ms.t = t_max;
            let tr = transmittance(ray, ms.t);
            let f = ms.scattered ? sigma_t * tr : tr;
            ms.pdf = detach(f);
            ms.weight = ms.scattered ? albedo * f : f;
            return ms;
        }

        [Differentiable]
        static Real hg(Real g, Real cos_theta) {
            let denom = Real(1) + g * g - Real(2) * g * cos_theta;
            return constants<Real>::inv_four_pi * (Real(1) - g * g) / (denom * sqrt(denom));
        }

        [Differentiable]
        public Real eval_phase(v3<Real> wi, v3<Real> wo) {
            return hg(g, dot(-wi, wo)); // cosine between the propagation directions
        }

        [Differentiable]
        public PhaseSample<Real> sample_phase(v3<Real> wi, no_diff v2<Real> u) {
            let gd = detach(g);
            var cos_theta = Real(1) - Real(2) * u.x;
            if (abs(gd) >= Real(1e-3)) {
                let s = (Real(1) - gd * gd) / (Real(1) - gd + Real(2) * gd * u.x);
                cos_theta = (Real(1) + gd * gd - s * s) / (Real(2) * gd);
            }
            cos_theta = clamp(cos_theta, Real(-1), Real(1));
            let sin_theta = safe_sqrt(Real(1) - cos_theta * cos_theta);
            let phi = constants<Real>::two_pi * u.y;
            PhaseSample<Real> ps;
            ps.wo = Frame<Real>(-wi).to_world(v3<Real>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
            ps.pdf = hg(gd, cos_theta);
            ps.weight = hg(g, cos_theta) / ps.pdf;
            return ps;
        }
    };
}
