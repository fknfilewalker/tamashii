implementing tamashii;

namespace bsdfs {
    // A thin sheet such as a window pane: both interfaces in one surface, light reflects or passes without being bent
    public struct ThinDielectric<Real : floating_point> : IBsdf<Real>, IDifferentiable {
        public Texture<Spectrum<Real>> reflectance;
        public Texture<Real> roughness;
        public Texture<Real> eta_i; // around the sheet
        public Texture<Real> eta_t; // of the sheet

        [Differentiable]
        public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si) {
            return reflectance.sample(si.sp.uv);
        }

        // Without a change of the index nothing bends the light, rough or not.
        [Differentiable]
        bool is_rough(SurfaceInteraction<Real> si) {
            return roughness.sample(si.sp.uv) > Real(0.01) && eta_i.sample(si.sp.uv) != eta_t.sample(si.sp.uv);
        }

        // All interreflections between the interfaces: r + t^2 r (1 + r^2 + r^4 + ...) = 2r / (1 + r), with t = 1 - r
        [Differentiable]
        Real reflected(SurfaceInteraction<Real> si, Real cosTheta) {
            Real cosThetaT;
            Real _eta_i = eta_i.sample(si.sp.uv);
            Real _eta_t = eta_t.sample(si.sp.uv);
            const Real r = fresnel::dielectric(_eta_i, _eta_t, abs(cosTheta), cosThetaT);
            return Real(2) * r / (Real(1) + r);
        }

        // The transmitted lobe is a mirrored reflection with alpha * 0.83 |eta - 1|, fit to a simulated slab at normal incidence.
        [Differentiable]
        microfacet::GGX<Real> lobe(SurfaceInteraction<Real> si, bool reflection) {
            const Real rough = roughness.sample(si.sp.uv);
            const Real eta = eta_t.sample(si.sp.uv) / eta_i.sample(si.sp.uv);
            return microfacet::GGX<Real>(reflection ? rough : clamp(rough * sqrt(Real(0.83) * abs(eta - Real(1))), Real(0.01), Real(1)));
        }

        // Chance that a rough sample reflects, never 1: some microfacets may still let light through.
        [Differentiable]
        Real chance(SurfaceInteraction<Real> si) { return min(reflected(si, si.wi.z), Real(0.75)); }

        [Differentiable]
        public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff v3<Real> uvw) {
            const bool rough = is_rough(si);
            if (rough && si.wi.z <= Real(0)) return {}; // below the shading normal, as metal and plastic

            const Real r = rough ? chance(si) : reflected(si, si.wi.z);
            const bool reflection = uvw.z < r;
            v3<Real> m = v3<Real>(Real(0), Real(0), Real(1));
            if (rough) m = lobe(si, reflection).sample_vndf(si.wi, uvw.xy);
            const v3<Real> wr = reflect(-si.wi, m);
            if (wr.z * si.wi.z <= Real(0)) return {};

            BsdfSample<Real> sample;
            sample.wo = reflection ? wr : v3<Real>(wr.x, wr.y, -wr.z);
            sample.delta = !rough;
            if (rough) {
                sample.pdf = sample.wo_pdf = pdf(si, sample.wo);
                sample.weight = safe_div(eval(si, sample.wo), sample.pdf);
            } else {
                sample.wo_pdf = Real(1);
                sample.pdf = reflection ? r : Real(1) - r;
                sample.weight = reflectance.sample(si.sp.uv);
            }
            return sample;
        }

        [Differentiable]
        public Spectrum<Real> eval(SurfaceInteraction<Real> si, v3<Real> wo) {
            if (!is_rough(si) || si.wi.z <= Real(0)) return Spectrum<Real>(Real(0)); // smooth: delta directions only
            const bool reflection = wo.z >= Real(0);
            const v3<Real> wr = v3<Real>(wo.x, wo.y, abs(wo.z));
            const v3<Real> m = halfvector(si.wi, wr);
            const Real r = reflected(si, dot(si.wi, m));
            return reflectance.sample(si.sp.uv) * ((reflection ? r : Real(1) - r) * lobe(si, reflection).brdf(si.wi.z, wr.z, m) * wr.z);
        }

        [Differentiable]
        public Real pdf(SurfaceInteraction<Real> si, v3<Real> wo) {
            if (!is_rough(si) || si.wi.z <= Real(0)) return Real(0); // as eval
            const bool reflection = wo.z >= Real(0);
            const v3<Real> wr = v3<Real>(wo.x, wo.y, abs(wo.z));
            const v3<Real> m = halfvector(si.wi, wr);
            const Real p = chance(si);
            return (reflection ? p : Real(1) - p) * lobe(si, reflection).pdf_vndf(si.wi.z, dot(si.wi, m), m) * microfacet::d_pdf_h_to_wo(dot(wr, m));
        }
    };
}
