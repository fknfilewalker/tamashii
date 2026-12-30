implementing tamashii;

namespace bsdfs {
    public struct Conductor<Real : floating_point> : IBsdf<Real>, IDifferentiable {
        public Texture<Spectrum<Real>> reflectance;
        public Texture<Real> roughness;
        public Texture<Spectrum<Real>> eta;
        public Texture<Spectrum<Real>> k;

        [Differentiable]
        public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si) {
            return reflectance.sample(si.sp.uv);
        }

        [Differentiable]
        public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff v3<Real> uvw) {
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            bool rough = mf.roughness > Real(0.01);

            if (si.wi.z <= Real(0)) return {}; // from below the shading normal
            v3<Real> m = rough ? mf.sample_vndf(si.wi, uvw.xy) : v3<Real>(Real(0), Real(0), Real(1));
            // v3<Real> m = rough ? mf.sample(uvw.xy) : si.sp.geometric_normal;

            const Spectrum<Real> fi = fresnel::schlick(abs(Frame<Real>::cos_theta(si.wi)), reflectance.sample(si.sp.uv));

            BsdfSample<Real> sample;
            sample.wo = reflect(-si.wi, m);
            if (sample.wo.z * si.wi.z < Real(0)) return {};

            sample.pdf = sample.wo_pdf = Real(1);
            sample.weight = fi;
            if (rough) {
                sample.pdf = sample.wo_pdf = pdf(si, sample.wo);
                sample.weight = safe_div(eval(si, sample.wo), sample.pdf);
            }
            sample.delta = !rough;

            return sample;
        }

        [Differentiable]
        public Spectrum<Real> eval(SurfaceInteraction<Real> si, v3<Real> wo) {
            if (wo.z <= Real(0) || si.wi.z <= Real(0)) return Spectrum<Real>(Real(0));
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            bool rough = mf.roughness > Real(0.01);

            v3<Real> m = halfvector(si.wi, wo);

            Real widotn = Frame<Real>::cos_theta(si.wi);
            Real wodotn = Frame<Real>::cos_theta(wo);
            const Spectrum<Real> fi = fresnel::schlick(abs(widotn), reflectance.sample(si.sp.uv));
            Real specular = rough ? mf.brdf(widotn, wodotn, m) : Real(0);
            return specular * fi * max(wodotn, Real(0));
        }

        [Differentiable]
        public Real pdf(SurfaceInteraction<Real> si, v3<Real> wo) {
            if (wo.z <= Real(0) || si.wi.z <= Real(0)) return Real(0);
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            bool rough = mf.roughness > Real(0.01);

            Real widotn = Frame<Real>::cos_theta(si.wi);
            Real wodotn = Frame<Real>::cos_theta(wo);
            v3<Real> m = halfvector(si.wi, wo);

            const Spectrum<Real> fi = fresnel::schlick(abs(widotn), reflectance.sample(si.sp.uv));

            Real widotm = dot(si.wi, m);
            Real wodotm = dot(wo, m);
            // Real specular = rough ? mf.pdf(m) * microfacet::d_pdf_h_to_wo(wodotm) : Real(0);
            Real specular = rough ? max(mf.pdf_vndf(widotn, widotm, m), Real(0)) * microfacet::d_pdf_h_to_wo(wodotm) : Real(0); // vndf
            return specular;
        }
    };
}