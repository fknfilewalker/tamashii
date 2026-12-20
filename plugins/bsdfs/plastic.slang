implementing tamashii;

namespace bsdfs {
    public struct Plastic<Real : floating_point> : IBsdf<Real>, IDifferentiable {
        public Texture<Spectrum<Real>> reflectance;
        public Texture<Real> roughness;
        public Texture<Real> eta_i;
        public Texture<Real> eta_t;
        public bool layered;   // the diffuse lobe is a substrate under the coating, else blended by its Fresnel
        public bool nonlinear; // layered: internal reflections shift the substrate's colour

        public __init(Texture<Spectrum<Real>> reflectance) {
            this.reflectance = reflectance;
            eta_i = Texture<Real>(1.0f);
            eta_t = Texture<Real>(1.5f);
            roughness = Texture<Real>(0.5f);
            layered = false;
            nonlinear = false;
        }

        /* Albedo of the diffuse lobe. Layered: light leaving the substrate passes the coating (1 - Fo),
           is spread by 1/eta^2 and part of it is reflected back by the coating's inside (fdr) */
        [Differentiable]
        Spectrum<Real> substrate(SurfaceInteraction<Real> si, Real wodotn) {
            let rd = reflectance.sample(si.sp.uv);
            if (!layered) return rd;
            Real ei = eta_i.sample(si.sp.uv);
            Real et = eta_t.sample(si.sp.uv);
            let e = ei / et;
            Real cos_t;
            let fo = fresnel::dielectric(ei, et, abs(wodotn), cos_t);
            // diffuse reflectance of the coating's inside, fit by Egan and Hilgeman (1973) for eta_t > eta_i
            let fdr = Real(-1.4399) * e * e + Real(0.7099) * e + Real(0.6681) + Real(0.0636) / e;
            let inner = nonlinear ? Spectrum<Real>(Real(1)) - rd * fdr : Spectrum<Real>(Real(1) - fdr);
            return rd / inner * ((Real(1) - fo) * e * e);
        }

        [Differentiable]
        public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si) {
            return reflectance.sample(si.sp.uv);
        }

        [Differentiable]
        public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff v3<Real> uvw) {
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            bool rough = mf.roughness > Real(0.01);

            Real _eta_i = eta_i.sample(si.sp.uv);
            Real _eta_t = eta_t.sample(si.sp.uv);
            v3<Real> m = rough ? mf.sample_vndf(si.wi, uvw.xy) : si.sp.geometric_normal;
            // make sure m points in same hemisphere direction
            m *= Real(sign(dot(m, si.sp.geometric_normal)));

            Real cosThetaT;
            const Real fi = fresnel::dielectric(_eta_i, _eta_t, abs(Frame<Real>::cos_theta(si.wi)), cosThetaT);
            const bool reflection = uvw.z < fi;

            BsdfSample<Real> sample;
            if (reflection) sample.wo = reflect(-si.wi, m);
            else sample.wo = warp::square_to_cosine_hemisphere(uvw.xy);
            if (sample.wo.z * si.wi.z <= Real(0)) return {};

            Real widotm = dot(si.wi, m);
            Real wodotm = dot(sample.wo, m);
            Real mdotn = Frame<Real>::cos_theta(m);
            Real widotn = Frame<Real>::cos_theta(si.wi);
            Real wodotn = Frame<Real>::cos_theta(sample.wo);

            // weight
            sample.pdf = Real(1);
            sample.weight = reflection ? Spectrum<Real>(Real(1)) : substrate(si, wodotn);
            if (reflection) /* specular */ {
                if (rough) {
                    sample.weight *= safe_div(Real(1) + mf.g1(widotn), Real(1) + mf.g1(widotn) * mf.g1(wodotn));
                    sample.wo_pdf = max(mf.pdf_vndf(widotn, widotm, mdotn), Real(0)) * microfacet::d_pdf_h_to_wo(wodotm);
                    sample.pdf = fi * sample.wo_pdf;
                }
                sample.delta = !rough;
            }
            else {
                sample.wo_pdf = warp::square_to_cosine_hemisphere_pdf(sample.wo);
                sample.pdf = (Real(1) - fi) * sample.wo_pdf;
                sample.delta = false;
            }
            
            return sample;
        }

        [Differentiable]
        public Spectrum<Real> eval(SurfaceInteraction<Real> si, v3<Real> wo) {
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            bool rough = mf.roughness > Real(0.01);

            Real _eta_i = eta_i.sample(si.sp.uv);
            Real _eta_t = eta_t.sample(si.sp.uv);
            Real widotn = Frame<Real>::cos_theta(si.wi);
            Real wodotn = Frame<Real>::cos_theta(wo);
            const bool reflection = (widotn * wodotn) >= Real(0.0f);
            if (!reflection) return Spectrum<Real>(Real(0));
            v3<Real> m;
            if (reflection) m = halfvector(si.wi, wo);
            else m = halfvector(si.wi, wo, _eta_i, _eta_t);
            m *= Real(sign(dot(m, si.sp.geometric_normal)));

            Real cosThetaT;
            const Real fi = fresnel::dielectric(_eta_i, _eta_t, abs(Frame<Real>::cos_theta(si.wi)), cosThetaT);
            Real ggx = mf.d(Frame<Real>::cos_theta(m)) * mf.g(widotn, wodotn);

            Real widotm = dot(si.wi, m);
            Real wodotm = dot(wo, m);
            Spectrum<Real> diffuse = substrate(si, wodotn) * constants<Real>::inv_pi;
            Real specular = rough ? ggx * microfacet::torrance_sparrow(widotn, wodotn) : Real(0);
            return lerp(diffuse, Spectrum<Real>(specular), fi) * max(wodotn, Real(0));
        }

        [Differentiable]
        public Real pdf(SurfaceInteraction<Real> si, v3<Real> wo) {
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            bool rough = mf.roughness > Real(0.01);

            Real _eta_i = eta_i.sample(si.sp.uv);
            Real _eta_t = eta_t.sample(si.sp.uv);
            Real widotn = Frame<Real>::cos_theta(si.wi);
            Real wodotn = Frame<Real>::cos_theta(wo);
            const bool reflection = (widotn * wodotn) >= Real(0.0f);
            if (!reflection) return Real(0);
            v3<Real> m;
            if (reflection) m = halfvector(si.wi, wo);
            else m = halfvector(si.wi, wo, _eta_i, _eta_t);
            m *= Real(sign(dot(m, si.sp.geometric_normal)));

            Real cosThetaT;
            const Real fi = fresnel::dielectric(_eta_i, _eta_t, abs(Frame<Real>::cos_theta(si.wi)), cosThetaT);

            Real widotm = dot(si.wi, m);
            Real wodotm = dot(wo, m);
            // never negative: wo or wi below the shading normal would push MIS weights above 1
            Real diffuse = max(warp::square_to_cosine_hemisphere_pdf(wo), Real(0));
            Real specular = rough ? max(mf.pdf_vndf(widotn, widotm, Frame<Real>::cos_theta(m)), Real(0)) * microfacet::d_pdf_h_to_wo(wodotm) : Real(0);
            return lerp(diffuse, specular, fi);
        }
    };
}