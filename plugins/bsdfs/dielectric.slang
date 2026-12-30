implementing tamashii;

namespace bsdfs {
    public struct Dielectric<Real : floating_point> : IBsdf<Real>, IDifferentiable {
        public Texture<Spectrum<Real>> reflectance;
        public Texture<Real> roughness;
        public Texture<Real> eta_i;
        public Texture<Real> eta_t;

        public __init(Texture<Spectrum<Real>> reflectance) {
            this.reflectance = reflectance;
            eta_i = Texture<Real>(1.0f);
            eta_t = Texture<Real>(1.5f);
            roughness = Texture<Real>(0.5f);
        }

        [Differentiable]
        public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si) {
            return reflectance.sample(si.sp.uv);
        }

        [Differentiable]
        v2<Real> indices(SurfaceInteraction<Real> si) {
            let i = eta_i.sample(si.sp.uv);
            let t = eta_t.sample(si.sp.uv);
            return si.sp.geometric_normal.z < Real(0) ? v2<Real>(t, i) : v2<Real>(i, t);
        }

        // Without a change of the index nothing bends the light, rough or not.
        static bool is_rough(Real roughness, v2<Real> eta) { return roughness > Real(0.01) && eta.x != eta.y; }

        // Chance that a sample reflects. Where almost nothing goes through, that little part changes fast with the angle, at the angle
        // of total reflection without limit. A derivative gets rare large values if too few samples go there.
        [Differentiable]
        static Real chance(Real fi) { return fi < Real(1) ? min(fi, Real(0.75)) : fi; }

        // Is there a microfacet with this normal, either way, that bends wi to wo? They are on its two sides then.
        static bool refracts(v3<Real> wi, v3<Real> wo, v3<Real> m) {
            const Real side = m.z * wi.z < Real(0) ? Real(-1) : Real(1);
            return side * dot(wi, m) > Real(0) && side * dot(wo, m) < Real(0);
        }

        [Differentiable]
        public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff v3<Real> uvw) {
            Real widotn = Frame<Real>::cos_theta(si.wi);
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));

            let eta = indices(si);
            bool rough = is_rough(mf.roughness, eta);
            if (rough && widotn <= Real(0)) return {}; // below the shading normal, as metal and plastic

            v3<Real> m = rough ? mf.sample_vndf(si.wi, uvw.xy) : v3<Real>(Real(0), Real(0), Real(1));
            // make sure m points in same hemisphere direction
            // m *= Real(sign(dot(m, si.sp.geometric_normal)));
            Real cosThetaT;
            Real _eta_i = eta.x;
            Real _eta_t = eta.y;
            const Real fi = fresnel::dielectric(_eta_i, _eta_t, (Frame<Real>::cos_theta(si.wi)), cosThetaT);
            // const Real fi = fresnel::schlick(abs(Frame<Real>::cos_theta(si.wi)), no_diff fresnel::f0(_eta_i, _eta_t));
            const bool reflection = uvw.z < (rough ? chance(fi) : fi);

            BsdfSample<Real> sample;
            if (reflection) {
                sample.wo = reflect(-si.wi, m);
                if (sample.wo.z * si.wi.z < Real(0)) return {};
            }
            else {
                sample.wo = refract(-si.wi, m, _eta_i / _eta_t);
                if (_eta_i == _eta_t) sample.wo = -si.wi;
                if (sample.wo.z * si.wi.z > Real(0) || all(sample.wo.x == Real(0) && sample.wo.y == Real(0) && sample.wo.z == Real(0))) {
                    return {};
                }
            }
            if (sample.wo.z * si.wi.z == Real(0)) return {};

            sample.delta = !rough;
            if (rough) {
                sample.pdf = sample.wo_pdf = pdf(si, sample.wo);
                sample.weight = safe_div(eval(si, sample.wo), sample.pdf);
            } else {
                sample.wo_pdf = Real(1);
                sample.pdf = reflection ? fi : Real(1) - fi;
                sample.weight = reflectance.sample(si.sp.uv);
            }
            return sample;
        }

        [Differentiable]
        public Spectrum<Real> eval(SurfaceInteraction<Real> si, v3<Real> wo) {
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            Real widotn = Frame<Real>::cos_theta(si.wi);
            let eta = indices(si);
            if (!is_rough(mf.roughness, eta) || widotn <= Real(0)) return Spectrum<Real>(0); // smooth: delta directions only

            Real _eta_i = eta.x;
            Real _eta_t = eta.y;
            Real wodotn = Frame<Real>::cos_theta(wo);
            const bool reflection = (widotn * wodotn) >= Real(0.0f);
            v3<Real> m;
            if (reflection) m = halfvector(si.wi, wo);
            else m = halfvector(si.wi, wo, _eta_i, _eta_t);
            // m *= Real(sign(dot(m, si.sp.geometric_normal)));
            if (!reflection && !refracts(si.wi, wo, m)) return Spectrum<Real>(0);

            Real cosThetaT;
            const Real fi = fresnel::dielectric(_eta_i, _eta_t, (Frame<Real>::cos_theta(si.wi)), cosThetaT);

            Real widotm = dot(si.wi, m);
            Real wodotm = dot(wo, m);
            Spectrum<Real> value = reflectance.sample(si.sp.uv);
            if (reflection) value *= fi * mf.brdf(widotn, wodotn, m);
            else {
                value *= (Real(1) - fi) * mf.btdf(widotn, wodotn, widotm, wodotm, m, _eta_i, _eta_t);
            }
            value *= abs(wodotn);
            return value;
        }

        [Differentiable]
        public Real pdf(SurfaceInteraction<Real> si, v3<Real> wo) {
            let mf = microfacet::GGX<Real>(roughness.sample(si.sp.uv));
            Real widotn = Frame<Real>::cos_theta(si.wi);
            let eta = indices(si);
            if (!is_rough(mf.roughness, eta) || widotn <= Real(0)) return Real(0); // as eval

            Real _eta_i = eta.x;
            Real _eta_t = eta.y;
            Real wodotn = Frame<Real>::cos_theta(wo);
            const bool reflection = (widotn * wodotn) >= Real(0.0f);
            v3<Real> m;
            if (reflection) m = halfvector(si.wi, wo);
            else m = halfvector(si.wi, wo, _eta_i, _eta_t);
            if (!reflection && !refracts(si.wi, wo, m)) return Real(0);

            Real cosThetaT;
            const Real fi = fresnel::dielectric(_eta_i, _eta_t, abs(Frame<Real>::cos_theta(si.wi)), cosThetaT);

            Real widotm = dot(si.wi, m);
            Real wodotm = dot(wo, m);
            Real pdf = mf.pdf_vndf(widotn, widotm, m);
            if (reflection) pdf *= chance(fi) * microfacet::d_pdf_h_to_wo(wodotm);
            else pdf *= (Real(1) - chance(fi)) * microfacet::d_pdf_h_to_wo(widotm, wodotm, _eta_i, _eta_t);
            return pdf;
        }
    };
}