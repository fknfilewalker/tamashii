implementing tamashii;

namespace emitters {
    /* Analytic sky from the Hosek-Wilkie model (utils/hosek_wilkie.slang).

       Zero below the horizon, no atmospheric transmittance. Once the sun sets the fit is
       held at sunset and `sun_scale` switches the disc off. Sampling mixes a cone on the
       disc with a uniform hemisphere, chosen with probability `sun_select_pdf`: the disc
       is too small to find by chance, the sky too broad to reach through the cone. */
    public struct HosekWilkie<Real : atomicable_floating_point> : IEmitter<Real>, IDifferentiable {
        public no_diff DiffTensor<m4x4<Real>, 1> to_world;
        public no_diff hosek_wilkie::Dataset dataset;
        public no_diff v3<Real> sun_direction;  // world space, normalized
        public no_diff Real sun_cos_radius;     // cosine of the disc's angular radius
        public no_diff Real sun_select_pdf;     // probability of sampling the disc
        public no_diff Real sun_scale;          // disc brightness; zero switches it off
        public Real scale;
        public no_diff BoundingSphere<Real> bounds;  // the scene's, where light-tracing rays start

        public __init() {
            this.to_world = DiffTensor<m4x4<Real>, 1>();
            this.bounds = { v3<Real>(Real(0)), Real(0) };
            this.dataset = hosek_wilkie::Dataset();
            this.sun_direction = v3<Real>(Real(0), Real(1), Real(0));
            this.sun_cos_radius = Real(0.99999010);  // cos(0.51 degrees / 2)
            this.sun_select_pdf = Real(0.5);
            this.sun_scale = Real(1);
            this.scale = Real(1);
        }

        public Real sun_solid_angle() {
            return constants<Real>::two_pi * (Real(1) - sun_cos_radius);
        }

        /* By the distance: cosines of such small angles have too few digits. */
        public bool in_sun(v3<Real> direction) {
            let away = direction - sun_direction;
            return dot(away, away) <= Real(2) * (Real(1) - sun_cos_radius);
        }

        /* World direction into the sky's frame, still Y-up. */
        public v3<Real> to_local_direction(v3<Real> direction) {
            return normalize(mul(v4<Real>(direction, Real(0.0)), to_world.to_transform().inverse).xyz);
        }

        /* Sky radiance, without the solar disc. */
        [Differentiable]
        public Spectrum<Real> sky(no_diff v3<Real> direction) {
            let model = no_diff v3<float>(hosek_wilkie::to_model<Real>(no_diff to_local_direction(direction)));
            return scale * Spectrum<Real>(no_diff hosek_wilkie::sky_radiance(dataset, model));
        }

        /* Sky plus the solar disc if `direction` falls inside it. */
        [Differentiable]
        public Spectrum<Real> radiance(no_diff v3<Real> direction) {
            var result = sky(direction);
            if (sun_scale > Real(0) && in_sun(direction)) {
                let model = no_diff v3<float>(hosek_wilkie::to_model<Real>(no_diff to_local_direction(direction)));
                result += scale * sun_scale * Spectrum<Real>(no_diff hosek_wilkie::sun_radiance(dataset, model));
            }
            return result;
        }

        /* Uniform direction in the cone around the sun. */
        public v3<Real> sample_sun_cone(v2<Real> uv) {
            let height = uv.y * (Real(1) - sun_cos_radius); // 1 - cos_theta, which keeps its digits
            let cos_theta = Real(1) - height;
            let sin_theta = safe_sqrt(height * (Real(2) - height));
            let phi = constants<Real>::two_pi * uv.x;
            return Frame<Real>(sun_direction).to_world(v3<Real>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
        }

        /* Solid-angle density of the two lobes, for MIS: zero below the surface, outside the sun's cone.
           The hemisphere is a bit larger, so that no sample of it rounds to a density of zero. */
        public Real pdf_of(SurfaceInteraction<Real> si, v3<Real> direction) {
            var pdf = Real(0);
            if (si.in_medium()) pdf = (Real(1) - sun_select_pdf) * warp::square_to_uniform_sphere_pdf<Real>();
            else if (dot(direction, si.sp.frame.normal()) > Real(-1e-6))
                pdf = (Real(1) - sun_select_pdf) * warp::square_to_uniform_hemisphere_pdf<Real>();
            if (in_sun(direction))
                pdf += sun_select_pdf / sun_solid_angle();
            return pdf;
        }

        [Differentiable] public DirectionSample<Real> sample_direction(SurfaceInteraction<Real> si, v3<Real> uv) {
            DirectionSample<Real> ds;
            ds.sp.position = v3<Real>(0);
            // uv.z picks the lobe, uv.xy warps within it
            if (uv.z < sun_select_pdf)
                ds.direction = no_diff sample_sun_cone(uv.xy);
            else if (si.in_medium()) // a scattering in a medium sees the whole sphere
                ds.direction = warp::square_to_uniform_sphere<Real>(uv.xy);
            else
                ds.direction = si.sp.frame.to_world(warp::square_to_uniform_hemisphere<Real>(uv.xy));
            ds.distance = Real(1e10);
            ds.sp.frame = Frame<Real>(-ds.direction);
            ds.sp.geometric_normal = v3<Real>(Real(0.0), Real(0.0), Real(1.0));
            ds.sp.area = Real(0);
            ds.pdf = no_diff pdf_of(si, ds.direction);
            ds.delta = false;
            ds.sp.emission = radiance(ds.direction);
            return ds;
        }

        [Differentiable] public RaySample<Real> sample_ray(v3<Real> uv_pos, v2<Real> uv_dir) {
            // sun cone or uniform direction (uv_pos.z picks), from the disk across the bounding sphere
            let select = sun_scale > Real(0) ? sun_select_pdf : Real(0);
            let to_light = uv_pos.z < select ? no_diff sample_sun_cone(uv_dir) : warp::square_to_uniform_sphere<Real>(uv_dir);
            var pdf = (Real(1) - select) * constants<Real>::inv_four_pi;
            if (in_sun(to_light))
                pdf += select / no_diff sun_solid_angle();
            let weight = radiance(to_light) * bounds.cross_section() / pdf;
            return { no_diff bounds.sample_tangent_disk_ray(to_light, uv_pos.xy), weight };
        }

        [Differentiable] public Real pdf_direction(SurfaceInteraction<Real> si, DirectionSample<Real> ds) {
            return no_diff pdf_of(si, ds.direction);
        }

        [Differentiable] public Spectrum<Real> evaluate_direction(SurfaceInteraction<Real> si, v3<Real> uv) {
            let ds = sample_direction(si, uv);
            if (ds.pdf <= Real(0)) return v3<Real>(Real(0));
            return ds.sp.emission * abs(dot(ds.direction, si.sp.frame.normal())) / ds.pdf;
        }

        [Differentiable] public Spectrum<Real> evaluate_hit(Ray<Real> ray, HitInfo hi) {
            return radiance(normalize(ray.direction));
        }

        public uint intersect(inout Ray<Real> ray, const uint cullmode,
                        inout v2<Real> barycentric, inout uint primitive_idx, inout uint geometry_idx) {
            return 0;
        }
    };
}
