implementing tamashii;

namespace emitters {
    /* Distant light along local +z (e.g. the sun), `irradiance` on a surface facing it.
       cos_radius < 1 spreads it over a cone for soft shadows. Emitter sampling only, no MIS. */
    public struct Directional<Real : atomicable_floating_point> : IEmitter<Real>, IDifferentiable {
        public no_diff DiffTensor<m4x4<Real>, 1> to_world;
        public Spectrum<Real> irradiance;
        public no_diff Real cos_radius;  // of the cone's half angle, 1 is a delta light
        public no_diff BoundingSphere<Real> bounds;  // the scene's, where light-tracing rays start

        public __init() {
            this.to_world = DiffTensor<m4x4<Real>, 1>();
            this.irradiance = Spectrum<Real>(Real(1));
            this.cos_radius = Real(1);
            this.bounds = { v3<Real>(Real(0)), Real(0) };
        }

        // world direction to the light
        [Differentiable] public v3<Real> to_light() {
            return -normalize(to_world.to_transform().forward[2].xyz);
        }

        public bool is_delta() {
            return cos_radius >= Real(1);
        }

        // radiance in the cone that gives `irradiance` on a facing surface
        [Differentiable] public Spectrum<Real> radiance() {
            return irradiance / (constants<Real>::pi * (Real(1) - cos_radius * cos_radius));
        }

        [Differentiable] public DirectionSample<Real> sample_direction(SurfaceInteraction<Real> si, v3<Real> uv) {
            let axis = to_light();
            DirectionSample<Real> ds;
            if (is_delta()) {
                ds.direction = axis;
                ds.pdf = Real(1);
                ds.sp.emission = irradiance;
            } else {
                ds.direction = Frame<Real>(axis).to_world(warp::square_to_uniform_cone<Real>(uv.xy, cos_radius));
                ds.pdf = warp::square_to_uniform_cone_pdf<false>(ds.direction, cos_radius);
                ds.sp.emission = radiance();
            }
            ds.distance = Real(100000);
            ds.sp.position = si.sp.position + ds.direction * ds.distance;
            ds.sp.frame = Frame<Real>(-ds.direction);
            ds.sp.geometric_normal = v3<Real>(Real(0), Real(0), Real(1));
            ds.sp.area = Real(0);
            ds.delta = true;  // BSDF rays never hit it: no MIS
            return ds;
        }

        [Differentiable] public RaySample<Real> sample_ray(v3<Real> uv_pos, v2<Real> uv_dir) {
            // from the disk across the bounding sphere
            let axis = to_light();
            if (is_delta())
                return { no_diff bounds.sample_tangent_disk_ray(axis, uv_pos.xy), irradiance * bounds.cross_section() };
            let local = warp::square_to_uniform_cone<Real>(uv_dir, cos_radius);
            let solid_angle = constants<Real>::two_pi * (Real(1) - cos_radius);
            return { no_diff bounds.sample_tangent_disk_ray(Frame<Real>(axis).to_world(local), uv_pos.xy), radiance() * solid_angle * bounds.cross_section() };
        }

        [Differentiable] public Real pdf_direction(SurfaceInteraction<Real> si, DirectionSample<Real> ds) {
            return Real(0);
        }

        [Differentiable] public Spectrum<Real> evaluate_direction(SurfaceInteraction<Real> si, v3<Real> uv) {
            let ds = sample_direction(si, uv);
            return ds.sp.emission * abs(dot(ds.direction, si.sp.frame.normal())) / ds.pdf;
        }

        [Differentiable] public Spectrum<Real> evaluate_hit(Ray<Real> ray, HitInfo hi) {
            return v3<Real>(Real(0));
        }

        public uint intersect(inout Ray<Real> ray, const uint cullmode,
                        inout v2<Real> barycentric, inout uint primitive_idx, inout uint geometry_idx) {
            return 0;
        }
    };
}
