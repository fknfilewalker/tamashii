implementing tamashii;

namespace emitters {
    public struct Area<Real : atomicable_floating_point> : IEmitter<Real>, IDifferentiable {
        public no_diff DiffTensor<m4x4<Real>, 1> to_world;
        public IShape<Real>* shape;

        public __init() {
            this.to_world = DiffTensor<m4x4<Real>, 1>();
            this.shape = nullptr;
        }

        [Differentiable] public DirectionSample<Real> sample_direction(SurfaceInteraction<Real> si, v3<Real> uv) {
            return shape->sample_direction(si, uv);
        }

        [Differentiable] public RaySample<Real> sample_ray(v3<Real> uv_pos, v2<Real> uv_dir) {
            SurfaceSample<Real> ss = shape->sample_surface(uv_pos);
            var weight = ss.sp.emission * constants<Real>::pi / ss.pdf;
            bool back = false;
            if (shape->two_sided) { // either side, chosen by half of uv_dir.x
                back = uv_dir.x >= Real(0.5);
                uv_dir.x = back ? uv_dir.x * Real(2) - Real(1) : uv_dir.x * Real(2);
                weight *= Real(2);
            }
            var wo = warp::square_to_cosine_hemisphere<Real>(uv_dir);
            if (back) wo.z = -wo.z;
            return { Ray<Real>(ss.sp.position, ss.sp.frame.to_world(wo)), weight };
        }

        [Differentiable] public Real pdf_direction(SurfaceInteraction<Real> si, DirectionSample<Real> ds) {
            return shape->pdf_direction(si, ds);
        }

        [Differentiable] public Spectrum<Real> evaluate_direction(SurfaceInteraction<Real> si, v3<Real> uv) {
            let ds = shape->sample_direction(si, uv);
            return ds.sp.emission * abs(dot(ds.direction, si.sp.frame.normal())) / ds.pdf;
        }

        [Differentiable] public Spectrum<Real> evaluate_hit(Ray<Real> ray, HitInfo hi) {
            return shape->surface_interaction(ray, hi.primitive, v2<Real>(hi.attribute)).sp.emission;
        }

        public uint intersect(inout Ray<Real> ray, const uint cullmode,
                        inout v2<Real> barycentric, inout uint primitive_idx, inout uint geometry_idx) {
            return shape->intersect(ray, cullmode, barycentric, primitive_idx, geometry_idx);
        }
    };
}