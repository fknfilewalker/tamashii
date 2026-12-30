implementing tamashii;

namespace shapes {
    public struct Sphere<Real : atomicable_floating_point> : IShape<Real>, IDifferentiable {
        public no_diff DiffTensor<m4x4<Real>, 1> to_world;
        public AABB<Real> aabb;
        public IBsdf<Real> *bsdf;
        public IMedium<Real>* interior;
        public IMedium<Real>* exterior;
        public IFilm<Real, 4>* film;
        public Texture<Spectrum<Real>> emission;
        public b32 two_sided;

        __init(Real radius = Real(0.5)) {
            this.to_world = DiffTensor<m4x4<Real>, 1>();
            this.aabb = AABB<Real>(v3<Real>(Real(-0.5)), v3<Real>(Real(0.5)));
            this.bsdf = nullptr;
            this.interior = nullptr;
            this.exterior = nullptr;
            this.film = nullptr;
            this.emission = Texture<Spectrum<Real>>(Spectrum<Real>(Real(0)));
            this.two_sided = false;
        }

        public uint primitive_count() { return 1; }

        [Differentiable, PreferRecompute] public SurfacePoint<Real> surface_point(uint32_t primitive, v2<Real> attribute, Transform<Real> transform) {
            return surface_point_along(warp::square_to_uniform_sphere(attribute), attribute, transform);
        }

        // The same, `ssample`: direction from the center, that of `attribute`
        [Differentiable, PreferRecompute] SurfacePoint<Real> surface_point_along(v3<Real> ssample, v2<Real> attribute, Transform<Real> transform) {
            var _transform = mul(to_world.to_transform().forward, transform.forward);
            let _radius = _transform[0][0] * Real(0.5);
            SurfacePoint<Real> sp;
            sp.position = _transform[3].xyz + ssample * _radius;
            let normal = normalize(ssample);
            sp.frame = Frame<Real>(normal);
            sp.geometric_normal = v3<Real>(Real(0), Real(0), Real(1));
            sp.uv = attribute;
            sp.attribute = attribute;
            sp.emission = emission.sample(sp.uv);
            sp.area = constants<Real>::four_pi * _radius * _radius;
            sp.primitive = 0;
            return sp;
        }

        [Differentiable, PreferRecompute] public SurfaceInteraction<Real> _surface_interaction(Ray<Real> ray, uint32_t primitive, v2<Real> attribute, Transform<Real> transform = Transform<Real>::identity()) {
            return interaction(ray, surface_point(primitive, attribute, transform));
        }

        [Differentiable, PreferRecompute] SurfaceInteraction<Real> interaction(Ray<Real> ray, SurfacePoint<Real> sp) {
            SurfaceInteraction<Real> si;
            si.sp = sp;
            let geo_normal_world = si.sp.frame.to_world(si.sp.geometric_normal);
            if (dot(ray.direction, geo_normal_world) > Real(0)) {
                si.sp.frame = Frame<Real>(-si.sp.frame.normal());
                si.sp.geometric_normal = si.sp.frame.to_local(geo_normal_world);
                if (!two_sided) si.sp.emission = Spectrum<Real>(Real(0)); // inside
            }
            si.wi = si.sp.frame.to_local(-ray.direction);
            return si;
        }

        public SurfaceInteraction<Real> surface_interaction(Ray<Real> ray, uint32_t primitive, no_diff v2<Real> attribute, bool attach_to_geometry = false, Transform<Real> transform = Transform<Real>::identity()) {
            return _surface_interaction(ray, primitive, attribute, transform);
        }

        [Differentiable, PrimalSubstituteOf(surface_interaction)] public SurfaceInteraction<Real> sub_surface_interaction(Ray<Real> ray, uint32_t primitive, no_diff v2<Real> attribute, bool attach_to_geometry = false, Transform<Real> transform = Transform<Real>::identity()) {
            return surface_intersection(ray, primitive, attach_to_geometry, transform);
        }

        // From the point of the line that is closest to the center, which keeps more digits than b * b - a * c
        [Differentiable] static Real discriminant_os(v3<Real> origin, v3<Real> direction) {
            const Real a = dot(direction, direction);
            const v3<Real> closest = origin - (dot(origin, direction) / a) * direction;
            return a * (Real(0.25) - dot(closest, closest));
        }

        // Its root, for rays that hit. Those that only touch may round to less than 0: a straight line there
        [Differentiable] static Real root_os(Real a, Real discriminant) {
            const Real least = Real(2.5e-8) * detach(a);
            if (discriminant > least) return sqrt(discriminant);
            const Real root = sqrt(least);
            return Real(0.5) * (root + discriminant / root);
        }

        [Differentiable] public SurfaceInteraction<Real> surface_intersection(Ray<Real> ray, uint32_t primitive, bool attach_to_geometry, Transform<Real> transform = Transform<Real>::identity()) {
            let _ray_os = ray.transform(to_world.to_transform().inverse);

            const Real a = dot(_ray_os.direction, _ray_os.direction);
            const Real b = dot(_ray_os.origin, _ray_os.direction);
            const Real root = root_os(a, discriminant_os(_ray_os.origin, _ray_os.direction));

            const Real t1 = (-b - root) / a;
            const Real t2 = (-b + root) / a;
            Real t = select(ray.tmin <= t1, t1, t2);

            // not by the attribute, which has no derivative at the poles
            v3<Real> along = normalize(_ray_os.origin + _ray_os.direction * t);
            if (attach_to_geometry) along = detach(along);
            return interaction(ray, surface_point_along(along, warp::uniform_sphere_to_square(along), transform));
        }

        [Differentiable] public SurfaceSample<Real> sample_surface(v3<Real> uv, Transform<Real> transform) {
            SurfaceSample<Real> ss;
            ss.sp = surface_point(0, uv.xy, transform);
            ss.delta = false;
            ss.pdf = Real(1) / ss.sp.area; // TODO wrong pdf for non-uniform scale
            return ss;
        }

        // 1 - cosine of the cone around the sphere, which has that sine
        [Differentiable] static Real cone_height(Real sine) { return sine * sine / (Real(1) + safe_sqrt(Real(1) - sine * sine)); }

        [Differentiable] public DirectionSample<Real> sample_direction(SurfaceInteraction<Real> si, v3<Real> uv, Transform<Real> transform) {
            var _transform = mul(to_world.to_transform().forward, transform.forward);
            let _radius = _transform[0][0] * Real(0.5);
            // let _center = _transform[3].xyz; // don't work idk matmul is buggy
            let _center = to_world.to_transform().forward[3].xyz + transform.forward[3].xyz;

            var L = _center - si.sp.position;
            Real d = length(L);
            Real C = d * d - _radius * _radius;
            if (C <= Real(1e-4) * _radius * _radius) { // inside or on it: uniform on the surface
                DirectionSample<Real> ds;
                ds.sp = surface_point(0, uv.xy, transform);
                ds.direction = ds.sp.position - si.sp.position;
                ds.distance = length(ds.direction);
                ds.direction /= ds.distance;
                ds.delta = false;
                ds.pdf = warp::area_to_solid_angle(ds.sp.area, ds.distance, dot(ds.direction, ds.sp.frame.normal()));
                if (!two_sided) ds.sp.emission = Spectrum<Real>(Real(0)); // seen from inside
                return ds;
            }

            L = normalize(L);
            Real height = cone_height(_radius / d);
            DirectionSample<Real> ds;
            ds.direction = warp::square_to_uniform_cone_of_height(uv.xy, height);

            Real sine2 = dot(ds.direction.xy, ds.direction.xy);
            ds.distance = d * ds.direction.z - safe_sqrt(_radius * _radius - d * d * sine2);

            var frame = Frame<Real>(L);
            ds.direction = frame.to_world(ds.direction);
            ds.sp.position = si.sp.position + ds.direction * ds.distance;
            let sp_normal = normalize(ds.sp.position - _center);
            ds.sp.frame = Frame<Real>(sp_normal);
            ds.sp.geometric_normal = v3<Real>(Real(0), Real(0), Real(1));
            ds.sp.area = constants<Real>::four_pi * _radius * _radius;
            ds.pdf = constants<Real>::inv_two_pi / height;
            ds.delta = false;
            ds.sp.uv = warp::uniform_sphere_to_square(sp_normal);  // as surface_point maps it
            ds.sp.attribute = ds.sp.uv;
            ds.sp.emission = emission.sample(ds.sp.uv);
            return ds;
        }

        [Differentiable] public Real pdf_direction(SurfaceInteraction<Real> si, DirectionSample<Real> ds) {
            var _transform = mul(to_world.to_transform().forward, Transform<Real>::identity().forward);
            let _radius = _transform[0][0] * Real(0.5);
            let _center = to_world.to_transform().forward[3].xyz;
            Real d = length(_center - si.sp.position);
            if (d * d - _radius * _radius <= Real(1e-4) * _radius * _radius) { // inside or on it: uniform area pdf, from the ray
                let n = normalize(si.sp.position + ds.direction * ds.distance - _center);
                return warp::area_to_solid_angle(constants<Real>::four_pi * _radius * _radius, ds.distance, dot(ds.direction, n));
            }
            return constants<Real>::inv_two_pi / cone_height(_radius / d);
        }

        public Real pdf_surface(Transform<Real> transform) { 
            return Real(1) / (constants<Real>::four_pi * pow(to_world.to_transform().forward[0][0] * transform.forward[0][0], Real(2))); 
        }

        public static Tuple<bool /*hit*/, Real /*t*/, v2<Real>/*attr*/> intersect_os(
            v3<Real> origin, v3<Real> direction, no_diff Real t_min
        ) {
            // https://en.wikipedia.org/wiki/Quadratic_formula
            const Real a = dot(direction, direction);
            const Real b = dot(origin, direction);
            const Real discriminant = discriminant_os(origin, direction);

            if (discriminant >= Real(0))
            {
                const Real t1 = (-b - sqrt(discriminant)) / a;
                const Real t2 = (-b + sqrt(discriminant)) / a;

                if (t_min <= t1 || t_min <= t2)
                {
                    Real t = (t_min <= t1) ? t1 : t2;
                    v3<Real> hp = origin + direction * t;
                    return Tuple<bool, Real, v2<Real>>( true, t, warp::uniform_sphere_to_square(normalize(hp)) );
                }
            }
            return Tuple<bool, Real, v2<Real>>( false, Real(0), v2<Real>(Real(0), Real(0)) );
        }

        [Differentiable] public void store(vector<Real, 4> value, Ray<Real> ray, uint32_t primitive, v2<Real> attribute, Transform<Real> transform = Transform<Real>::identity()) {
            if (film) {
            }
        }

        [Differentiable] public vector<Real, 4> load(Ray<Real> ray, uint32_t primitive, v2<Real> attribute, Transform<Real> transform = Transform<Real>::identity()) {
            return vector<Real, 4>(Real(0), Real(0), Real(0), Real(0));
        }

        public uint intersect(inout Ray<Real> ray, const uint cullmode,
                inout v2<Real> barycentric, inout uint primitive_idx, inout uint geometry_idx) {
            let _ray_os = ray.transform(to_world.to_transform().inverse);
            Tuple<bool, Real, v2<Real>> result = intersect_os(_ray_os.origin, _ray_os.direction, ray.tmin);
            if (result._0 && result._1 < ray.tmax) {
                ray.tmax = result._1;
                barycentric = result._2;
                return true;
            }
            return false;
        }
    };
}
