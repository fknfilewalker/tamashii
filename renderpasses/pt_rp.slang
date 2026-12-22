import tamashii;

struct PipelineScene<Real : atomicable_floating_point> : IScene<Real> {
    IShape<Real> *shapes;
    IEmitter<Real> *emitters;
    ISensor<Real> *sensors;
    RaytracingAccelerationStructure as;
    IEmitter<Real> *environment_emitter;
    int sensor_count;
    int shape_count;
    int emitter_count;

    HitInfo intersect(Ray<Real> ray, uint32_t flags = RAY_FLAG_NONE, uint32_t mask = HitMask::all) {
        HitInfo payload = { {}, InstanceIndex(InstanceIndex.miss), {}, {} };
        TraceRay(as, flags, mask, 0, 1, 0, ray.desc(), payload);
        return payload;
    }

    bool unoccluded(Ray<Real> ray, uint32_t flags = RAY_FLAG_NONE, uint32_t mask = HitMask::all) {
        HitInfo payload = { {}, InstanceIndex(0), {}, {} };
        TraceRay(as, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | flags, mask, 0, 1, 0, ray.desc(), payload);
        return payload.instance.is_none();
    }
};

struct Settings<I : IIntegrator> {
    uint seed;
    uint spp;
    I integrator;
};

[shader("miss")]
void miss(inout HitInfo payload) {
    payload.instance = InstanceIndex(InstanceIndex.miss);
}

[shader("closesthit")]
void triangle_closest_hit(inout HitInfo payload, BuiltInTriangleIntersectionAttributes attribs) {
    payload.attribute = attribs.barycentrics;
    payload.instance = InstanceIndex(InstanceID());
    payload.primitive = PrimitiveIndex();
    payload.t = RayTCurrent();
}

[shader("closesthit")]
void sphere_closest_hit(inout HitInfo payload, float2 attribs) {
    payload.attribute = attribs;
    payload.instance = InstanceIndex(InstanceID());
    payload.primitive = PrimitiveIndex();
    payload.t = RayTCurrent();
}

[shader("intersection")]
void sphere_intersection() {
    float3 origin = ObjectRayOrigin();
    float3 dir = ObjectRayDirection();
    float t_min = RayTMin();

    Tuple<bool, float, v2<float>> hit = shapes::Sphere<float>::intersect_os(origin, dir, t_min);
    if (hit._0) {
        ReportHitOptix(hit._1, 0, bit_cast<uint64_t>(hit._2));
    }
}

[shader("raygeneration")]
void primal<I : IIntegrator>(uniform PipelineScene<float> scene, uniform Settings<I> settings) {
    uint2 tid = DispatchRaysIndex().xy;
    for (int i = 0; i < settings.spp; i++) {
        IRandom<float> rng = random::PCG32<float>(random::TEA<float>::hash(tid.x, tid.y), random::TEA<float>::hash(settings.seed, uint(i)));
        settings.integrator.sample(tid, scene, rng);
    }
}

[shader("raygeneration")]
void forward<I : IIntegrator>(uniform PipelineScene<float> scene, uniform Settings<I> settings) {
    uint2 tid = DispatchRaysIndex().xy;
    for (int i = 0; i < settings.spp; i++) {
        IRandom<float> rng = random::PCG32<float>(random::TEA<float>::hash(tid.x, tid.y), random::TEA<float>::hash(settings.seed, uint(i)));
        __fwd_diff(integrators::sample)(settings.integrator, tid, scene, rng);
    }
}

[shader("raygeneration")]
void backward<I : IIntegrator>(uniform PipelineScene<float> scene, uniform Settings<I> settings) {
    uint2 tid = DispatchRaysIndex().xy;
    for (int i = 0; i < settings.spp; i++) {
        // A fresh stream per sample: __bwd_diff passes a no_diff inout rng as in, so it
        // would never advance. Seeding all entry points the same way keeps their samples equal.
        IRandom<float> rng = random::PCG32<float>(random::TEA<float>::hash(tid.x, tid.y), random::TEA<float>::hash(settings.seed, uint(i)));
        __bwd_diff(integrators::sample)(settings.integrator, tid, scene, rng);
    }
}
