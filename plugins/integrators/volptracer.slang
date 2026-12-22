implementing tamashii;

namespace integrators {
    public struct VolPtracer : IIntegrator {
        i32 max_depth;
        i32 rr_depth;
        b32 hide_emitters;
        b32 hide_backfaces;

        public __init(i32 max_depth = 0, i32 rr_depth = 3, bool hide_emitters = false, bool hide_backfaces = false) {
            this.max_depth = max_depth;
            this.rr_depth = rr_depth;
            this.hide_emitters = hide_emitters;
            this.hide_backfaces = hide_backfaces;
        }

        [Differentiable]
        public void sample(uint2 id, IScene<float> scene, inout IRandom<float> rng) {
            if (scene.emitter_count <= 0 || scene.sensor_count <= 0) return;
            if (any(id >= scene.sensors[0].film().shape().xy)) return;

            let camera_mask = hide_emitters ? HitMask::shapes : HitMask::all;
            let from_camera = hide_backfaces ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE;
            let to_camera = hide_backfaces ? RAY_FLAG_CULL_FRONT_FACING_TRIANGLES : RAY_FLAG_NONE;

            if (!hide_emitters) add_visible_emitters(id, scene, rng, from_camera, camera_mask);

            let emitter = scene.emitters[DiscreteDistribution::sample_evenly_spaced_range(0, scene.emitter_count - 1, rng.next())];
            let uv_pos = rng.next3();
            var rs = emitter.sample_ray(uv_pos, rng.next2());
            let power = rs.weight * scene.emitter_count;
            if (!any(power > 0.0f)) return;
            var weight = Spectrum<float>(1);

            // The light's medium, by a ray from the sensor
            IMedium<float>* medium = scene.sensors[0].medium;
            let origin = scene.sensors[0].sample_ray(float2(0.5f)).ray.origin;
            let to_light = rs.ray.origin + rs.ray.direction * 0.001f - origin;
            Ray<float> light_ray = { origin, 0.0f, normalize(to_light), length(to_light) };
            [MaxIters(10)]
            while (light_ray.tmax > light_ray.tmin) {
                HitInfo hit = scene.intersect(light_ray);
                if (hit.instance.is_none()) break;
                IShape<float> shape = scene.shapes[hit.instance.index()];
                let si = shape.surface_interaction(light_ray, hit.primitive, hit.attribute);
                medium = shape.next_medium(si, light_ray.direction, medium);
                light_ray = { si.sp.position, 0.001f, light_ray.direction, light_ray.tmax - hit.t };
            }

            // Spectral MIS, see VolPath
            let hero = DiscreteDistribution::sample_evenly_spaced_range(0u, 2u, rng.next());
            var path_pdf = Spectrum<float>(1);

            uint32_t depth = 0;
            [MaxIters(10)]
            while (true) {
                HitInfo hit = scene.intersect(rs.ray); depth++;

                // Medium
                if (medium) {
                    let ms = medium->sample_distance(rs.ray, hit.instance.is_none() ? rs.ray.tmax : hit.t, hero, rng.next());
                    let pdf = path_pdf * ms.pdf;
                    let pdf_mean = sum(pdf) / 3.0f;
                    if (pdf_mean <= 0.0f) break;
                    weight *= ms.weight / pdf_mean;
                    path_pdf = pdf / pdf_mean;
                    if (ms.scattered) {
                        let wi = -rs.ray.direction;
                        let mi = SurfaceInteraction<float>::medium(rs.ray.origin + rs.ray.direction * ms.t);
                        [MaxIters(10)]
                        for (int i = 0; i < scene.sensor_count; i++) {
                            let sensor = scene.sensors[i];
                            let ls = sensor.sample_lens(mi, rng.next3());
                            if (!ls.valid) continue;
                            let phase = medium->eval_phase(wi, ls.direction);
                            Ray<float> visibility_ray = { mi.sp.position, 0.0f, ls.direction, ls.distance - 0.001f };
                            let tr = transmittance(scene, visibility_ray, medium, to_camera, camera_mask);
                            if (any(tr > 0.0f)) sensor.film().atomic_add(float4(power * weight * phase * tr * ls.weight, 0.0f), ls.coords);
                        }

                        if (rr_depth > 0 && depth > rr_depth) {
                            const float p = min(max(weight), 0.95f);
                            if (rng.next() >= p) break;
                            weight /= p;
                        }

                        let ps = medium->sample_phase(wi, rng.next2());
                        if (ps.pdf <= 0.0f) break;
                        weight *= ps.weight;
                        rs.ray = Ray<float>(mi.sp.position, 0.0f, ps.wo, rs.ray.tmax);

                        if (max_depth > 0 && depth >= max_depth) break;
                        continue;
                    }
                }

                if (hit.instance.is_none()) break;

                // Surface Interaction
                IShape<float> shape = scene.shapes[hit.instance.index()];
                SurfaceInteraction<float> si = shape.surface_interaction(rs.ray, hit.primitive, hit.attribute);

                // Null boundary
                if (bsdfs::is_null(shape.bsdf)) {
                    medium = shape.next_medium(si, rs.ray.direction, medium);
                    rs.ray.origin = si.sp.position;
                    rs.ray.tmin = 0.001f;
                    depth--;
                    continue;
                }
                if (any(si.sp.emission > 0.0f)) break; // emitters absorb

                // Connect to sensor
                if (!(hide_emitters && shape.is_emitter())) {
                    [MaxIters(10)]
                    for (int i = 0; i < scene.sensor_count; i++) {
                        let sensor = scene.sensors[i];
                        let ls = sensor.sample_lens(si, rng.next3());
                        if (!ls.valid) continue;
                        let wo_local = si.sp.frame.to_local(ls.direction);
                        if (!si.sides_agree(wo_local)) continue;
                        if (hide_backfaces && dot(wo_local, si.sp.geometric_normal) <= 0.0f) continue;
                        let bsdf_value = shape.bsdf->eval(si, wo_local) * shading_normal_correction(si, wo_local);
                        if (!any(bsdf_value > 0.0f)) continue;
                        Ray<float> visibility_ray = { si.sp.position, 0.001f, ls.direction, ls.distance - 0.001f };
                        let tr = transmittance(scene, visibility_ray, shape.next_medium(si, ls.direction, medium), to_camera, camera_mask);
                        if (any(tr > 0.0f)) sensor.film().atomic_add(float4(power * weight * bsdf_value * tr * ls.weight, 0.0f), ls.coords);
                    }
                }

                // Russian Roulette Path Termination
                if (rr_depth > 0 && depth > rr_depth) {
                    const float p = min(max(weight), 0.95f);
                    if (rng.next() >= p) break;
                    weight /= p;
                }

                // Next
                let sample = shape.bsdf->sample(si, rng.next3());
                if (sample.pdf <= 0.0f || !si.sides_agree(sample.wo)) break; // no valid direction
                weight *= sample.weight * shading_normal_correction(si, sample.wo);

                rs.ray = Ray<float>(si.sp.position, 0.001f, si.sp.frame.to_world(sample.wo), rs.ray.tmax);
                medium = shape.next_medium(si, rs.ray.direction, medium);

                if (max_depth > 0 && depth >= max_depth) break;
            }
        }

        // Directly visible emitters
        void add_visible_emitters(uint2 id, IScene<float> scene, inout IRandom<float> rng, uint32_t flags, uint32_t mask) {
            for (int i = 0; i < scene.sensor_count; i++) {
                let sensor = scene.sensors[i];
                if (any(id >= sensor.film().shape().xy)) continue;
                var cs = sensor.sample_ray(rng.next2(), Coord(id));
                if (!any(cs.weight > 0.0f)) continue;
                IMedium<float>* medium = sensor.medium;
                var tr = Spectrum<float>(1);
                var radiance = Spectrum<float>(0);
                for (uint j = 0; j < 64; j++) {
                    HitInfo hit = scene.intersect(cs.ray, flags, mask);
                    if (medium) tr *= medium->transmittance(cs.ray, hit.instance.is_none() ? cs.ray.tmax : hit.t);
                    if (hit.instance.is_none()) {
                        if (scene.environment_emitter) radiance += tr * scene.environment_emitter.evaluate_hit(cs.ray, hit);
                        break;
                    }
                    IShape<float> shape = scene.shapes[hit.instance.index()];
                    let si = shape.surface_interaction(cs.ray, hit.primitive, hit.attribute);
                    radiance += tr * si.sp.emission;
                    if (!bsdfs::is_null(shape.bsdf)) break;
                    medium = shape.next_medium(si, cs.ray.direction, medium);
                    cs.ray.origin = si.sp.position;
                    cs.ray.tmin = 0.001f;
                }
                if (any(radiance > 0.0f)) sensor.film().atomic_add(float4(cs.weight * radiance, 0.0f), int4(id, 0, 0));
            }
        }

        // Light that gets along the ray: passes Null boundaries, any other surface blocks it
        [Differentiable]
        Spectrum<float> transmittance(IScene<float> scene, Ray<float> ray, IMedium<float>* medium, uint32_t flags, uint32_t mask) {
            var tr = Spectrum<float>(1);
            for (uint i = 0; i < 64; i++) {
                if (!medium && scene.unoccluded(ray, flags, mask)) return tr;
                HitInfo hit = scene.intersect(ray, flags, mask);
                let t = hit.instance.is_none() ? ray.tmax : hit.t;
                if (medium) tr *= medium->transmittance(ray, t);
                if (hit.instance.is_none()) return tr;
                IShape<float> shape = scene.shapes[hit.instance.index()];
                if (!bsdfs::is_null(shape.bsdf)) return Spectrum<float>(0);
                let si = shape.surface_interaction(ray, hit.primitive, hit.attribute);
                medium = shape.next_medium(si, ray.direction, medium);
                ray = { si.sp.position, 0.001f, ray.direction, ray.tmax - t };
                if (ray.tmax <= ray.tmin) return tr;
            }
            return Spectrum<float>(0); // too many boundaries
        }
    };
};
