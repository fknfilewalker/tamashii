implementing tamashii;

namespace integrators {
    public struct Ptracer : IIntegrator {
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

            let emitter = scene.emitters[DiscreteDistribution::sample_evenly_spaced_range(0, scene.emitter_count - 1, rng.next())];
            let uv_pos = rng.next3();
            var rs = detach(emitter.sample_ray(uv_pos, rng.next2())); // light pose gradient via the first vertex
            rs.weight *= scene.emitter_count;

            // What the camera sees, by rays from it and by rays to it
            let camera_mask = hide_emitters ? HitMask::shapes : HitMask::all;
            let from_camera = hide_backfaces ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE;
            let to_camera = hide_backfaces ? RAY_FLAG_CULL_FRONT_FACING_TRIANGLES : RAY_FLAG_NONE;

            uint32_t depth = 0;
            [MaxIters(10)]
            while (true) {
                HitInfo hit = scene.intersect(rs.ray); depth++;
                if (hit.instance.is_none()) break;
                IShape<float> shape = scene.shapes[hit.instance.index()];
                SurfaceInteraction<float> si = shape.surface_interaction(rs.ray, hit.primitive, hit.attribute);
                if (any(si.sp.emission > 0.0f)) break; // emitters absorb

                // Emitter term: value 1, derivative wrt. the light's pose
                if (depth == 1) {
                    let w = emitters::evaluate_direction(emitter, si, uv_pos);
                    rs.weight *= select(w > 0.0f, w / detach(w), float3(1.0f));
                }

                // Connect to sensor
                [MaxIters(10)]
                for (int i = 0; i < scene.sensor_count; i++) {
                    let sensor = scene.sensors[i];
                    let ls = sensor.sample_lens(si, rng.next3());
                    if (ls.valid && !(hide_emitters && shape.is_emitter())) {
                        // Ray<float> visibilityRay = { si.sp.position, ray.tmin, ls.direction, ls.distance - 0.001f };
                        // if (scene.unoccluded(visibilityRay)) {
                            // let brdf = shape.bsdf->eval(si, si.sp.frame.to_local(ls.direction));
                            // sensor.film.atomic_add(v4<float>(spectrum * brdf * ls.weight, 1.0f), ls.coords);
                        // }
                        
                        // In order to get the sensor related part of the gradient resulting from connection ray movements within the pixel, 
                        // we would need to linearly distribute it on the sensor which requires 4 writes and is very noisy
                        // Instead we reparametize this part so that the connection ray stays fixed.
                        // Todo: Improve code structure (find cleaner solution)
                        let fixed_sensor_direction = detach(ls.direction);
                        let sensor_origin = detach(si.sp.position + ls.direction * ls.distance);
                        Ray<float> sensor_ray = Ray<float>(sensor_origin, rs.ray.tmin, -fixed_sensor_direction, ls.distance + 0.001f);
                        let sensor_target_si = shape.surface_intersection(sensor_ray, hit.primitive, false);
                        // The camera ray can meet the primitive before si (a sphere's near side hides its far
                        // side): si is then hidden, and the connection below would land on the nearer point.
                        if (length(detach(sensor_target_si.sp.position - si.sp.position)) > 1e-3f * detach(ls.distance)) continue;
                        let light_to_sensor = sensor_target_si.sp.position - rs.ray.origin;
                        Ray<float> connection_ray = Ray<float>(rs.ray.origin, rs.ray.tmin, normalize(light_to_sensor), length(light_to_sensor) + 0.001f);
                        let sensor_si = shape.surface_intersection(connection_ray, hit.primitive, false);

                        let sensor_distance = length(sensor_origin - sensor_si.sp.position);
                        Ray<float> visibility_ray = Ray<float>(sensor_si.sp.position, rs.ray.tmin, fixed_sensor_direction, sensor_distance - 0.001f);
                        let sensor_direction_local = sensor_si.sp.frame.to_local(fixed_sensor_direction);
                        if (hide_backfaces && dot(sensor_direction_local, sensor_si.sp.geometric_normal) <= 0.0f) continue;
                        if (!isnan(sensor_distance) && sides_agree(sensor_si, sensor_direction_local) && scene.unoccluded(visibility_ray, to_camera, camera_mask)) {
                            let light_jacobian = abs(sensor_si.wi.z) / length2(rs.ray.origin - sensor_si.sp.position);
                            let sensor_jacobian = abs(sensor_direction_local.z) * ls.weight;
                            let measure_jacobian = safe_div(light_jacobian, sensor_jacobian);
                            let reparam_weight = safe_div(measure_jacobian, detach(measure_jacobian));
                            let brdf = shape.bsdf->eval(sensor_si, sensor_direction_local) * shading_normal_correction(sensor_si, sensor_direction_local);
                            sensor.film().atomic_add(v4<float>(rs.weight * brdf * ls.weight * reparam_weight, 1.0f), ls.coords);
                        }
                    }
                }

                // Russian Roulette Path Termination
                if (rr_depth > 0 && depth > rr_depth) {
                    const float p = min(max(rs.weight), 0.95f);
                    if (rng.next() >= p || p == 0.0f) break;
                    rs.weight /= p; // pdf
                }

                let sample = shape.bsdf->sample(si, rng.next3());
                if (sample.pdf <= 0.0f || !sides_agree(si, sample.wo)) break; // no valid direction
                rs.weight *= sample.weight * shading_normal_correction(si, sample.wo);

                rs.ray = Ray<float>(si.sp.position, 0.001f, si.sp.frame.to_world(sample.wo), rs.ray.tmax); // tmin: not the emitter ray's

                if (shape.film) {
                    Ray<float> out_ray = Ray<float>(rs.ray.origin, rs.ray.tmin, -rs.ray.direction, rs.ray.tmax);
                    shape.store(float4(rs.weight, 1), out_ray, hit.primitive, si.sp.attribute);
                }

                if (max_depth > 0 && depth >= max_depth) break;
            };

            // Directly visible emitters: one camera ray per pixel
            if (hide_emitters) return;
            [MaxIters(10)]
            for (int i = 0; i < scene.sensor_count; i++) {
                let sensor = scene.sensors[i];
                if (any(id >= sensor.film().shape().xy)) continue;
                let cs = sensor.sample_ray(rng.next2(), Coord(id));
                HitInfo hit = scene.intersect(cs.ray, from_camera, camera_mask);
                var radiance = Spectrum<float>(0);
                if (hit.instance.is_none()) {
                    if (scene.environment_emitter) radiance = scene.environment_emitter.evaluate_hit(cs.ray, hit);
                } else {
                    radiance = scene.shapes[hit.instance.index()].surface_interaction(cs.ray, hit.primitive, hit.attribute).sp.emission;
                }
                if (any(radiance > 0.0f)) sensor.film().atomic_add(float4(cs.weight * radiance, 0.0f), int4(id, 0, 0));
            }
        }
    };
};
