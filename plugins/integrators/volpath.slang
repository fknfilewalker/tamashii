implementing tamashii;

namespace integrators {
    public struct VolPath : IIntegrator {
        i32 max_depth;
        i32 rr_depth;
        b32 emitter_samples;
        MIS mis;
        b32 hide_emitters;
        b32 hide_backfaces;

        public __init(i32 max_depth = 0, i32 rr_depth = 3, bool emitter_samples = false, MIS mis = MIS::Power, bool hide_emitters = false, bool hide_backfaces = false) {
            this.max_depth = max_depth;
            this.rr_depth = rr_depth;
            this.emitter_samples = emitter_samples;
            this.mis = mis;
            this.hide_emitters = hide_emitters;
            this.hide_backfaces = hide_backfaces;
        }

        [Differentiable]
        public void sample(uint2 id, IScene<float> scene, inout IRandom<float> rng) {
            var spectrum = Spectrum<float>(0);

            let sensor = scene.sensors[DiscreteDistribution::sample_evenly_spaced_range(0, scene.sensor_count - 1, rng.next())];
            if (any(id >= sensor.film().shape().xy)) return;

            var rs = sensor.sample_ray(rng.next2(), Coord(id));
            rs.weight *= scene.sensor_count;
            IMedium<float>* medium = sensor.medium;
            // Spectral MIS over whole paths: one channel samples every distance, the throughput is divided by
            // the mean of the channels' path pdfs (kept normalized to mean 1)
            let hero = DiscreteDistribution::sample_evenly_spaced_range(0u, 2u, rng.next());
            var path_pdf = Spectrum<float>(1);

            let nee = emitter_samples && scene.emitter_count > 0;
            let emitter_choice_pdf = DiscreteDistribution::pdf_evenly_spaced_range<float>(scene.emitter_count);

            float prev_bsdf_pdf = 1.0f; // Store the previous direction pdf (MIS)
            bool prev_bsdf_delta = true; // Suppress MIS on the primary ray
            SurfaceInteraction<float> prev_si = {{}}; // last scattering, on a surface or in a medium

            uint32_t depth = 0;
            [MaxIters(10)]
            while (true) {
                let rflags = hide_backfaces && depth == 0 ? RAY_FLAG_CULL_BACK_FACING_TRIANGLES : RAY_FLAG_NONE;
                HitInfo hit = scene.intersect(rs.ray, rflags, hide_emitters && depth == 0 ? HitMask::shapes : HitMask::all); depth++;

                // Medium: scatter before the surface, or pass through to it
                if (medium) {
                    let ms = medium->sample_distance(rs.ray, hit.instance.is_none() ? rs.ray.tmax : hit.t, hero, rng.next());
                    let pdf = path_pdf * ms.pdf;
                    let pdf_mean = sum(pdf) / 3.0f;
                    if (pdf_mean <= 0.0f) break;
                    rs.weight *= ms.weight / pdf_mean;
                    path_pdf = pdf / pdf_mean;
                    if (ms.scattered) {
                        if (rr_depth > 0 && depth > rr_depth) {
                            const float p = min(max(rs.weight), 0.95f);
                            if (rng.next() >= p) break;
                            rs.weight /= p;
                        }

                        let wi = -rs.ray.direction;
                        let mi = SurfaceInteraction<float>::medium(rs.ray.origin + rs.ray.direction * ms.t);
                        if (nee) {
                            let emitter = scene.emitters[DiscreteDistribution::sample_evenly_spaced_range(0, scene.emitter_count - 1, rng.next())];
                            let sample = emitter.sample_direction(mi, rng.next3());
                            let emitter_pdf = emitter_choice_pdf * sample.pdf;
                            if (emitter_pdf > 0.0f && any(sample.sp.emission > 0.0f)) {
                                let phase = medium->eval_phase(wi, sample.direction);
                                Ray<float> shadowRay = { mi.sp.position, 0.0f, sample.direction, sample.distance - 0.001f };
                                let tr = transmittance(scene, shadowRay, medium);
                                let weight = select(sample.delta, 1.0f, mis(emitter_pdf, phase));
                                spectrum += rs.weight * sample.sp.emission * phase * tr * weight / emitter_pdf;
                            }
                        }

                        let ps = medium->sample_phase(wi, rng.next2());
                        if (ps.pdf <= 0.0f) break;
                        rs.weight *= ps.weight;
                        prev_bsdf_pdf = ps.pdf;
                        prev_bsdf_delta = false;
                        prev_si = mi;
                        rs.ray = Ray<float>(mi.sp.position, 0.0f, ps.wo, rs.ray.tmax);

                        if (max_depth > 0 && depth >= max_depth) break;
                        continue;
                    }
                }

                // Miss/Env Map
                if (hit.instance.is_none()) {
                    if (scene.environment_emitter && !(hide_emitters && depth == 1)) {
                        let radiance = scene.environment_emitter.evaluate_hit(rs.ray, hit);
                        float weight = 1.0f;
                        if (nee && !prev_bsdf_delta) {
                            DirectionSample<float> ds = { {}, rs.ray.direction };
                            let emitter_pdf = scene.environment_emitter->pdf_direction(prev_si, ds) * emitter_choice_pdf;
                            weight = mis(prev_bsdf_pdf, emitter_pdf);
                        }
                        spectrum += rs.weight * radiance * weight;
                    }
                    break;
                }

                // Surface Interaction
                IShape<float> shape = scene.shapes[hit.instance.index()];
                SurfaceInteraction<float> si = shape.surface_interaction(rs.ray, hit.primitive, hit.attribute);
                let boundary = bsdfs::is_null(shape.bsdf); // light passes it, also when it emits
                if (any(si.sp.emission > 0.0f)) {
                    float weight = 1.0f;
                    if (nee && !prev_bsdf_delta) {
                        // from the last scattering: Null boundaries may lie in between
                        let distance = length(si.sp.position - prev_si.sp.position);
                        DirectionSample<float> ds = { si.sp, rs.ray.direction, distance };
                        let emitter_pdf = shape.pdf_direction(prev_si, ds) * emitter_choice_pdf;
                        weight = mis(prev_bsdf_pdf, emitter_pdf);
                    }
                    spectrum += rs.weight * si.sp.emission * weight;
                    if (!boundary) break;
                }

                // Null boundary: not a scattering, depth and MIS state stay
                if (boundary) {
                    medium = shape.next_medium(si, rs.ray.direction, medium);
                    rs.ray.origin = si.sp.position;
                    rs.ray.tmin = 0.001f;
                    depth--;
                    continue;
                }

                // Russian Roulette Path Termination
                if (rr_depth > 0 && depth > rr_depth) {
                    const float p = min(max(rs.weight), 0.95f);
                    if (rng.next() >= p) break;
                    rs.weight /= p;
                }

                // Next Event Estimation
                if (nee) {
                    let emitter = scene.emitters[DiscreteDistribution::sample_evenly_spaced_range(0, scene.emitter_count - 1, rng.next())];
                    let sample = emitter.sample_direction(si, rng.next3());
                    let emitter_pdf = emitter_choice_pdf * sample.pdf;
                    if (emitter_pdf > 0.0f) {
                        Ray<float> shadowRay = { si.sp.position, 0.001f, sample.direction, sample.distance - 0.001f };
                        let wo_local = si.sp.frame.to_local(sample.direction);
                        if (si.sides_agree(wo_local) && any(sample.sp.emission > 0.0f)) {
                            let bsdf_value = shape.bsdf->eval(si, wo_local);
                            if (any(bsdf_value > 0.0f)) {
                                let tr = transmittance(scene, shadowRay, shape.next_medium(si, sample.direction, medium));
                                let weight = select(sample.delta, 1.0f, mis(emitter_pdf, shape.bsdf->pdf(si, wo_local)));
                                spectrum += rs.weight * sample.sp.emission * bsdf_value * tr * weight / emitter_pdf;
                            }
                        }
                    }
                }

                // Next
                let sample = shape.bsdf->sample(si, rng.next3());
                if (sample.pdf <= 0.0f || !si.sides_agree(sample.wo)) break; // no valid direction
                rs.weight *= sample.weight;

                prev_bsdf_pdf = sample.pdf;
                prev_bsdf_delta = sample.delta;
                prev_si = si;

                rs.ray = Ray<float>(si.sp.position, 0.001f, si.sp.frame.to_world(sample.wo), rs.ray.tmax); // tmin: not the near plane
                medium = shape.next_medium(si, rs.ray.direction, medium);

                if (max_depth > 0 && depth >= max_depth) break;
            }
            sensor.film().add(float4(spectrum, 1), int4(id, 0, 0));
        }

        // Light that gets along the ray: passes Null boundaries, any other surface blocks it
        [Differentiable]
        Spectrum<float> transmittance(IScene<float> scene, Ray<float> ray, IMedium<float>* medium) {
            var tr = Spectrum<float>(1);
            for (uint i = 0; i < 64; i++) {
                if (!medium && scene.unoccluded(ray)) return tr;
                HitInfo hit = scene.intersect(ray);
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
