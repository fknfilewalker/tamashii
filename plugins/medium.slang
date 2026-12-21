implementing tamashii;

public struct MediumSample<Real : floating_point> : IDifferentiable {
    public Real t;                // distance to the scattering, or t_max when the ray got through
    public Spectrum<Real> weight; // Tr * sigma_s when scattered, Tr when not
    public Spectrum<Real> pdf;    // of t when each channel samples it (spectral MIS), detached
    public bool scattered;
};

public struct PhaseSample<Real : floating_point> : IDifferentiable {
    public v3<Real> wo;
    public Real weight; // phase / pdf
    public Real pdf;
};

// World space directions; wi points back along the incoming ray, as for bsdfs
[anyValueSize(settings::medium_interface_size)]
public dyn interface IMedium<Real : floating_point> {
    /* Samples a scattering distance along the ray, before t_max, by one channel's extinction */
    [Differentiable] public MediumSample<Real> sample_distance(Ray<Real> ray, Real t_max, no_diff uint channel, no_diff Real u);
    /* Transmittance from the ray's origin to t */
    [Differentiable] public Spectrum<Real> transmittance(Ray<Real> ray, Real t);
    /* Phase function, also its pdf */
    [Differentiable] public Real eval_phase(v3<Real> wi, v3<Real> wo);
    [Differentiable] public PhaseSample<Real> sample_phase(v3<Real> wi, no_diff v2<Real> u);
};
