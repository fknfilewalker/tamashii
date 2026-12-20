implementing tamashii;

public struct BsdfSample<Real : floating_point> : IDifferentiable {
    public vector<Real, 3> wo;
    public Real wo_pdf; // only for current outgoing direction, does not consider mixed/layered bsdf
    public Spectrum<Real> weight;
    public Real pdf;
    public bool delta;
};

// in z frame
[anyValueSize(settings::bsdf_interface_size)]
public dyn interface IBsdf<Real : floating_point> {
    [Differentiable] public Spectrum<Real> get_reflectance(SurfaceInteraction<Real> si);

    [Differentiable] public BsdfSample<Real> sample(SurfaceInteraction<Real> si, no_diff vector<Real, 3> uvw);
    [Differentiable] public Spectrum<Real> eval(SurfaceInteraction<Real> si, vector<Real, 3> wo);
    [Differentiable] public Real pdf(SurfaceInteraction<Real> si, vector<Real, 3> wo);
};

// Shading normals make the BSDF non-symmetric. Multiply bsdf eval/sample weights by this when
// transporting importance (light tracing); 1 for flat shading (Veach 1997, Eq. 5.19)
[Differentiable]
public Real shading_normal_correction<Real : floating_point>(SurfaceInteraction<Real> si, vector<Real, 3> wo) {
    let ng = si.sp.geometric_normal;
    return safe_div(abs(si.wi.z) * abs(dot(wo, ng)), abs(dot(si.wi, ng)) * abs(wo.z));
}

// Shading normals put some directions on opposite sides of the shading and the geometric surface:
// paths through them leak light through walls
public bool sides_agree<Real : floating_point>(SurfaceInteraction<Real> si, vector<Real, 3> wo) {
    let ng = si.sp.geometric_normal;
    return dot(wo, ng) * ng.z * wo.z > Real(0); // ng.z < 0 when hit from the back
}
