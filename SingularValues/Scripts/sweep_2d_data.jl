# 2D sweep of t against the magnetic field ϵb = [0, 0, B], repeated for several spin-orbit
# strengths, for res = 2 at qn = 1 and qn = 2. Value is the smallest singular value of the
# ensemble average. Plot with Scripts/sweep_2d_plots.jl.
#
# Tests whether the peak in t is an anticrossing between Zeeman-split levels, opened by
# spin-orbit coupling. If it is, the ridge of maximal σ_min follows t ∝ B (a diagonal in
# this log-log map) at the SAME position for every t_so, and only its width grows with
# t_so. A ridge that moves with t_so rules that picture out.
#
# Cost = n_t * n_B * n_settings * n_t_so ensemble averages. Progress is printed row by row.

includet("..\\Core\\singular_values_multiplexing.jl")
using JLD2

settings = [(2, 0), (2, 1), (2, 2)]
nbr_samples_mean = 200
nbr_samples_median = 10
t_func = () -> 100
msf = QDELM.ChargeMeasurements01
noise_model = QDELM.ShotNoise
b = 0.0147

# Log-spaced on both axes, so a resonance t ∝ B appears as a straight diagonal.
t_range = 10 .^ range(-1, log10(15), length = 50)
B_range = 10 .^ range(-1, log10(15), length = 50)

# Passed as random_param_functions(t_so = v), i.e. t_so ~ U[0, 0.1 v] per bond.
# v = 1 is the default used in every other figure.
t_so_values = [0.1]

# Passed as random_param_functions(u_intra = p), i.e. u_intra = 10 p + U[0, 1].
# p = 1 is the default. Setting p = 2 (u_intra ≈ 20.5 instead of ≈ 10.5) tests the
# level-crossing picture: the qn = 2 ridge (singlet-triplet, ϵb ≈ 4t²/U) should move to
# √1.95 ≈ 1.4x larger t, the qn = 1 ridge (orbital crossing, ϵb ≈ 2t) should not move.
# Non-default values are saved to their own file, so the p = 1 data is kept.
u_intra_param = 1.0
data_name = u_intra_param == 1 ? "sweep_2d_t_eb_tso" : "sweep_2d_t_eb_tso_U$(u_intra_param)"

println("$(length(t_range)) x $(length(B_range)) x $(length(settings)) x " *
        "$(length(t_so_values)) = " *
        "$(length(t_range) * length(B_range) * length(settings) * length(t_so_values)) " *
        "ensemble averages")

# t is the upper bound of the per-bond U[0, t] draw, as in the 1D panels. The field is
# deterministic and uniform; every other parameter keeps its random_param_functions default.
sv_min_by_tso = map(t_so_values) do t_so
    println("t_so = $t_so")
    @time sweep = get_ensemble_average_sv_2d(;
        settings, x_range = t_range, y_range = B_range,
        param_func = (t, B) -> QDELM.random_param_functions(;
            t, t_so, u_intra = u_intra_param, ϵb = [0, 0, B]),
        nbr_samples_mean, nbr_samples_median, t_func, noise_model, msf, b)
    sweep.sv_min
end

save("SingularValues\\Data\\$data_name.jld2",
    "sv_min_by_tso", sv_min_by_tso, "t_so_values", t_so_values,
    "u_intra_param", u_intra_param,
    "x_range", collect(t_range), "y_range", collect(B_range),
    "x_label", "t", "y_label", "ϵb (z component)",
    "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "msf", msf, "b", b)
