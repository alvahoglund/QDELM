# Generates the data for the mechanism tests. Plot it with Scripts/mechanism_plots.jl.
#
# Runtime scales as (number of points) x nbr_samples. The defaults below are deliberately
# modest so the whole file runs in a few minutes at res = 2; raise nbr_samples once a
# result looks interesting.

includet("..\\Core\\singular_values_multiplexing.jl")
includet("..\\Core\\mechanism.jl")
using JLD2

nbr_samples = 30
t_func = () -> 100
msf = QDELM.ChargeMeasurements01
noise_model = QDELM.ShotNoise
b = 0.0147

## ---- Test A1: is the t_so = 0 blind spot the symmetry-forbidden subspace? ----
# Dense near zero: the interesting behaviour is the symmetry breaking, not the saturation.
t_so_range = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
@time symmetry = symmetry_sweep(t_so_range; nbr_dots_res = 2, qn_res = 1, nbr_samples)

println("t_so = 0 : $(symmetry[1].n_null) null directions " *
        "(spin blindness predicts 10), invariant weight = " *
        "$(round(symmetry[1].invariant_weight, sigdigits = 3)) (predicts ~0)")

## ---- Test A2: which observables are lost, as each parameter is swept ----
# Same three parameters as the mechanism-A panels of the main figure.
weights_t_so = weight_sweep(10 .^ range(-3, 0, length = 10), :t_so;
    nbr_dots_res = 2, qn_res = 1, nbr_samples)
weights_t = weight_sweep(10 .^ range(-1, 1.2, length = 10), :t;
    nbr_dots_res = 2, qn_res = 1, nbr_samples)
weights_ϵb = weight_sweep([[0, 0, p] for p in 10 .^ range(-1, 1.2, length = 10)], :ϵb;
    nbr_dots_res = 2, qn_res = 1, nbr_samples)

## ---- Test A3: is it really a ratio? ----
# Flat in λ along a ray  <=>  σ_min depends on (t_so, t) only through t_so/t.
directions = [(0.01, 1.0), (0.1, 1.0), (0.5, 1.0)]
rays = ray_sweep(10 .^ range(-1, 1, length = 9), directions;
    nbr_dots_res = 2, qn_res = 1, nbr_samples)

## ---- Test B: superexchange, σ_min ∝ t² at fixed large U ----
superexchange = scaling_sweep(10 .^ range(-1, 0.5, length = 9);
    nbr_dots_res = 2, qn_res = 2, u_intra = 150.0, nbr_samples)
println("superexchange log-log slope = $(round(superexchange.slope, digits = 2)) " *
        "(t²/U predicts 2.0)")

## ---- Save ----
save("SingularValues\\Data\\mechanism.jld2",
    "symmetry", symmetry, "t_so_range", t_so_range,
    "weights_t_so", weights_t_so, "weights_t", weights_t, "weights_ϵb", weights_ϵb,
    "rays", rays, "directions", directions,
    "superexchange", superexchange,
    "class_names", CLASS_NAMES,
    "nbr_samples", nbr_samples, "t_func", t_func,
    "noise_model", noise_model, "msf", msf, "b", b)
