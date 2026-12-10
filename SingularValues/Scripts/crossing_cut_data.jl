# Sharp 1D cut through the reservoir level crossings: σ_min against ϵb at fixed,
# deterministic t, together with the reservoir level diagram. Plot with
# Scripts/crossing_cut_plots.jl.
#
# Unlike the random-parameter sweeps, the Hamiltonian here is the same in every sample,
# so every sample crosses at exactly the same ϵb. The ensemble is over the evolution time
# instead (t_func draws T per sample), which dephases the dynamics without smearing the
# spectrum. This separates the two readings of the qn = 2 ridge:
#   peak survives here       =>  each sample is individually resonant at the crossing
#   peak collapses to a step =>  the ridge came from averaging singlet- and triplet-start
#                                samples in the random-t ensemble
#
# Expected crossings at t = 1, u_intra = 10.5 (u_inter shifts the exchange a little, so
# the level diagram, not these numbers, is the reference):
#   qn = 1: orbital vs Zeeman, ϵb ≈ 2t = 2
#   qn = 2: singlet vs polarised triplet, ϵb ≈ 4t²/U ≈ 0.4; triplet vs double occupancy,
#           ϵb ≈ U ≈ 10.5

includet("..\\Core\\singular_values_multiplexing.jl")
includet("..\\Core\\mechanism.jl")     # sharp_param_functions
using JLD2

settings = [(2, 1), (2, 2)]
t_hop = 1.0
u_intra = 10.5
nbr_samples = 30                       # evolution times per point
t_func = () -> rand(100:200)
msf = QDELM.ChargeMeasurements01
noise_model = QDELM.ShotNoise
b = 0.0147

# Anticrossing width is ~t_so, so t_so must be large enough for the peaks to span a few
# grid points (log step here ≈ 1.8%). Add values to this list for the width-vs-t_so test.
t_so_values = [0.01, 0.1, 0.5, 1.0]
B_range = 10 .^ range(-1, log10(15), length = 120)

function pf(B, t_so)
    sharp_param_functions(; t = t_hop, t_so, u_intra, ϵb = [0, 0, B],
        ϵ_res_disorder = 0.0)
end

println("$(length(B_range)) x $(length(settings)) x $(length(t_so_values)) points, " *
        "$nbr_samples evolution times each")

cuts = map(t_so_values) do t_so
    Dict(map(settings) do s
        @time sv_min = [minimum(singular_values_fromG(get_ensemble_average(;
                            nbr_dots_res = s[1], qn_res = s[2],
                            ham_param_funcs = pf(B, t_so), nbr_samples, t_func,
                            noise_model, msf, b)))
                        for B in B_range]
        levels = [reservoir_levels(; nbr_dots_res = s[1], qn_res = s[2],
                      ham_param_funcs = pf(B, t_so)) for B in B_range]
        println("  t_so = $t_so, res=$(s[1]) qn=$(s[2]) done")
        s => (sv_min = sv_min,
            energies = stack(l.energies for l in levels),   # [level, B]
            sz = stack(l.sz for l in levels),
            mixing = [l.mixing for l in levels])
    end)
end

save("SingularValues\\Data\\crossing_cut.jld2",
    "cuts", cuts, "t_so_values", t_so_values, "B_range", collect(B_range),
    "settings", settings, "t_hop", t_hop, "u_intra", u_intra,
    "nbr_samples", nbr_samples, "noise_model", noise_model, "msf", msf, "b", b)
