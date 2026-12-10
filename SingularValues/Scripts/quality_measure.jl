# Turns the smallest singular value into the quantity a reader cares about: how many
# multiplexed measurements are needed, and whether σ_min is a fair summary of quality.
#
# Reads the existing sv_list_setting_*.jld2 files - no new sweeps needed.

includet("..\\Core\\singular_values_multiplexing.jl")
includet("..\\Core\\quality_measure.jl")
using CairoMakie, JLD2, Statistics

b = 0.0147
palette(i) = Makie.wong_colors()[mod1(i, 7)]

sweeps = [("Varying SO", "sv_list_setting_so"), ("Varying t", "sv_list_setting_t"),
    ("Varying u_intra", "sv_list_setting_u_intra"),
    ("Varying u_inter", "sv_list_setting_u_inter"),
    ("Varying ϵ", "sv_list_setting_ϵ"), ("Varying ϵb", "sv_list_setting_ϵb")]

data = Dict(name => load("SingularValues\\Data\\$key.jld2", key) for (name, key) in sweeps)
parameter_range = load("SingularValues\\Data\\sv_list_setting_so.jld2", "parameter_range")
settings = sort(collect(keys(first(values(data)))))

## ============ Figure 1: the same sweeps, in measurements ============
# M* = 1/(b σ_min²): multiplexed maps needed to halve the variance on the hardest
# direction. Same data as the σ_min figure, on an axis with an operational meaning.

figM = Figure(size = (900, 620))
Label(figM[0, 1:2],
    "Measurements needed to halve the error on the hardest direction", fontsize = 19)
for (n, (name, _)) in enumerate(sweeps)
    ax = Axis(figM[cld(n, 2), mod1(n, 2)], title = name, yscale = log10,
        xlabel = "Hamiltonian parameter", ylabel = "M*  (multiplexed maps)")
    for (i, setting) in enumerate(settings)
        # stored shape is [point][repeat][sv]
        Ms = [median([measurements_needed(minimum(sv), b) for sv in reps])
              for reps in data[name][setting]]
        lo = [quantile([measurements_needed(minimum(sv), b) for sv in reps], 0.25)
              for reps in data[name][setting]]
        hi = [quantile([measurements_needed(minimum(sv), b) for sv in reps], 0.75)
              for reps in data[name][setting]]
        finite = isfinite.(Ms)
        band!(ax, parameter_range[finite], lo[finite], hi[finite], color = (palette(i), 0.2))
        scatterlines!(ax, parameter_range[finite], Ms[finite], color = palette(i),
            label = "res = $(setting[1]), qn = $(setting[2])")
    end
    n == 1 && axislegend(ax, position = :rt, labelsize = 9)
end
figM

## ============ Figure 2: is σ_min a fair summary? ============
# Two checks a referee is entitled to ask about a worst-case figure of merit.

all_sv = [median_sv(reps) for d in values(data) for setting in settings
          for reps in d[setting]]
M_range = 10 .^ range(0, 10, length = 40)

fig2 = Figure(size = (950, 380))
Label(fig2[0, 1:2], "Is σ_min a fair summary of reconstruction quality?", fontsize = 19)

ax = Axis(fig2[1, 1], xscale = log10, xlabel = "M  (multiplexed maps)",
    ylabel = "Worst direction's share of total MSE",
    title = "σ_min dominates the error only above a budget")
frac = [median([worst_mse_fraction(sv, b; M = M) for sv in all_sv]) for M in M_range]
flo = [quantile([worst_mse_fraction(sv, b; M = M) for sv in all_sv], 0.1) for M in M_range]
fhi = [quantile([worst_mse_fraction(sv, b; M = M) for sv in all_sv], 0.9) for M in M_range]
band!(ax, M_range, flo, fhi, color = (palette(1), 0.2))
lines!(ax, M_range, frac, color = palette(1))
hlines!(ax, [1 / 15], color = :grey, linestyle = :dash)
text!(ax, 1.5, 1 / 15, text = "1/15 = no direction singled out",
    align = (:left, :bottom), color = :grey, fontsize = 10)

ax = Axis(fig2[1, 2], xscale = log10, xlabel = "M  (multiplexed maps)",
    ylabel = "Spearman(σ_min, total MSE)",
    title = "Does σ_min rank settings like the full MSE?", limits = (nothing, (-1.05, 0.2)))
for (i, (name, _)) in enumerate(sweeps)
    pts = [median_sv(reps) for setting in settings for reps in data[name][setting]]
    ρ = [sigma_min_rank_agreement(pts, b; M = M) for M in M_range]
    lines!(ax, M_range, ρ, color = palette(i), label = name)
end
hlines!(ax, [-1], color = :grey, linestyle = :dash)
axislegend(ax, position = :rt, labelsize = 8, nbanks = 2)
fig2

## ---- Numbers for the text ----
println("prior b = $b, so a single map leaves the worst direction at ",
    round(100 * median([worst_mse(sv, b; M = 1) for sv in all_sv]) / b, digits = 3),
    "% of the prior variance")
for (name, _) in sweeps
    Ms = [measurements_needed(minimum(median_sv(reps)), b)
          for setting in settings for reps in data[name][setting]]
    Ms = filter(isfinite, Ms)
    println(rpad(name, 16), " M* range: ",
        round(minimum(Ms), sigdigits = 2), " .. ", round(maximum(Ms), sigdigits = 2))
end

save("Figures\\quality_measurements_needed.png", figM)
save("Figures\\quality_sigma_min_validity.png", fig2)
