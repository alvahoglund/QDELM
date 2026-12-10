# Plots the sharp cut from Scripts/crossing_cut_data.jl: one column per qn, three rows
# sharing the ϵb axis.
#   top     σ_min of the time-ensemble average
#   middle  spin mixing of the reservoir spectrum (peaks = anticrossings opened by t_so)
#   bottom  reservoir level diagram, levels coloured by ⟨S_z⟩
# Dashed lines mark the anticrossings found from the spin mixing. The level-crossing
# picture holds if every σ_min peak sits on a dashed line and there are no others.

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie, JLD2, Statistics

d = load("SingularValues\\Data\\crossing_cut.jld2")
B_range, settings = d["B_range"], sort(d["settings"])
row = 1                                  # which t_so to show; see d["t_so_values"]
cut = d["cuts"][row]
t_so = d["t_so_values"][row]

"Interior local maxima that stand more than `contrast` times above the median."
function peaks(y; contrast = 3.0)
    floor = contrast * median(y)
    return [k
            for k in 2:(length(y) - 1)
            if y[k] > y[k - 1] && y[k] ≥ y[k + 1] && y[k] > floor]
end

fig = Figure(size = (1000, 820))
Label(fig[0, 1:2],
    "Sharp cut: t = $(d["t_hop"]), u_intra = $(d["u_intra"]), " *
    "t_so = $t_so (time ensemble, no parameter disorder)",
    fontsize = 18)
for (n, s) in enumerate(settings)
    c = cut[s]
    crossings = B_range[peaks(c.mixing)]

    ax1 = Axis(fig[1, n], xscale = log10, yscale = log10, ylabel = "σ_min",
        title = "qn = $(s[2])")
    scatterlines!(ax1, B_range, max.(c.sv_min, 1e-12), markersize = 4)
    sv_peaks = peaks(c.sv_min; contrast = 1.0)
    scatter!(ax1, B_range[sv_peaks], c.sv_min[sv_peaks], color = :red, markersize = 9)

    ax2 = Axis(fig[2, n], xscale = log10, yscale = log10,
        ylabel = "reservoir spin mixing")
    lines!(ax2, B_range, max.(c.mixing, 1e-14), color = :black)

    ax3 = Axis(fig[3, n], xscale = log10, xlabel = "ϵb (z component)",
        ylabel = "reservoir energy")
    for k in axes(c.energies, 1)
        scatter!(ax3, B_range, c.energies[k, :], color = c.sz[k, :],
            colormap = :balance, colorrange = (-1, 1), markersize = 3)
    end

    for ax in (ax1, ax2, ax3)
        vlines!(ax, crossings, color = (:grey, 0.7), linestyle = :dash)
        xlims!(ax, extrema(B_range)...)
    end
    linkxaxes!(ax1, ax2, ax3)
    hidexdecorations!(ax1, grid = false)
    hidexdecorations!(ax2, grid = false)

    println("qn = $(s[2]): anticrossings at ϵb ≈ ",
        join(round.(crossings, sigdigits = 3), ", "),
        "   σ_min peaks at ϵb ≈ ", join(round.(B_range[sv_peaks], sigdigits = 3), ", "))
end
Colorbar(fig[3, 3], colormap = :balance, limits = (-1, 1), label = "⟨S_z⟩", width = 12)
fig

#save("Figures\\crossing_cut.png", fig)
