# Avoided crossings in the reservoir on its own, for any number of dots as laid out by
# generate_grid (2 = a double dot, 3 = an L-shaped chain, 4 = a 2x2 plaquette), with sharp
# parameters (equal_param_functions: ϵ = 0, u_inter = 0, uniform t and t_so). The
# nbr_dots = 2 case is Scripts/two_dot_crossing.jl. Field and energies are in units of t,
# on a log field axis like the 2D σ_min maps.
#
# One electron. The Hamiltonian depends only on
#   x = ϵb/t      how far the field is from a crossing
#   λ = t_so/t    how strongly spin-orbit couples the crossing levels
# The orbitals ε_a of the dots are each split by ϵb, so the ↑ level of a lower orbital
# meets the ↓ level of a higher one at ϵb = ε_b - ε_a (dashed lines; 2t for two dots,
# √2 t and 2√2 t for the three-dot chain, 2t and 4t for the plaquette). These positions
# do not depend on t, so the varying-t curves collapse.
#
# More electrons. Double occupancy costs U, so at half filling the low levels are spin
# states split by the exchange J ≈ 4t²/U, and crossings sit at ϵb ~ J, i.e. ϵb/t ~ 4t/U:
# they move with t, and the varying-t curves do not collapse. Dashed lines: fields where
# the t_so = 0 ground state changes ⟨S_z⟩. Crossings involving doubly occupied states
# appear near ϵb ~ U.
#
# Columns: spectrum (t_so = 0 dashed grey, t_so > 0 coloured by ⟨S_z⟩); zoom on the first
# crossing; largest Var(S_z) among the levels for several t_so at t = 1; the same for
# several t at fixed t_so/t.

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie

nbr_dots = 4
U = 10.0
λ_spectrum = 0.05                    # t_so/t in the spectrum panels
λ_values = [0.02, 0.05, 0.1]         # t_so/t, third column (t = 1)
t_values = [0.5, 1.0, 2.0]           # fourth column, at t_so/t = λ_spectrum
x_range = 10 .^ range(log10(0.05), log10(15), length = 400)   # ϵb/t
fillings = (1, 2, nbr_dots)
sz_cmap = cgrad([:royalblue, :grey30, :firebrick])

function level(qn, t, t_so, B)
    reservoir_levels(; nbr_dots_res = nbr_dots, qn_res = qn,
        ham_param_funcs = QDELM.equal_param_functions(;
            t, u_intra = U, t_so, ϵb = [0, 0, B]))
end

"Energy origin: mean level for one electron, ground state at zero field otherwise."
function energy_ref(qn, t)
    E = level(qn, t, 0.0, 0.0).energies
    return qn == 1 ? sum(E) / length(E) : E[1]
end

"""
Crossing fields ϵb/t at t = 1. One electron: differences of the orbital energies (the
zero-field levels, each doubly degenerate). More electrons: fields where the t_so = 0
ground state changes ⟨S_z⟩, found on a fine grid.
"""
function crossings(qn)
    if qn == 1
        ε = level(1, 1.0, 0.0, 0.0).energies[1:2:end]
        return sort(unique(round.([b - a for a in ε for b in ε if b > a + 1e-9], digits = 6)))
    end
    xs = 10 .^ range(log10(first(x_range)), log10(last(x_range)), length = 2000)
    gs = [level(qn, 1.0, 0.0, x).sz[1] for x in xs]
    return [sqrt(xs[i] * xs[i + 1])
            for i in 1:(length(xs) - 1) if abs(gs[i + 1] - gs[i]) > 0.5]
end

"""
Zoom window on crossing xc: a factor 1.25 either side in ϵb/t, energies centred on the
closest pair of t_so = 0 levels whose ⟨S_z⟩ differ by one (the pair t_so couples).
"""
function zoom_window(qn, xc)
    l = level(qn, 1.0, 0.0, xc)
    E = l.energies .- energy_ref(qn, 1.0)
    pairs = [(i, j) for i in eachindex(E) for j in (i + 1):length(E)
             if abs(abs(l.sz[i] - l.sz[j]) - 1) < 0.1]
    i, j = pairs[argmin([abs(E[i] - E[j]) for (i, j) in pairs])]
    Ec, h = (E[i] + E[j]) / 2, 0.3 * xc
    return (xc / 1.25, xc * 1.25), (Ec - h, Ec + h)
end

"Levels at t = 1 in units of t: t_so = 0 as dashed grey lines, t_so > 0 coloured by ⟨S_z⟩."
function plot_spectrum!(ax, qn, xs)
    E0 = energy_ref(qn, 1.0)
    for (t_so, coloured) in ((0.0, false), (λ_spectrum, true))
        lv = [level(qn, 1.0, t_so, x) for x in xs]
        for k in eachindex(lv[1].energies)
            Es = [l.energies[k] - E0 for l in lv]
            if coloured
                scatter!(ax, xs, Es, color = [l.sz[k] for l in lv],
                    colormap = sz_cmap, colorrange = (-qn / 2, qn / 2), markersize = 3)
            else
                lines!(ax, xs, Es, color = (:grey, 0.6), linestyle = :dash)
            end
        end
    end
end

"Largest Var(S_z) among the levels along the ϵb/t axis."
max_var(qn, t, t_so) = [maximum(level(qn, t, t_so, x * t).var) for x in x_range]

fig = Figure(size = (1800, 280 + 270 * length(fillings)))
Label(
    fig[0, 1:4], "Avoided crossings in the reservoir alone, $nbr_dots dots, u_intra = $U",
    fontsize = 19)
for (r, qn) in enumerate(fillings)
    name = qn == 1 ? "one electron" :
           qn == nbr_dots ? "half filling ($qn electrons)" : "$qn electrons"
    xcs = crossings(qn)
    println(name, ": crossings at ϵb/t ≈ ", join(round.(xcs, digits = 3), ", "))

    # Spectrum at t = 1
    ax1 = Axis(fig[r, 1], xscale = log10, xlabel = "ϵb / t", ylabel = "(E - E_ref) / t",
        title = "$name,  t_so/t = $λ_spectrum" * (qn == 1 ? "" : ",  U/t = $U"))
    plot_spectrum!(ax1, qn, x_range)

    # Zoom on the first crossing
    (xlo, xhi), (ylo, yhi) = zoom_window(qn, xcs[1])
    axz = Axis(fig[r, 2], xscale = log10, xlabel = "ϵb / t", ylabel = "(E - E_ref) / t",
        title = "zoom on ϵb/t ≈ $(round(xcs[1], digits = 2))")
    plot_spectrum!(axz, qn, 10 .^ range(log10(xlo), log10(xhi), length = 300))
    xlims!(axz, xlo, xhi)
    ylims!(axz, ylo, yhi)

    # Largest Var(S_z) for several t_so at t = 1
    ax2 = Axis(fig[r, 3], xscale = log10, yscale = log10, xlabel = "ϵb / t",
        ylabel = "max Var(S_z)", title = "t = 1, varying t_so")
    for λ in λ_values
        lines!(ax2, x_range, max.(max_var(qn, 1.0, λ), 1e-8), label = "t_so/t = $λ")
    end
    axislegend(ax2, position = :lb, labelsize = 11)

    # Largest Var(S_z) for several t at fixed t_so/t
    ax3 = Axis(fig[r, 4], xscale = log10, yscale = log10, xlabel = "ϵb / t",
        ylabel = "max Var(S_z)", title = "t_so/t = $λ_spectrum, varying t")
    for t in t_values
        lines!(ax3, x_range, max.(max_var(qn, t, λ_spectrum * t), 1e-8), label = "t = $t")
    end
    axislegend(ax3, position = :lb, labelsize = 11)

    for ax in (ax1, axz, ax2, ax3)
        vlines!(ax, xcs, color = :grey, linestyle = :dash)
    end
    for ax in (ax1, ax2, ax3)
        xlims!(ax, extrema(x_range)...)
    end
    linkxaxes!(ax1, ax2, ax3)
    Colorbar(fig[r, 5], colormap = sz_cmap, limits = (-qn / 2, qn / 2), label = "⟨S_z⟩")
end
fig

save("Figures\\crossing_$(nbr_dots)_dots.png", fig)
