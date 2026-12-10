# Avoided crossing in a single double dot (the 2-dot reservoir on its own), with sharp
# parameters (equal_param_functions: ϵ = 0, u_inter = 0, uniform t and t_so).
#
# One electron (top row). In units of t the Hamiltonian depends only on
#   x = ϵb/t      how far the field is from the crossing
#   λ = t_so/t    how strongly spin-orbit couples the two crossing levels
# Bonding and antibonding orbitals sit at ∓t and the field splits each by ϵb, so the
# bonding ↑ level meets the antibonding ↓ level at x = 2. The SO hopping is odd under
# exchanging the dots, so it couples only these two orbitals, with matrix element t_so:
# the crossing opens a gap 2 t_so and, near it, each of the two levels has
#   Var(S_z) = t_so² / ((ϵb - 2t)² + 4 t_so²) = 1 / (y² + 4),   y = (ϵb - 2t)/t_so.
#
# Two electrons (bottom row). The singlet sits J = (√(U² + 16t²) - U)/2 below the
# triplets, so T₋ crosses it at ϵb = J. Here U/t is a third parameter, so the natural
# field axis is ϵb/J, and the gap opened by t_so is suppressed by the small doubly
# occupied part of the singlet.
#
# Columns: spectrum (t_so = 0 dashed grey, t_so > 0 coloured by ⟨S_z⟩); zoom on the
# crossing; largest Var(S_z)
# among the levels for several t_so at t = 1; the same for several t at fixed t_so/t.
# For one electron the last column collapses onto one curve: only ϵb/t and t_so/t matter.

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie

U = 10.0
λ_spectrum = 0.05                    # t_so/t in the spectrum panels
λ_values = [0.02, 0.05, 0.1]         # t_so/t, middle column (t = 1)
t_values = [0.5, 1.0, 2.0]           # right column, at t_so/t = λ_spectrum
x_range = range(0.02, 4, length = 400)   # starts above 0: at ϵb = 0 levels are degenerate
sz_cmap = cgrad([:royalblue, :grey30, :firebrick])

J(t) = (sqrt(U^2 + 16t^2) - U) / 2
# Field and energy unit for each filling: t for one electron, J for two.
unit(qn, t) = qn == 1 ? t : J(t)

function level(qn, t, t_so, B)
    reservoir_levels(; nbr_dots_res = 2, qn_res = qn,
        ham_param_funcs = QDELM.equal_param_functions(; t, u_intra = U, t_so, ϵb = [
            0, 0, B]))
end

"Energy origin: mean level for one electron, singlet (ground state at zero field) for two."
function energy_ref(qn, t)
    (E = level(qn, t, 0.0, 0.0).energies; qn == 1 ? sum(E) / length(E) : E[1])
end

"Levels in scaled units at t = 1: t_so = 0 as dashed grey lines, t_so > 0 coloured by ⟨S_z⟩."
function plot_spectrum!(ax, qn, xs)
    E0, u = energy_ref(qn, 1.0), unit(qn, 1.0)
    for (t_so, coloured) in ((0.0, false), (λ_spectrum, true))
        lv = [level(qn, 1.0, t_so, x * u) for x in xs]
        for k in eachindex(lv[1].energies)
            Es = [(l.energies[k] - E0) / u for l in lv]
            if coloured
                scatter!(ax, xs, Es, color = [l.sz[k] for l in lv],
                    colormap = sz_cmap, colorrange = (-qn / 2, qn / 2), markersize = 3)
            else
                lines!(ax, xs, Es, color = (:grey, 0.6), linestyle = :dash)
            end
        end
    end
end

"Largest Var(S_z) among the levels along the scaled field axis."
max_var(qn, t, t_so) = [maximum(level(qn, t, t_so, x * unit(qn, t)).var) for x in x_range]

fig = Figure(size = (1800, 820))
Label(fig[0, 1:4], "Avoided crossing in a double dot, u_intra = $U", fontsize = 19)
for (r, qn) in enumerate((1, 2))
    u = qn == 1 ? "t" : "J"
    xlab = "ϵb / $u"
    xc = 1.0 * (qn == 1 ? 2 : 1)                      # crossing in scaled units

    # Spectrum at t = 1
    ax1 = Axis(fig[r, 1], xlabel = xlab, ylabel = "(E - E_ref) / $u",
        title = qn == 1 ? "one electron,  t_so/t = $λ_spectrum" :
                "two electrons,  t_so/t = $λ_spectrum,  U/t = $U")
    plot_spectrum!(ax1, qn, x_range)
    ylims!(ax1, -2.5, 2.5)

    # Zoom on the crossing, which sits at scaled energy 0 for both fillings
    axz = Axis(fig[r, 2], xlabel = xlab, ylabel = "(E - E_ref) / $u", title = "zoom")
    plot_spectrum!(axz, qn, range(xc - 0.3, xc + 0.3, length = 300))
    vlines!(axz, [xc], color = :grey, linestyle = :dash)
    xlims!(axz, xc - 0.3, xc + 0.3)
    ylims!(axz, -0.3, 0.3)

    # Largest Var(S_z) for several t_so at t = 1
    ax2 = Axis(fig[r, 3], xlabel = xlab, ylabel = "max Var(S_z)", yscale = log10,
        title = "t = 1, varying t_so")
    for λ in λ_values
        lines!(ax2, x_range, max.(max_var(qn, 1.0, λ), 1e-8), label = "t_so/t = $λ")
        qn == 1 && lines!(ax2, x_range, @.(λ^2 / ((x_range - 2)^2 + 4λ^2)),
            color = (:black, 0.5), linestyle = :dot)
    end
    axislegend(ax2, position = :rt, labelsize = 11)

    # Largest Var(S_z) for several t at fixed t_so/t
    ax3 = Axis(fig[r, 4], xlabel = xlab, ylabel = "max Var(S_z)", yscale = log10,
        title = "t_so/t = $λ_spectrum, varying t")
    for t in t_values
        lines!(ax3, x_range, max.(max_var(qn, t, λ_spectrum * t), 1e-8), label = "t = $t")
    end
    axislegend(ax3, position = :rt, labelsize = 11)

    for ax in (ax1, ax2, ax3)
        vlines!(ax, [xc], color = :grey, linestyle = :dash)
        xlims!(ax, extrema(x_range)...)
    end
    linkxaxes!(ax1, ax2, ax3)
    Colorbar(fig[r, 5], colormap = sz_cmap, limits = (-qn / 2, qn / 2), label = "⟨S_z⟩")
end
fig

#save("Figures\\two_dot_crossing.png", fig)
