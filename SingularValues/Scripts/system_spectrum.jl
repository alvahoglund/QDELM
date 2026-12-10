# Spectrum of the full system (main dots + reservoir) against the magnetic field
# ϵb = [0, 0, B], with deterministic parameters (equal_param_functions). This is the
# Hamiltonian the dynamics runs on; Scripts/reservoir_spectrum.jl shows the isolated
# reservoir only.
#
# Top row: every eigenstate of H_total, coloured by total ⟨S_z⟩. Marker size grows with the
#   eigenstate's weight in the initial states (main-dot basis state ⊗ reservoir ground
#   state), so the large markers are the levels the dynamics actually visits. The energy
#   axis is cut to where those levels are.
# Bottom row: Var(S_z) averaged with those weights, i.e. how spin-mixed the explored part
#   of the spectrum is. Peaks are opposite-spin anticrossings that the dynamics can use.
# Dashed lines: the reservoir crossings (B = 2t for qn = 1; B ≈ 4t²/U and B ≈ U for
#   qn = 2). If the explored spectrum mixes spin at the same fields, the reservoir picture
#   carries over to the full system, excited reservoir orbitals included.

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie

t_hop = 1.0
U = 10.0
t_so = 0.05            # must be nonzero, or nothing mixes
B_range = 10 .^ range(-1, log10(15), length = 300)
sz_cmap = cgrad([:royalblue, :grey30, :firebrick])

reservoir_crossings(qn) = qn == 1 ? [2t_hop] : [(sqrt(U^2 + 16t_hop^2) - U) / 2, U]

fig = Figure(size = (1100, 760))
Label(fig[0, 1:2], "Full-system spectrum, res = 2, t = $t_hop, u_intra = $U, t_so = $t_so",
    fontsize = 18)
for (c, qn) in enumerate((1, 2))
    levels = [total_levels(; nbr_dots_res = 2, qn_res = qn,
                  ham_param_funcs = QDELM.equal_param_functions(;
                      t = t_hop, u_intra = U, t_so, ϵb = [0, 0, B]))
              for B in B_range]

    Bs = vcat([fill(B, length(l.energies)) for (B, l) in zip(B_range, levels)]...)
    Es = vcat([l.energies for l in levels]...)
    Szs = vcat([l.sz for l in levels]...)
    ws = vcat([l.weight for l in levels]...)

    # Energy window: wherever the explored levels (weight > 1e-3) are, plus a margin.
    explored = ws .> 1e-3
    ylo, yhi = extrema(Es[explored])

    ax1 = Axis(fig[1, c], xscale = log10, ylabel = c == 1 ? "energy" : "",
        title = "qn = $qn  (marker size ∝ √weight in the initial states)")
    order = sortperm(ws)                   # draw heavy levels on top
    scatter!(ax1, Bs[order], Es[order], color = Szs[order], colormap = sz_cmap,
        colorrange = (-2, 2), markersize = 1.5 .+ 9 .* sqrt.(ws[order] ./ maximum(ws)))
    ylims!(ax1, ylo - 1, yhi + 1)

    ax2 = Axis(fig[2, c], xscale = log10, yscale = log10, xlabel = "ϵb (z component)",
        ylabel = c == 1 ? "weighted Var(S_z)" : "")
    lines!(ax2, B_range, max.([l.mixing for l in levels], 1e-14), color = :black)

    for ax in (ax1, ax2)
        vlines!(ax, reservoir_crossings(qn), color = :grey, linestyle = :dash)
        xlims!(ax, extrema(B_range)...)
    end
    linkxaxes!(ax1, ax2)
    hidexdecorations!(ax1, grid = false)
end
Colorbar(fig[1, 3], colormap = sz_cmap, limits = (-2, 2), label = "total ⟨S_z⟩")
fig

save("Figures\\system_spectrum.png", fig)
