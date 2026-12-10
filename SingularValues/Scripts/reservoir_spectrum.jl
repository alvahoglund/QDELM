# Reservoir spectrum against the magnetic field ϵb = [0, 0, B], with deterministic
# parameters (equal_param_functions: no random draws, ϵ_res = 0, u_inter = 0), so every
# level is a sharp line. Levels are coloured by ⟨S_z⟩; dashed lines are the analytic
# opposite-spin crossings:
#   qn = 1  orbital vs Zeeman            B = 2t
#   qn = 2  singlet vs polarised triplet B = (√(U² + 16t²) - U)/2 ≈ 4t²/U
#           triplet vs double occupancy  B ≈ U
# Rows: t_so = 0 (S_z conserved, true crossings) and a small t_so (anticrossings, whose
# gap is what lets spin information reach the charge readout). The last two columns zoom
# onto the qn = 1 orbital crossing and the qn = 2 singlet-triplet crossing, on a finer
# field grid; with t_so > 0 the levels turn white (⟨S_z⟩ → 0) where they mix.
#
# All energies carry a constant offset (about -5 per electron here) from how the on-site
# and u_intra terms are written; only differences between levels matter.
#
# Note: the random-parameter sweeps have u_inter ~ U[0, 1], on-site disorder, and t on the
# axis as the upper bound of a draw, so these crossings sit slightly off the σ_min ridges.

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie

t_hop = 1.0
U = 10.0
# Diverging map with a dark middle, so ⟨S_z⟩ = 0 levels (singlet, T0, double occupancy)
# stay visible on a white background.
sz_cmap = cgrad([:royalblue, :grey30, :firebrick])
t_so_values = [0.0, 0.05]
B_range = 10 .^ range(-1, log10(15), length = 300)

"Levels and ⟨S_z⟩ of the reservoir for every field in Bgrid, flattened for scatter."
function spectrum(qn, t_so, Bgrid = B_range)
    Bs, Es, Szs = Float64[], Float64[], Float64[]
    for B in Bgrid
        lv = reservoir_levels(; nbr_dots_res = 2, qn_res = qn,
            ham_param_funcs = QDELM.equal_param_functions(;
                t = t_hop, u_intra = U, t_so, ϵb = [0, 0, B]))
        append!(Bs, fill(B, length(lv.energies)))
        append!(Es, lv.energies)
        append!(Szs, lv.sz)
    end
    return Bs, Es, Szs
end

crossings(qn) = qn == 1 ? [2t_hop] : [(sqrt(U^2 + 16t_hop^2) - U) / 2, U]

"""
Zoom window around the first crossing of `qn`: a factor 1.5 either side in B, and in
energy centred on the closest pair of levels at the crossing (from the t_so = 0 spectrum).
"""
function zoom_window(qn)
    Bc = crossings(qn)[1]
    E = reservoir_levels(; nbr_dots_res = 2, qn_res = qn,
        ham_param_funcs = QDELM.equal_param_functions(;
            t = t_hop, u_intra = U, t_so = 0.0, ϵb = [0, 0, Bc])).energies
    k = argmin(diff(E))
    center = (E[k] + E[k + 1]) / 2
    return (Bc / 1.5, Bc * 1.5), (center - 0.5Bc, center + 0.5Bc)
end

# (qn, zoomed?): full spectra first, then the two crossing zooms
panels = [(1, false), (2, false), (1, true), (2, true)]
windows = Dict(qn => zoom_window(qn) for qn in (1, 2))

fig = Figure(size = (1500, 360 * length(t_so_values) + 60))
Label(fig[0, 1:4], "Reservoir spectrum, res = 2, t = $t_hop, u_intra = $U", fontsize = 18)
for (r, t_so) in enumerate(t_so_values)
    for (c, (qn, zoomed)) in enumerate(panels)
        if zoomed
            (xlo, xhi), (ylo, yhi) = windows[qn]
            Bs, Es, Szs = spectrum(qn, t_so, 10 .^
                                             range(log10(xlo), log10(xhi), length = 200))
        else
            Bs, Es, Szs = spectrum(qn, t_so)
        end
        ax = Axis(fig[r, c], xscale = log10,
            xlabel = r == length(t_so_values) ? "ϵb (z component)" : "",
            ylabel = c == 1 ? "reservoir energy" : "",
            title = "qn = $qn" * (zoomed ? " (zoom)" : "") * ",  t_so = $t_so")
        scatter!(ax, Bs, Es, color = Szs, colormap = sz_cmap, colorrange = (-1, 1),
            markersize = zoomed ? 4 : 3)
        vlines!(ax, crossings(qn), color = :grey, linestyle = :dash)
        if zoomed
            xlims!(ax, xlo, xhi)
            ylims!(ax, ylo, yhi)
        else
            xlims!(ax, extrema(B_range)...)
        end
    end
end
Colorbar(fig[1:length(t_so_values), 5], colormap = sz_cmap, limits = (-1, 1),
    label = "⟨S_z⟩")
fig

#save("Figures\\reservoir_spectrum.png", fig)
