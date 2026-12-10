# Two confirmation plots for the level-crossing picture, built from data that already
# exists (no new sweeps): the t x ϵb sweeps at u_intra ≈ 10.5 and ≈ 20.5 from
# Scripts/sweep_2d_data.jl, and the reservoir spin caches from Scripts/sweep_2d_plots.jl.
#
# 1. Collapse. Each t column of the sweep is normalised to its own maximum and plotted
#    against a detuning variable that is 1 at the predicted crossing for a typical draw
#    t = p/2 (p = the axis value, the upper bound of the U[0, p] draw):
#        orbital crossing   ϵb = 2t      ->  x = ϵb / p
#        exchange crossing  ϵb = 4t²/U   ->  x = ϵb U / p²
#    With the right variable, the peaks of all columns and both u_intra values line up.
#    The right-hand column repeats this with the other variable as a control, where they
#    should not.
#
#    The numbers in the titles use only columns with a clear ridge (column max ≥ 1/4 of
#    the strongest) inside `t_window`, the t range where the qn = 2 ridge exists at all:
#    below it the reservoir starts polarised and the column "peak" is noise (which
#    ϵb U / t² stretches by orders of magnitude), above it the ridge leaves the grid or
#    runs into the separate ϵb ≈ U crossing. The same window is used for every panel.
#        α        ridge exponent, ϵb_peak ∝ t^α, per u_intra: 1 for the orbital crossing,
#                 2 for the singlet-triplet exchange crossing
#        U shift  median peak at u_intra ≈ 20.5 minus at ≈ 10.5, in decades: ≈ 0 for
#                 the right variable, ≈ ±0.29 (= log10 of the U ratio) for the wrong one
#
# 2. σ_min against reservoir spin mixing, one point per grid cell. A monotone relation
#    makes "spin mixing predicts performance" a quantitative statement. Spearman ρ per qn
#    in the legend.

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie, JLD2, Statistics

files = ["sweep_2d_t_eb_tso", "sweep_2d_t_eb_tso_U2.0"]
present = filter(f -> isfile("SingularValues\\Data\\$f.jld2"), files)
println("using: ", join(present, ", "))
data = [load("SingularValues\\Data\\$f.jld2") for f in present]
U_of(dd) = 10 * get(dd, "u_intra_param", 1.0) + 0.5     # u_intra = 10 p + U[0, 1]
settings = sort(collect(keys(data[1]["sv_min_by_tso"][1])))
U_colors = (:black, :darkorange)

x_orbital(p, B, U) = B / p
x_exchange(p, B, U) = B * U / p^2

"A column has a ridge if its maximum is interior and stands out from the column."
has_ridge(col) = 1 < argmax(col) < length(col) && maximum(col) > 2 * median(col)

t_window = (0.5, 5.0)     # t range used for the statistics (see header)

"Least-squares slope of log(y) against log(x)."
function loglog_slope(x, y)
    length(x) < 3 && return NaN
    lx, ly = log.(x), log.(y)
    return ((lx .- mean(lx))' * (ly .- mean(ly))) / sum(abs2, lx .- mean(lx))
end

## ================= 1. Collapse onto the crossing variable =================

fig1 = Figure(size = (1000, 720))
Label(fig1[0, 1:2], "Do the σ_min peaks collapse onto the predicted crossing variable?",
    fontsize = 18)
for (r, s) in enumerate(settings)
    predicted, control = s[2] ≥ 2 ? (x_exchange, x_orbital) : (x_orbital, x_exchange)
    names = Dict(x_orbital => "ϵb / t", x_exchange => "ϵb U / t²")
    for (c, xvar) in enumerate((predicted, control))
        ax = Axis(fig1[r, c], xscale = log10, xlabel = names[xvar],
            ylabel = "σ_min / column max",
            limits = ((1e-2, 1e2), (0, 1.05)))
        peak_x = Vector{Float64}[]          # column peaks in this variable, per u_intra
        alphas = Float64[]                  # ridge exponent, per u_intra
        for (dd, col_U) in zip(data, U_colors)
            push!(peak_x, Float64[])
            peak_t, peak_B = Float64[], Float64[]
            U = U_of(dd)
            xs, ys = dd["x_range"], dd["y_range"]
            # For two reservoir electrons, ϵb ≳ U/2 belongs to the separate crossing at
            # ϵb ≈ U (triplet vs double occupancy); keep it out of this test.
            keep = s[2] ≥ 2 ? ys .< U / 2 : trues(length(ys))
            z = dd["sv_min_by_tso"][1][s]
            strongest = maximum(z[:, keep])
            pooled_x, pooled_y = Float64[], Float64[]
            for (i, p) in enumerate(xs)
                colv = z[i, keep]
                has_ridge(colv) && maximum(colv) ≥ strongest / 4 || continue
                x = xvar.(p, ys[keep], U)
                y = colv ./ maximum(colv)
                lines!(ax, x, y, color = (col_U, 0.15))
                if t_window[1] ≤ p ≤ t_window[2]
                    push!(peak_x[end], x[argmax(colv)])
                    push!(peak_t, p)
                    push!(peak_B, ys[keep][argmax(colv)])
                end
                append!(pooled_x, x)
                append!(pooled_y, y)
            end
            push!(alphas, loglog_slope(peak_t, peak_B))
            # Binned median over all columns of this u_intra.
            edges = 10 .^ range(-2, 2, length = 33)
            centers = sqrt.(edges[1:(end - 1)] .* edges[2:end])
            med = [let m = edges[k] .≤ pooled_x .< edges[k + 1]
                       count(m) ≥ 3 ? median(pooled_y[m]) : NaN
                   end for k in 1:(length(edges) - 1)]
            lines!(ax, centers, med, color = col_U, linewidth = 3,
                label = "u_intra ≈ $(round(U, digits = 1))")
        end
        vlines!(ax, [1.0], color = :grey, linestyle = :dash)
        lp = [log10.(v) for v in peak_x if length(v) > 1]
        shift = length(lp) == 2 ? median(lp[2]) - median(lp[1]) : NaN
        α_str = join(round.(alphas, digits = 2), " / ")
        ax.title = "qn = $(s[2]), $(c == 1 ? "predicted" : "control"):  " *
                   (c == 1 ? "α = $α_str,  " : "") * "U shift $(round(shift, digits = 2))"
        println("qn = $(s[2]) $(names[xvar]): ridge exponent α = $α_str, " *
                "U shift $(round(shift, digits = 3)) dec, columns used $(length.(peak_x))")
        r == 1 && c == 1 && axislegend(ax, position = :lt, labelsize = 10)
    end
end
fig1
save("Figures\\crossing_collapse.png", fig1)

## ================= 2. σ_min against reservoir spin mixing =================

"Spearman rank correlation (ties broken arbitrarily)."
spearman(a, b) = cor(float.(invperm(sortperm(a))), float.(invperm(sortperm(b))))

fig2 = Figure(size = (620, 480))
ax = Axis(fig2[1, 1], xscale = log10, yscale = log10,
    xlabel = "reservoir spin mixing (mean Var(S_z))", ylabel = "σ_min",
    title = "Does reservoir spin mixing predict σ_min?")
markers = (:circle, :utriangle)
for (k, (f, dd)) in enumerate(zip(present, data))
    cache = "SingularValues\\Data\\$(f)_spin.jld2"
    if !isfile(cache)
        println("no spin cache for $f; run sweep_2d_plots.jl with data_file = \"$f\"")
        continue
    end
    spin = load(cache, "spin")
    for (n, s) in enumerate(settings)
        haskey(spin[1], s) || continue
        mix = vec(spin[1][s].mixing)
        sv = vec(dd["sv_min_by_tso"][1][s])
        ok = (mix .> 0) .& (sv .> 0)
        ρ = spearman(mix[ok], sv[ok])
        scatter!(ax, mix[ok], sv[ok], color = (Makie.wong_colors()[n], 0.5),
            marker = markers[k], markersize = 6,
            label = "qn = $(s[2]), u_intra ≈ $(round(U_of(dd), digits = 1)): " *
                    "ρ = $(round(ρ, digits = 2))")
        println("qn = $(s[2]), $f: Spearman ρ(spin mixing, σ_min) = $(round(ρ, digits = 3))")
    end
end
axislegend(ax, position = :lt, labelsize = 9)
fig2
save("Figures\\crossing_spin_mixing_scatter.png", fig2)
