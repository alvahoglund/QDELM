# Plots the mechanism tests. Generate the data first with Scripts/mechanism_data.jl.
#
# Each figure answers one question, and each has a prediction drawn on it so the figure
# can be read as pass/fail rather than as something to interpret.

includet("..\\Core\\singular_values_multiplexing.jl")
includet("..\\Core\\mechanism.jl")
using CairoMakie, JLD2, Statistics

d = load("SingularValues\\Data\\mechanism.jld2")
symmetry, rays, superexchange = d["symmetry"], d["rays"], d["superexchange"]
weights_t_so, weights_t, weights_ϵb = d["weights_t_so"], d["weights_t"], d["weights_ϵb"]

CLASS_LABEL = Dict(:longitudinal => "longitudinal (charge-like)",
    :transverse_single => "transverse, single site",
    :transverse_pair => "transverse pair",
    :mixed => "mixed")

palette(i) = Makie.wong_colors()[mod1(i, 7)]
scalar(p) = p isa AbstractVector ? p[end] : p   # ϵb sweeps carry [0, 0, p]

## ===================== Figure 1: is it the symmetry? =====================
# Spin blindness predicts exactly 10 null directions at t_so = 0, with zero overlap on
# the S_z-invariant operators.

fig1 = Figure(size = (900, 350))
Label(fig1[0, 1:2], "Is the t_so = 0 blind spot the symmetry-forbidden subspace?",
    fontsize = 18)

ax = Axis(fig1[1, 1], xlabel = "Singular value index",
    ylabel = "Singular value", yscale = log10,
    title = "Spectrum of the ensemble average")
for (i, s) in enumerate(symmetry)
    i in (1, 3, 5, length(symmetry)) || continue
    sv = max.(s.sv, 1e-18)   # true zeros are -Inf on a log axis
    scatterlines!(ax, 1:length(sv), sv, color = palette(i),
        label = "t_so = $(s.t_so)")
end
vlines!(ax, [10.5], color = :grey, linestyle = :dash)
text!(ax, 10.7, 1e-10, text = "10 forbidden |", align = (:left, :center),
    color = :grey, fontsize = 11)
axislegend(ax, position = :lt, labelsize = 10)

ax = Axis(fig1[1, 2], xlabel = "t_so", ylabel = "Null directions",
    xscale = log10, title = "Blind spot vs spin-orbit coupling")
t_so_pos = [max(s.t_so, 1e-4) for s in symmetry]
scatterlines!(ax, t_so_pos, [s.n_null for s in symmetry], color = palette(1))
hlines!(ax, [10], color = :grey, linestyle = :dash)
text!(ax, 1e-4, 10.4, text = "predicted 10 at t_so = 0", align = (:left, :bottom),
    color = :grey, fontsize = 11)

ax2 = Axis(fig1[1, 2], yaxisposition = :right, xscale = log10,
    ylabel = "Weight of blind spot on S_z-invariant ops")
hidespines!(ax2);
hidexdecorations!(ax2)
scatterlines!(ax2, t_so_pos, [s.invariant_weight for s in symmetry],
    color = palette(2), linestyle = :dash)
fig1

## ============ Figure 2: which observables are lost? ============
# Spin blindness predicts the worst direction is transverse spin and the best is
# longitudinal, with the gap widening as t or ϵb comes to dominate t_so.

function plot_weights!(gl, sweep, title, xlabel; which = :worst)
    ax = Axis(gl, xlabel = xlabel, ylabel = "Weight of $(which) direction",
        xscale = log10, title = title, limits = (nothing, (0, 1)))
    xs = [scalar(w.p) for w in sweep]
    for (i, c) in enumerate(CLASS_NAMES)
        ys = [getfield(w, which)[i] for w in sweep]
        scatterlines!(ax, xs, ys, color = palette(i), label = CLASS_LABEL[c])
    end
    return ax
end

fig2 = Figure(size = (1100, 650))
Label(fig2[0, 1:3], "Which observable is lost? Pauli content of the extreme directions",
    fontsize = 18)
plot_weights!(fig2[1, 1], weights_t_so, "Varying t_so", "t_so"; which = :worst)
plot_weights!(fig2[1, 2], weights_t, "Varying t", "t"; which = :worst)
ax = plot_weights!(fig2[1, 3], weights_ϵb, "Varying ϵb", "ϵb (z component)"; which = :worst)
Legend(fig2[3, 1:3], ax, orientation = :horizontal, framevisible = false)
plot_weights!(fig2[2, 1], weights_t_so, "", "t_so"; which = :best)
plot_weights!(fig2[2, 2], weights_t, "", "t"; which = :best)
plot_weights!(fig2[2, 3], weights_ϵb, "", "ϵb (z component)"; which = :best)

fig2

## ============ Figure 3: is it really a ratio? ============
# Degree-zero homogeneity in (t_so, t) => σ_min is flat in λ along a ray.

fig3 = Figure(size = (900, 380))
Label(fig3[0, 1:2], "Is the dependence really on t_so/t?", fontsize = 18)

ax = Axis(fig3[1, 1], xlabel = "λ  (scaling both t_so and t)", ylabel = "σ_min",
    xscale = log10, yscale = log10,
    title = "Flat ⇒ depends only on the ratio")
for (i, r) in enumerate(rays)
    scatterlines!(ax, r.λ, max.(r.sv_min, 1e-18), color = palette(i),
        label = "t_so/t = $(round(r.ratio, sigdigits = 2))")
end
axislegend(ax, position = :lb, labelsize = 10)

# A residual slope is the quantitative version of "not flat"; where it departs from zero
# is where u_intra or the fixed evolution time has taken over.
ax = Axis(fig3[1, 2], xlabel = "t_so/t", ylabel = "d log σ_min / d log λ",
    xscale = log10, title = "Residual slope along each ray (0 ⇒ pure ratio)")
slopes = [loglog_slope(r.λ, r.sv_min) for r in rays]
scatterlines!(ax, [r.ratio for r in rays], slopes, color = palette(1))
hlines!(ax, [0], color = :grey, linestyle = :dash)
fig3

## ============ Figure 4: is it superexchange? ============
# σ_min ∝ 1/U is already established; t²/U predicts a log-log slope of 2 in t.

fig4 = Figure(size = (520, 400))
ax = Axis(fig4[1, 1], xlabel = "t", ylabel = "σ_min",
    xscale = log10, yscale = log10,
    title = "Half filling, u_intra = 150: σ_min ∝ t^$(round(superexchange.slope, digits = 2))")
scatterlines!(ax, superexchange.t, max.(superexchange.sv_min, 1e-18),
    color = palette(1), label = "measured")
ref = superexchange.sv_min[1] .* (superexchange.t ./ superexchange.t[1]) .^ 2
lines!(ax, superexchange.t, ref, color = :grey, linestyle = :dash,
    label = "t² (superexchange)")
axislegend(ax, position = :lt, labelsize = 10)
fig4

## ---- Save ----
save("Figures\\mechanism_symmetry.png", fig1)
save("Figures\\mechanism_lost_observables.png", fig2)
save("Figures\\mechanism_ratio.png", fig3)
save("Figures\\mechanism_superexchange.png", fig4)
