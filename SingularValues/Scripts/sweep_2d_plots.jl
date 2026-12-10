# Heatmaps of σ_min over a 2D parameter plane: one column per qn, one row per spin-orbit
# strength (a single row for files without a t_so loop). Generate the data with
# Scripts/sweep_2d_data.jl.
#
# The main figure shows σ_min only. With show_ridge = true, white markers trace the ridge
# (the field with the largest σ_min at each t) and the panel title gives its log-log slope:
#   slope ≈ 1  =>  optimum at fixed ϵb/t, i.e. a resonance between t and the Zeeman splitting
#   slope ≈ 2  =>  ϵb ∝ t², the signature of a singlet-triplet crossing (exchange 4t²/U)
# The slope is convention-free; the ridge position is not, because t on the axis is the
# upper bound of the U[0, t] draw.
#
# On field sweeps, the spin-mixing figure below draws a solid red contour at the reservoir
# singlet-triplet crossing (ensemble-averaged ⟨S_z⟩ of the reservoir ground state = -0.5).

includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie, JLD2, Statistics

data_file = "sweep_2d_t_eb_tso"   # also works for "sweep_2d_t_eb" and "sweep_2d_t_tso"
spin_measure = :S2                # full-system spin mixing as Var(:Sz) or Var(:S2)
d = load("SingularValues\\Data\\$data_file.jld2")

# Older files stored the axes under parameter-specific names.
x_range = get(d, "x_range", get(d, "t_range", nothing))
y_range = get(d, "y_range", get(d, "t_so_range", nothing))
x_label = get(d, "x_label", "t")
y_label = get(d, "y_label", "t_so")

# rows = [(row label, Dict(setting => matrix))]
rows = haskey(d, "sv_min_by_tso") ?
       [("t_so ~ U[0, $(round(0.1v, sigdigits = 2))]", m)
        for (v, m) in zip(d["t_so_values"], d["sv_min_by_tso"])] :
       [("", d["sv_min"])]
settings = sort(collect(keys(rows[1][2])))
ncols = length(settings)                 # one panel column per setting, colorbar after

## ---- Reservoir spin structure (field sweeps only) ----
# For every row and setting: the ground-state ⟨S_z⟩ (red contour at -0.5 = singlet-triplet
# crossing, drawn on qn ≥ 2 panels only, since one electron cannot cross) and the spin
# mixing of the reservoir spectrum (its own figure below). Computed once and cached, since
# it diagonalises one reservoir per draw per grid point.

row_t_so = get(d, "t_so_values", [1.0])
u_intra_param = get(d, "u_intra_param", 1.0)
spin = [Dict{Tuple{Int, Int}, Any}() for _ in rows]
if occursin("ϵb", y_label)
    cache = "SingularValues\\Data\\$(data_file)_spin.jld2"
    # Reuse the cache only if it was computed for this exact grid, parameter set and
    # settings list (adding a setting, e.g. qn = 0, must trigger a recompute).
    key = (x_range, y_range, row_t_so, u_intra_param, settings)
    if isfile(cache) && load(cache, "key") == key
        spin = load(cache, "spin")
    else
        println("computing reservoir spin maps (first run only, takes a few minutes)...")
        for (r, v) in enumerate(row_t_so), s in settings

            spin[r][s] = reservoir_spin_2d(; nbr_dots_res = s[1], qn_res = s[2],
                x_range, y_range, nbr_samples = 50,
                param_func = (t, B) -> QDELM.random_param_functions(;
                    t, t_so = v, u_intra = u_intra_param, ϵb = [0, 0, B]))
            println("reservoir spin map done: row $r, res=$(s[1]) qn=$(s[2])")
        end
        save(cache, "spin", spin, "key", key)
    end
end

## ---- Full-system spin mixing (field sweeps only) ----
# Spin mixing of H_total weighted by the levels the dynamics visits (total_spin_2d). This
# is the background of the spin-mixing figure: unlike the reservoir-only measure it sees
# main-dot electrons moving into reservoir orbitals, so it also covers qn = 0. Cached
# separately, with the same validity key.

total_mix = [Dict{Tuple{Int, Int}, Matrix{Float64}}() for _ in rows]
if occursin("ϵb", y_label)
    cache_tot = "SingularValues\\Data\\$(data_file)_total_spin_$(spin_measure).jld2"
    key_tot = (x_range, y_range, row_t_so, u_intra_param, settings, spin_measure)
    if isfile(cache_tot) && load(cache_tot, "key") == key_tot
        total_mix = load(cache_tot, "total_mix")
    else
        println("computing full-system spin maps (first run only, takes a few minutes)...")
        for (r, v) in enumerate(row_t_so), s in settings

            total_mix[r][s] = total_spin_2d(; nbr_dots_res = s[1], qn_res = s[2],
                x_range, y_range, nbr_samples = 50, spin_op = spin_measure,
                param_func = (t, B) -> QDELM.random_param_functions(;
                    t, t_so = v, u_intra = u_intra_param, ϵb = [0, 0, B]))
            println("full-system spin map done: row $r, res=$(s[1]) qn=$(s[2])")
        end
        save(cache_tot, "total_mix", total_mix, "key", key_tot)
    end
end

"""
Ridge: the y with the largest value at each x. A column only contributes when its
maximum is interior and stands out from the column (more than `contrast` times its
median); otherwise there is no ridge there and argmax would just pick noise.
"""
function ridge(z, xs, ys; contrast = 2.0)
    pts = Tuple{Float64, Float64}[]
    for i in axes(z, 1)
        j = argmax(z[i, :])
        1 < j < length(ys) || continue
        z[i, j] > contrast * median(z[i, :]) || continue
        push!(pts, (xs[i], ys[j]))
    end
    return pts
end

"Least-squares slope of log(y) against log(x)."
function loglog_fit(pts)
    length(pts) < 3 && return NaN
    lx, ly = log.(first.(pts)), log.(last.(pts))
    return ((lx .- mean(lx))' * (ly .- mean(ly))) / sum(abs2, lx .- mean(lx))
end

"One heatmap per (row, setting) on a shared colour range, with optional ridge overlay (off by default)."
function plot_maps(rows, transform, title, colormap, cbar_label; show_ridge = false)
    allv = filter(v -> isfinite(v) && v > 0,
        vcat([vec(transform(m[s])) for (_, m) in rows for s in settings]...))
    crange = (minimum(allv), maximum(allv))
    fig = Figure(size = (90 + 445 * ncols, 60 + 380 * length(rows)))
    Label(fig[0, 1:ncols], title, fontsize = 19)
    for (r, (row_label, m)) in enumerate(rows), (n, setting) in enumerate(settings)

        z = clamp.(transform(m[setting]), crange...)
        ax = Axis(fig[r, n], xscale = log10, yscale = log10,
            xlabel = r == length(rows) ? x_label : "",
            ylabel = n == 1 ? y_label : "")
        heatmap!(ax, x_range, y_range, z,
            colorscale = log10, colorrange = crange, colormap = colormap)
        head = strip("qn = $(setting[2])   $row_label")
        if show_ridge
            pts = ridge(z, x_range, y_range)
            isempty(pts) || scatter!(ax, first.(pts), last.(pts),
                color = :white, markersize = 6, strokecolor = :black, strokewidth = 0.5)
            head *= "   ridge slope $(round(loglog_fit(pts), digits = 2))"
        end
        ax.title = head
        xlims!(ax, extrema(x_range)...)
        ylims!(ax, extrema(y_range)...)
    end
    Colorbar(fig[1:length(rows), ncols + 1], limits = crange, colormap = colormap,
        scale = log10, label = cbar_label, width = 14)
    return fig
end

fig = plot_maps(rows, identity,
    "Smallest singular value of the ensemble average, res = 2", :viridis, "σ_min")
fig
save("Figures\\$data_file.png", fig)

## ---- Test: does the σ_min ridge sit on spin-mixing crossings? ----
# Background: full-system spin mixing weighted by the visited levels, bright where t_so
# opens an opposite-spin crossing the dynamics actually uses. Compare by eye with the σ_min
# figure above. Expected:
#   qn = 0, 1  ridge on the orbital-Zeeman crossing of the orbitals the electrons move
#              through (ϵb ≈ 2t), the same for both since the reservoir electron of
#              qn = 1 is mostly a spectator
#   qn = 2     ridge on the reservoir singlet-triplet crossing (half filling blocks motion)

if !isempty(total_mix[1])
    allmix = filter(v -> isfinite(v) && v > 0,
        vcat([vec(total_mix[r][s]) for r in eachindex(rows) for s in settings]...))
    mrange = (quantile(allmix, 0.02), maximum(allmix))   # skip the deep numerical floor
    figX = Figure(size = (90 + 445 * ncols, 60 + 380 * length(rows)))
    Label(figX[0, 1:ncols],
        "Full-system spin mixing, Var($(spin_measure)) over visited levels",
        fontsize = 19)
    for (r, (row_label, m)) in enumerate(rows), (n, s) in enumerate(settings)

        ax = Axis(figX[r, n], xscale = log10, yscale = log10,
            xlabel = r == length(rows) ? x_label : "", ylabel = n == 1 ? y_label : "",
            title = strip("qn = $(s[2])   $row_label"))
        heatmap!(ax, x_range, y_range, clamp.(total_mix[r][s], mrange...),
            colorscale = log10, colorrange = mrange, colormap = :inferno)
        xlims!(ax, extrema(x_range)...)
        ylims!(ax, extrema(y_range)...)
    end
    Colorbar(figX[1:length(rows), ncols + 1], limits = mrange, colormap = :inferno,
        scale = log10, label = "weighted Var($(spin_measure)) of the full system",
        width = 14)
    display(figX)   # a bare `figX` inside a block is not shown
    save("Figures\\$(data_file)_spin_mixing_$(spin_measure).png", figX)
end

## ---- Test: does the ridge move with u_intra? ----
# Needs the default file and a u_intra_param = 2 run of sweep_2d_data.jl. Compares the
# first row of each. Prediction from the level-crossing picture:
#   qn = 2: singlet-triplet crossing at ϵb ≈ 4t²/U, so the ridge moves to √(U₂/U₁) ≈ 1.4x
#           larger t (dashed line = the U₁ ridge shifted by exactly that factor)
#   qn = 1: orbital crossing at ϵb ≈ 2t, independent of U, so the ridge stays put

files_U = ["sweep_2d_t_eb_tso", "sweep_2d_t_eb_tso_U2.0"]
if all(f -> isfile("SingularValues\\Data\\$f.jld2"), files_U)
    dU = [load("SingularValues\\Data\\$f.jld2") for f in files_U]
    U_mean = [10 * get(dd, "u_intra_param", 1.0) + 0.5 for dd in dU]   # 10p + U[0, 1]
    figU = Figure(size = (90 + 445 * ncols, 440))
    Label(figU[0, 1:ncols], "Does the σ_min ridge move when u_intra is doubled?",
        fontsize = 19)
    for (n, s) in enumerate(settings)
        ax = Axis(figU[1, n], xscale = log10, yscale = log10, xlabel = "t",
            ylabel = n == 1 ? "ϵb (z component)" : "", title = "qn = $(s[2])")
        ridges = [ridge(dd["sv_min_by_tso"][1][s], dd["x_range"], dd["y_range"])
                  for dd in dU]
        for (pts, col, U) in zip(ridges, (:black, :darkorange), U_mean)
            isempty(pts) || scatterlines!(ax, first.(pts), last.(pts), color = col,
                label = "u_intra ≈ $(round(U, digits = 1))")
        end
        shift = s[2] ≥ 2 ? sqrt(U_mean[2] / U_mean[1]) : 1.0
        isempty(ridges[1]) || lines!(ax, shift .* first.(ridges[1]), last.(ridges[1]),
            color = :darkorange, linestyle = :dash,
            label = s[2] ≥ 2 ? "prediction: shifted ×$(round(shift, digits = 2))" :
                    "prediction: unchanged")
        axislegend(ax, position = :lt, labelsize = 10)
    end
    display(figU)   # a bare `figU` inside a block is not shown
    save("Figures\\sweep_2d_u_intra_test.png", figU)
    println("Ridge movement with u_intra test saved to Figures\\sweep_2d_u_intra_test.png")
else
    missing_files = filter(f -> !isfile("SingularValues\\Data\\$f.jld2"), files_U)
    println("u_intra test skipped, missing: ", join(missing_files, ", "),
        ". Run sweep_2d_data.jl with u_intra_param = 2.0 to create it.")
end

## ---- Companion: the same data as measurement cost ----
# M* = 1/(b σ_min²); see Core/quality_measure.jl for the identity behind it.

include("..\\Core\\quality_measure.jl")
b = d["b"]
figM = plot_maps(rows, m -> measurements_needed.(m, b),
    "Measurements needed to halve the error on the hardest direction", :magma, "M*")
figM
save("Figures\\$(data_file)_cost.png", figM)
