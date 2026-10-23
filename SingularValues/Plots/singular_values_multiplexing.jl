## ======================= Ensemble average varying qn =========================
condition_number(sv) = maximum(sv) / minimum(sv)

function plot_sv_qn!(gl, ens_sv_res, sv_func; title = "",
        ylabel = "Singular values", legend_position = :rb)
    ax = Axis(gl[1, 1], xlabel = "Ancilla electrons relative to half filling",
        ylabel = ylabel, title = title, xscale = identity, yscale = log10)
    xmax = 0
    for (i, nbr_dots_res) in enumerate(sort(collect(keys(ens_sv_res))))
        med, lo, hi = sv_band(ens_sv_res[nbr_dots_res], sv_func)
        x_vals = range(-length(med)÷2, length(med) ÷ 2, length = length(med))
        c = Makie.wong_colors()[mod1(i, 7)]
        band!(ax, x_vals, lo, hi, color = (c, 0.2))
        scatter!(ax, x_vals, med, markersize = 8, color = c,
            label = "Ancilla dots: $nbr_dots_res")
        lines!(ax, x_vals, med, color = c)
        xmax = max(xmax, length(med)÷2)
    end
    ax.xticks = (-xmax):xmax
    axislegend(ax, position = legend_position)
end
function plot_sv_stats_qn(gl, ens_sv_res; title = "")
    Label(gl[0, 1:4], title, fontsize = 20)
    plot_sv_qn!(gl[1, 1], ens_sv_res, minimum;
        title = "Minimum singular value of ensemble average",
        ylabel = "Minimum singular value")
    plot_sv_qn!(gl[1, 2], ens_sv_res, mean;
        title = "Mean singular value of ensemble average", ylabel = "Mean singular value")
    plot_sv_qn!(gl[1, 3], ens_sv_res, median;
        title = "Median singular value of ensemble average", ylabel = "Median singular value")
    plot_sv_qn!(gl[1, 4], ens_sv_res, condition_number;
        title = "Condition number of ensemble average", ylabel = "Condition number", legend_position = :rb)
    gl
end
