# functions, not globals, so Revise picks up changes
threshold_label() = L"\sqrt{b\lambda_{\mathrm{min}}}"
function threshold_line!(ax, σE_threshold)
    vlines!(ax, σE_threshold, color = :gray, linestyle = :dot, label = threshold_label())
end

"""
Normalized error of each task against noise level (0 = perfect, 1 = no information),
with a vertical line at `σE_threshold`. `results` is a vector of `label => values` pairs.
"""
function performance_against_noise(σE_list, results, σE_threshold)
    fig = Figure(size = (500, 280))
    ax = Axis(fig[1, 1]; xlabel = L"\mathrm{Noise\ level}\ \sigma_E",
        ylabel = L"\mathrm{Normalized\ error}", xscale = log10,
        xgridvisible = false, ygridvisible = false)
    #hlines!(ax, 1, color = :gray, linestyle = :dash, label = "No information")
    threshold_line!(ax, σE_threshold)
    for ((label, values), color) in zip(results, Makie.wong_colors())
        scatterlines!(ax, σE_list, values; label, color, markersize = 7)
    end
    axislegend(ax, position = :lc, framevisible = false)
    return fig
end

"""
MSE of the regression tasks (left axis, solid) and fraction incorrect of the
classification tasks (right axis, dashed) against noise level, with a vertical line
at `σE_threshold`.
"""
function performance_against_noise_twin(σE_list, mse_results, error_results, σE_threshold)
    fig = Figure(size = (550, 340))
    kw = (xscale = log10, xgridvisible = false, ygridvisible = false)
    ax_mse = Axis(fig[1, 1]; xlabel = L"\mathrm{Noise\ level}\ \sigma_E",
        ylabel = L"\mathrm{MSE\ (solid)}", kw...)
    ax_err = Axis(fig[1, 1]; ylabel = L"\mathrm{Fraction\ incorrect\ (dashed)}",
        yaxisposition = :right, kw...)
    hidespines!(ax_err)
    hidexdecorations!(ax_err)
    linkxaxes!(ax_mse, ax_err)

    colors = Iterators.Stateful(Makie.wong_colors())
    series = [(ax_mse, mse_results, :solid), (ax_err, error_results, :dash)]
    plots = [scatterlines!(ax, σE_list, values; linestyle, color = popfirst!(colors),
                 markersize = 7)
             for (ax, results, linestyle) in series for (_, values) in results]
    plots = [plots; threshold_line!(ax_mse, σE_threshold)]
    labels = [first.(mse_results); first.(error_results); threshold_label()]
    axislegend(ax_mse, plots, labels, position = :lt, framevisible = false)
    return fig
end
