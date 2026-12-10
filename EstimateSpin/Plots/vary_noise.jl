function mse_against_noise(
        mse_list, mse_theory_list, target_labels, target_idx, sv_overlaps, b)
    n = length(target_labels)
    fig = Figure(size = (400, 150 * n + 60))
    overlaps2 = abs2.(sv_overlaps.overlaps)
    # colour scale set by the plotted observables only, shared by all panels
    crange = (0, maximum(overlaps2[target_idx, :]))
    c_mse, c_theory, c_sv = Makie.wong_colors()[1:3]
    # light -> Wong bluish green (#009E73) -> dark
    sv_cmap = cgrad(["#7fcfb4", c_sv, "#004d38"])
    exponents = floor(Int, log10(minimum(σE_list))):ceil(Int, log10(maximum(σE_list)))
    # row = position in the figure, i = column of P / overlaps for that observable
    # target_labels: titles as given, e.g. L"\mathrm{Estimating}\ (\sigma_0 \otimes \sigma_z)/2"
    axes = map(enumerate(zip(target_idx, target_labels))) do (row, (i, label))
        ax = Axis(fig[row, 1], ylabel = L"\mathrm{MSE}", title = label,
            xscale = log10, xticks = LogTicks(exponents), yticks = LinearTicks(4),
            xgridvisible = false, ygridvisible = false)
        # draw weak overlaps first so the dark (large) ones end up on top
        # and make large overlaps thicker as well as darker
        for p in sortperm(overlaps2[i, :])
            w = overlaps2[i, p] / crange[2]
            vlines!(ax, sv_overlaps.vals[p] * sqrt(b), color = overlaps2[i, p],
                colormap = sv_cmap, colorrange = crange, linewidth = 0.75 + 2.5w)
        end
        lines!(
            ax, σE_list, getindex.(mse_theory_list, i), linewidth = 2.5, color = c_theory)
        scatter!(ax, σE_list, getindex.(mse_list, i), markersize = 7, color = c_mse)
        ax
    end
    linkxaxes!(axes...)
    hidexdecorations!.(axes[1:(end - 1)], ticks = false)
    axes[end].xlabel = L"\mathrm{Noise\ level}\ \sigma_E"
    Colorbar(fig[1:n, 2], colormap = sv_cmap, limits = crange,
        label = L"(o^T v_p)^2", ticks = LinearTicks(3))
    Legend(fig[n + 1, 1],
        [MarkerElement(color = c_mse, marker = :circle),
            LineElement(color = c_theory, linewidth = 2.5),
            LineElement(color = c_sv, linewidth = 1.5)],
        [L"\mathrm{MSE}", L"\mathrm{MSE}^*", L"\sqrt{b\lambda_p}"],
        orientation = :horizontal, framevisible = false)
    return fig
end
