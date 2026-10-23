
function get_symlog_exp(sv_list_setting, sv_func)
    vals = [sv_func(sv) for sv_list in values(sv_list_setting)
            for sv_repeats in sv_list for sv in sv_repeats]
    return floor(log10(minimum(filter(>(10^-8), vals))))
end

function plot_sv_against_param_range!(
        gl, sv_list_params, parameter_range, title;
        axisledgend = true, xscale = log10, sv_func = minimum,
        yticks = nothing, symlog_exp = nothing, ylims = (nothing, nothing), legendposistion = :lt)
    if isnothing(symlog_exp)
        symlog_exp = get_symlog_exp(sv_list_params, sv_func)
    end
    if isnothing(yticks)
        yticks = (vcat([0], [exp10(i) for i in range(symlog_exp, 1)]),
            vcat([L"0"], [L"10^{%$(i)}" for i in range(symlog_exp, 1)]))
    end
    ax = Axis(gl, xscale = xscale, xlabel = "Hamiltonian parameter",
        ylabel = "Singular values", title = title, yscale = Makie.Symlog10(10^symlog_exp),
        yticks = yticks)
    ylims!(ax, ylims[1], ylims[2])
    # median over the repeats, with an interquartile band showing the sampling spread
    for (i, param) in enumerate(sort(collect(keys(sv_list_params))))
        med, lo, hi = sv_band(sv_list_params[param], sv_func)
        label = param isa Tuple ? "res = $(param[1]), qn = $(param[2])" : "$param"
        c = Makie.wong_colors()[mod1(i, 7)]
        band!(ax, parameter_range, lo, hi, color = (c, 0.2))
        scatter!(ax, parameter_range, med, color = c, label = label)
        lines!(ax, parameter_range, med, color = c)
    end

    hlines!(
        ax, [10^symlog_exp], color = :grey, linestyle = :dash)
    vlines!(ax, [1], color = :grey, linestyle = :dash)
    if axisledgend
        axislegend(ax, position = legendposistion)
    end
end

function add_legend_settings!(gl, settings)
    ax = Axis(gl[1, 1])
    hidedecorations!(ax)
    hidespines!(ax)
    for (i, (res, qn)) in enumerate(settings)
        c = Makie.wong_colors()[mod1(i, 7)]
        scatter!(ax, [NaN], [NaN], color = c, label = "res = $res, qn = $qn")
        lines!(ax, [NaN], [NaN], color = c)
    end
    axislegend(ax, position = :lt)
end
function condition_number(sv)
    maximum(sv) / minimum(sv)
end