using CairoMakie, JLD2

## ============ Choose settings to compare =====================
# Each entry is (nbr_dots_res, qn_res); one panel per entry, shown side by side.
settings = [(4, 4), (6, 2)]
m_fit_min = 100   # fit log10(λ_min) = a + k*log10(m) for m ≥ m_fit_min

## ============ Load =====================
function load_multiplexing(res, qn)
    load("SingularValues\\Data\\multiplexing_res$(res)_qn$(qn).jld2")
end

function loglog_fit(y, m_fit_min)
    m_fit = m_fit_min:length(y)
    X = [ones(length(m_fit)) log10.(m_fit)]
    a, k = X \ log10.(y[m_fit])
    return a, k
end

## ============ Plot =====================
colors = Makie.wong_colors()
fig = Figure(size = (310 * length(settings), 250))
axes = []
for (j, (res, qn)) in enumerate(settings)
    d = load_multiplexing(res, qn)
    methods = [("Identical", d["σ_min_identical"]), ("Time", d["σ_min_time"]),
        ("Hamiltonian", d["σ_min_hamiltonian"])]
    M_max = d["M_max"]
    ax = Axis(fig[1, j], xlabel = "Multiplexing Index",
        ylabel = j == 1 ? "Smallest eigenvalue" : "",
        title = "Ancilla dots = $res, Ancilla electrons = $qn", xscale = log10, yscale = log10)
    push!(axes, ax)
    ms = 1:M_max
    m_line = range(1, M_max, length = 200)
    println("Ancilla dots = $res, Ancilla electrons = $qn:")
    for (i, (name, σ_min)) in enumerate(methods)
        λ_min = σ_min .^ 2
        a, k = loglog_fit(λ_min, min(m_fit_min, M_max - 1))
        scatter!(ax, ms, λ_min, markersize = 10, color = colors[i], label = name)
        lines!(ax, ms, λ_min, color = colors[i])
        lines!(ax, m_line, 10^a .* m_line .^ k, linestyle = :dash, color = colors[i])
        # eigenvalue of the ensemble-averaged G = sum(G)/M is λ_min(M) / M
        println("  $name: slope = $(round(k, digits = 3)), ",
            "ensemble average λ_min = $(round(λ_min[end] / M_max, sigdigits = 3))")
    end
    j == 1 && axislegend(ax, position = :lt)
end
linkyaxes!(axes...)
for ax in axes[2:end]
    hideydecorations!(ax, grid = false, ticks = false, minorticks = false)
end
fig
save("Figures\\smallest_eigenvalue_multiplexing.png", fig)
