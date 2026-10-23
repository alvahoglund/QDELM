using QDELM, LinearAlgebra, Random, Statistics

# Set BLAS to single-threaded to avoid oversubscription
BLAS.set_num_threads(1)

function rand_S(; sys, measurements, t_func = () -> rand(100:200), param_funcs = QDELM.random_param_functions())
    hams = QDELM.matrix_representation_hams(QDELM.hamiltonians(sys.grids, param_funcs), sys)
    ρ_res = ground_state(hams.res)
    t = t_func()
    return scrambling_map(sys, measurements, ρ_res, hams.total, t)
end

function hamiltonian_multiplexing(
        ; sys, measurements, M_max, param_funcs = QDELM.random_param_functions(),
        t_func = () -> rand(100:200), seed = 8310)
    Random.seed!(seed)
    [rand_S(sys = sys, measurements = measurements, t_func = t_func, param_funcs = param_funcs)
     for M in 1:M_max]
end

function time_multiplexing(;
        sys, measurements, M_max, t_func = () -> rand(100:200),
        seed = 7284, param_funcs = QDELM.random_param_functions())
    Random.seed!(seed)
    hams = QDELM.matrix_representation_hams(QDELM.hamiltonians(sys.grids, param_funcs), sys)
    ρ_res = ground_state(hams.res)
    S_list = [scrambling_map(sys, measurements, ρ_res, hams.total, t_func())
              for M in 1:M_max]
    return S_list
end

# Repeat the same m0 scrambling maps cyclically: S1, ..., Sm0, S1, ..., Sm0, ...
function identical_multiplexing(;
        sys, measurements, M_max, t_func = () -> rand(100:200),
        seed = 7284, param_funcs = QDELM.random_param_functions(), m0 = 1)
    Random.seed!(seed)
    S_block = [rand_S(sys = sys, measurements = measurements, t_func = t_func,
                   param_funcs = param_funcs) for _ in 1:m0]
    return [S_block[mod1(M, m0)] for M in 1:M_max]
end

function get_svd_vals(S_list, B)
    svd_list = svdvals(vcat(S_list...)*B)
    if length(svd_list) < size(B, 2)
        svd_list = vcat(svd_list, zeros(size(B, 2) - length(svd_list)))
    end
    return svd_list
end

function svd_multiplexing(
        multiplexing_type, sys, measurements, B, b, noise;
        param_funcs = QDELM.random_param_functions(), seed = 7284, kwargs...)
    S_list = multiplexing_type(;
        sys, measurements, M_max, seed,
        param_funcs = param_funcs, kwargs...)
    G_list = [information_matrix(noise, S, B, b) for S in S_list]
    return svd_lists_multiplexing_fromG(G_list)
end

function svd_lists_multiplexing_fromG(G_list)
    [singular_values_fromG(sum(G_list[1:m])) for m in 1:length(G_list)]
end

κ(σ_max, σ_min) = σ_min > 10^-10 ? σ_max / σ_min : NaN

function rescale_by_m(mat)
    map(m -> mat[:, m] ./ sqrt(m), 1:size(mat, 2)) |>
    rescaled -> hcat(rescaled...)
end

function singular_values(G)
    svd_list = svdvals(G)
    if length(svd_list) < size(G, 1)
        svd_list = vcat(svd_list, zeros(size(G, 1) - length(svd_list)))
    end
    return svd_list
end

# G = S_B' Σ⁺ S_B is PSD by construction, so negative eigenvalues are numerical error.
# Roundoff-sized ones are clamped to 0; anything larger means the whitening has lost
# precision, and is reported rather than hidden by taking abs.
function singular_values_fromG(G, rtol = sqrt(eps(Float64)))
    λ = eigvals(Hermitian(G))
    if length(λ) < size(G, 1)
        λ = vcat(λ, zeros(size(G, 1) - length(λ)))
    end
    λmax = maximum(λ)
    nbad = count(<(-rtol * max(λmax, eps(Float64))), λ)
    nbad > 0 && @warn "G not PSD: $nbad/$(length(λ)) eigenvalues below -rtol*λmax" minimum(λ) λmax rtol maxlog=20
    return sort(sqrt.(max.(λ, 0)))
end

## ======================== Noise whitening =========================
# `noise_model` is a noise type (NaiveNoise, IsotropicNoise, ShotNoise), built at unit noise
# level for the measurement set `msf(sys)`. G then averages the whitened S_B' Σ₀⁺ S_B, so the
# singular values reflect the noise shape only. NaiveNoise reproduces the unwhitened S_B' S_B.
# `b` is only used by ShotNoise, and must then be a number.

function set_noise(; ms::MeasurementSet, noise = QDELM.ShotNoise, σ = 1)
    if noise == QDELM.NaiveNoise
        return noise(σ)
    elseif noise == QDELM.IsotropicNoise
        return noise(σ, ms)
    elseif noise == QDELM.ShotNoise
        return noise(1, ms)
    else
        error("Unknown noise model: $noise")
    end
end
## ======================== Ensemble average with varying params=========================
function get_ensemble_average(; nbr_dots_res, qn_res, ham_param_funcs, nbr_samples, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    grid = QDELM.generate_grid(2, nbr_dots_res)
    sys = tight_binding_system(grid, qn_res)
    B = QDELM.get_B(sys.Hs_main, sys.H_main)

    ms = msf(sys)
    mo = operators(ms, sys)
    noise = set_noise(ms = ms, noise = noise_model, σ = 1)

    D = size(B, 2)
    chunk_size = cld(nbr_samples, Threads.nthreads())
    chunks = Iterators.partition(1:nbr_samples, chunk_size)
    tasks = map(chunks) do chunk
        Threads.@spawn begin
            G_local = zeros(ComplexF64, D, D)
            for _ in chunk
                t = t_func()
                ham_symb = QDELM.hamiltonians(grid, ham_param_funcs)
                hams_mat = QDELM.matrix_representation_hams(ham_symb, sys)
                ψ_res = ground_state(hams_mat.res)
                S = scrambling_map(sys, mo, ψ_res, hams_mat.total, t)
                G_local += QDELM.information_matrix(noise, S, B, b)
            end
            G_local
        end
    end
    G_sum = reduce((a, b) -> a .+ b, fetch.(tasks))
    G_avg = G_sum / nbr_samples
    return G_avg
end

"""
The `get_ensemble_average_sv*` functions return `nbr_samples_median` independent ensemble
averages, each over `nbr_samples_mean` samples, as a vector of singular-value vectors.
Keeping the repeats rather than collapsing them is what makes error bars possible; the
spread across them is the sampling uncertainty of one point.

`median_sv` collapses them elementwise to a single robust singular-value vector.
`sv_band` reduces them to the median and interquartile range of `sv_func`, for plotting.
"""
median_sv(sv_repeats) = map(median, eachrow(stack(sv_repeats)))

"Median, 25th and 75th percentile of `sv_func` across repeats, one entry per outer point."
function sv_band(sv_list, sv_func)
    stats = map(sv_list) do sv_repeats
        vals = sv_func.(sv_repeats)
        (median(vals), quantile(vals, 0.25), quantile(vals, 0.75))
    end
    return getindex.(stats, 1), getindex.(stats, 2), getindex.(stats, 3)
end

function get_ensemble_average_sv(;
        nbr_dots_res, qn_res, ham_param_funcs, nbr_samples_mean,
        nbr_samples_median = 1, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    sv_repeats = map(1:nbr_samples_median) do _
        G_avg = get_ensemble_average(
            nbr_dots_res = nbr_dots_res, qn_res = qn_res,
            ham_param_funcs = ham_param_funcs, nbr_samples = nbr_samples_mean,
            t_func = t_func, noise_model = noise_model, msf = msf, b = b)
        singular_values_fromG(G_avg)
    end
    return sv_repeats
end

function get_ensemble_average_sv_params(;
        nbr_dots_res, qn_res, ham_param_func_list, nbr_samples_mean,
        nbr_samples_median = 1, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    map(
        ham_params -> get_ensemble_average_sv(;
            nbr_dots_res = nbr_dots_res, qn_res = qn_res,
            ham_param_funcs = ham_params, nbr_samples_mean = nbr_samples_mean,
            nbr_samples_median = nbr_samples_median,
            t_func = t_func, noise_model = noise_model, msf = msf, b = b),
        ham_param_func_list)
end

function get_ensemble_average_sv_params_settings(;
        settings, ham_param_func_list, nbr_samples_mean, nbr_samples_median = 1, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    sv_dict = Dict{Tuple{Int, Int}, Vector{Vector{Vector{Float64}}}}()

    for setting in settings
        sv_dict[(setting[1],
            setting[2])] = get_ensemble_average_sv_params(
            nbr_dots_res = setting[1], qn_res = setting[2],
            ham_param_func_list = ham_param_func_list,
            nbr_samples_mean = nbr_samples_mean, nbr_samples_median = nbr_samples_median,
            t_func = t_func, noise_model = noise_model, msf = msf, b = b)
    end
    return sv_dict
end

## ======================== Ensemble average with varying qn =========================

function get_ensemble_average_qn(; nbr_dots_res, ham_param_funcs, nbr_samples, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    ## Get ensamble average for varying qns. The same Hamiltonians are used for all qns
    grid = QDELM.generate_grid(2, nbr_dots_res)
    n_qn = 2 * nbr_dots_res + 1

    sys_list = map(Base.Fix1(tight_binding_system, grid), 0:(n_qn - 1))
    B = QDELM.get_B(sys_list[1].Hs_main, sys_list[1].H_main)

    ms = msf(sys_list[1])   # same layout for every qn: it only depends on the dots
    m_ops_list = map(sys -> operators(ms, sys), sys_list)
    noise = set_noise(ms = ms, noise = noise_model, σ = 1)

    D = size(B, 2)
    chunk_size = cld(nbr_samples, Threads.nthreads())
    chunks = Iterators.partition(1:nbr_samples, chunk_size)
    tasks = map(chunks) do chunk
        Threads.@spawn begin
            G_local = [zeros(ComplexF64, D, D) for _ in 1:n_qn]
            for _ in chunk
                ham_symb = QDELM.hamiltonians(grid, ham_param_funcs)
                for qn_res_idx in 1:n_qn
                    hams_mat = QDELM.matrix_representation_hams(
                        ham_symb, sys_list[qn_res_idx])
                    ψ_res = ground_state(hams_mat.res)
                    S = scrambling_map(
                        sys_list[qn_res_idx], m_ops_list[qn_res_idx], ψ_res,
                        hams_mat.total, t_func())
                    G_local[qn_res_idx] += QDELM.information_matrix(noise, S, B, b)
                end
            end
            G_local
        end
    end
    G_sum = reduce((a, b) -> a .+ b, fetch.(tasks))
    G_avg = map(G -> G / nbr_samples, G_sum)
    return G_avg
end

function get_ensemble_average_res_qn(;
        nbr_dots_res_list, ham_param_funcs, nbr_samples, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    # Construct a dictionary to hold the ensemble average for each nbr_dots_res
    ens_avg_dict = Dict{Int, Vector{Matrix{ComplexF64}}}()
    for nbr_dots_res in nbr_dots_res_list
        ens_avg_dict[nbr_dots_res] = get_ensemble_average_qn(
            nbr_dots_res = nbr_dots_res, ham_param_funcs = ham_param_funcs,
            nbr_samples = nbr_samples, t_func = t_func,
            noise_model = noise_model, msf = msf, b = b)
    end
    return ens_avg_dict
end

function get_ensemble_average_sv_qn(; nbr_dots_res, ham_param_funcs, nbr_samples_mean,
        nbr_samples_median = 1, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    sv_repeats = map(1:nbr_samples_median) do _
        G_avg = get_ensemble_average_qn(
            nbr_dots_res = nbr_dots_res, ham_param_funcs = ham_param_funcs,
            nbr_samples = nbr_samples_mean, t_func = t_func,
            noise_model = noise_model, msf = msf, b = b)
        [singular_values_fromG(G) for G in G_avg]
    end
    # regroup to one entry per qn, each holding that qn's repeats
    return [[rep[i] for rep in sv_repeats] for i in eachindex(sv_repeats[1])]
end

function get_ensemble_average_sv_res_qn(;
        nbr_dots_res_list, ham_param_funcs, nbr_samples_mean, nbr_samples_median = 1, t_func,
        noise_model = QDELM.ShotNoise, msf = QDELM.ChargeMeasurements01, b = 0.0147)
    sv_dict = Dict{Int, Vector{Vector{Vector{Float64}}}}()
    for nbr_dots_res in nbr_dots_res_list
        sv_dict[nbr_dots_res] = get_ensemble_average_sv_qn(
            nbr_dots_res = nbr_dots_res, ham_param_funcs = ham_param_funcs,
            nbr_samples_mean = nbr_samples_mean, nbr_samples_median = nbr_samples_median,
            t_func = t_func, noise_model = noise_model, msf = msf, b = b)
    end
    return sv_dict
end

## ======================== Ensemble average with varying noise model =========================

"Singular values per noise model: noise_model => (nbr_dots_res => [sv for each qn])."
function get_ensemble_average_sv_res_qn_noise(;
        noise_models, nbr_dots_res_list, ham_param_funcs, nbr_samples_mean,
        nbr_samples_median = 1, t_func,
        msf = QDELM.ChargeMeasurements01, b = 0.0147)
    return Dict(
        noise_model => get_ensemble_average_sv_res_qn(;
            nbr_dots_res_list, ham_param_funcs, nbr_samples_mean, nbr_samples_median,
            t_func, noise_model, msf, b)
    for noise_model in noise_models)
end
