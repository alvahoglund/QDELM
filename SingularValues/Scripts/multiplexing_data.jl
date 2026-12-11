using QDELM, LinearAlgebra, JLD2
includet("..\\Core\\singular_values_multiplexing.jl")

## ============ Settings =====================
# Each configuration is saved to its own file, so you can add more configurations
# later without recomputing the old ones. Edit this list and run the file.
nbr_dots_main = 2
b = 0.0147
M_max = 500   # used by the multiplexing functions in the core file
configs = [(nbr_dots_res = 4, qn_res = 4),
    (nbr_dots_res = 6, qn_res = 2)]

## ============ Compute and save =====================
function multiplexing_data(; nbr_dots_main, nbr_dots_res, qn_res, b)
    sys = tight_binding_system(nbr_dots_main, nbr_dots_res, qn_res)
    measurements = ChargeMeasurements01(sys, 1)
    Pm, _ = QDELM.pauli_matrix(sys.Hs_main, sys.H_main)
    B = 1/2 .* Pm[:, 2:end]
    noise = ShotNoise(1.0, measurements)
    param_funcs = QDELM.random_param_functions()

    # σ_min of the accumulated information matrix, as a function of multiplexing index
    σ_min_time = minimum.(svd_multiplexing(time_multiplexing,
        sys, measurements, B, b, noise; param_funcs))
    σ_min_hamiltonian = minimum.(svd_multiplexing(hamiltonian_multiplexing,
        sys, measurements, B, b, noise; param_funcs))
    σ_min_identical = minimum.(svd_multiplexing(identical_multiplexing,
        sys, measurements, B, b, noise; m0 = 1, param_funcs))
    return (; σ_min_identical, σ_min_time, σ_min_hamiltonian)
end

mkpath("SingularValues\\Data")
for (; nbr_dots_res, qn_res) in configs
    @time data = multiplexing_data(; nbr_dots_main, nbr_dots_res, qn_res, b)
    file = "SingularValues\\Data\\multiplexing_res$(nbr_dots_res)_qn$(qn_res).jld2"
    save(file,
        "σ_min_identical", data.σ_min_identical,
        "σ_min_time", data.σ_min_time,
        "σ_min_hamiltonian", data.σ_min_hamiltonian,
        "nbr_dots_main", nbr_dots_main, "nbr_dots_res", nbr_dots_res,
        "qn_res", qn_res, "b", b, "M_max", M_max)
    println("Saved $file")
end
