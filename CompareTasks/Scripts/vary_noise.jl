includet("..\\..\\EstimateSpin\\Core\\estimate_spin.jl")
includet("..\\..\\EntanglementDetection\\Core\\entanglement_detection.jl")
includet("..\\..\\Purity\\Core\\estimate_purity.jl")
includet("..\\Plots\\vary_noise.jl")
using JLD2, CairoMakie

## ================ System ======================
system_file = "DefaultSystems/scrambling_map_D.jld2"
S = load(system_file, "S")
sys = load(system_file, "sys")
measurementset = load(system_file, "measurements")
b = 0.0147

function spin_information_matrix(S, sys, measurementset, σE = 1.0; b = 0.0147)
    B = QDELM.pauli_matrix(sys.Hs_main, sys.H_main)[1][:, 2:end] / 2
    QDELM.information_matrix(ShotNoise(1 / σE^2, measurementset), S, B, b)
end

F = spin_information_matrix(S, sys, measurementset; b)   # at σE = 1, F(σE) = F / σE²
σE_threshold = sqrt(b * minimum(svdvals(F)))   # noise level where b λ_min = σE²

nbr_states = 10^4    # per class for entanglement detection, in total otherwise
σE_list = logrange(1e-6, 1, length = 20)
noises = [ShotNoise(1 / σE^2, measurementset) for σE in σE_list]

## ================ Datasets ======================
function dataset(Ω_train, Ω_test, Y_train, Y_test)
    (X_train = get_X(S, Ω_train), X_test = get_X(S, Ω_test), Y_train, Y_test)
end

# Spin: expectation values of all 15 two-qubit Pauli products (σ0⊗σ0 excluded)
P = QDELM.pauli_matrix(sys.Hs_main, sys.H_main)[1][:, 2:end] / 2
Ω_train, Ω_test = (randomize_hs_states(sys, nbr_states) for _ in 1:2)
spin_data = dataset(Ω_train, Ω_test, get_Y(P, Ω_train), get_Y(P, Ω_test))

# Entanglement: Werner states vs separable states, as in the linear/nonlinear EW scripts
function ew_data(state_names; product_only)
    (_, _, Ω_train, Y_train), (_, _, Ω_test, Y_test) = (get_Ω_Y(nbr_states, nbr_states,
                                                            sys.Hs_main, sys.H_main, state_names;
                                                            product_only) for _ in 1:2)
    dataset(Ω_train, Ω_test, Y_train, Y_test)
end
linear_ew_data = ew_data([QDELM.singlet]; product_only = true)
nonlinear_ew_data = ew_data(
    [QDELM.singlet, QDELM.triplet_0, QDELM.triplet_plus,
        QDELM.triplet_minus];
    product_only = false)

# Purity of random mixed states
Ω_train, Ω_test = (random_mixed_states(nbr_states, sys) for _ in 1:2)
purity_data = dataset(Ω_train, Ω_test, get_purity(Ω_train), get_purity(Ω_test))

## ================ Error against noise ======================
spin_mse_list = map(noise -> fit_and_evaluate(; spin_data..., noise).mse, noises)  # 15 per noise
purity_mse_list = map(
    noise -> estimate_purity(purity_data.X_train, purity_data.Y_train,
        purity_data.X_test, purity_data.Y_test, noise).mse,
    noises)
function ew_error(data, alg)
    map(noise -> 1 - test_EW(; data..., noise, feature_transformation_alg = alg), noises)
end
linear_ew_error = ew_error(linear_ew_data, QDELM.IdentityFeatureTransformation())
nonlinear_ew_error = ew_error(nonlinear_ew_data, QDELM.Polynomial2FeatureTransformation())

## ================ Plot normalized error ======================
# 0 = perfect, 1 = no information: MSE / var(Y) for regression (predicting the mean),
# fraction incorrect / 0.5 for classification (random guessing, balanced classes)
spin_var = vec(var(spin_data.Y_test, dims = 2))
results = [
    "Mean spin estimation" => [mean(mse ./ spin_var) for mse in spin_mse_list],
    "Purity estimation" => purity_mse_list / var(purity_data.Y_test),
    "Linear EW" => linear_ew_error / 0.5,
    "Nonlinear EW" => nonlinear_ew_error / 0.5]

fig = performance_against_noise(σE_list, results, σE_threshold)
save("Figures\\compare_tasks_vary_noise.png", fig)
fig

## ================ Plot MSE (left axis) and fraction incorrect (right axis) ======================
mse_results = ["Spin estimation (mean of 15)" => mean.(spin_mse_list),
    "Purity estimation" => purity_mse_list]
error_results = ["Linear EW" => linear_ew_error, "Nonlinear EW" => nonlinear_ew_error]

fig = performance_against_noise_twin(σE_list, mse_results, error_results, σE_threshold)
save("Figures\\compare_tasks_vary_noise_twin.png", fig)
fig

## ================ Performance at σE  ======================
let σE = 1e-2, noise = ShotNoise(1 / σE^2, measurementset)
    spin_mse = fit_and_evaluate(; spin_data..., noise).mse
    purity_mse = estimate_purity(purity_data.X_train, purity_data.Y_train,
        purity_data.X_test, purity_data.Y_test, noise).mse
    linear_err = 1 - test_EW(; linear_ew_data..., noise,
        feature_transformation_alg = QDELM.IdentityFeatureTransformation())
    nonlinear_err = 1 - test_EW(; nonlinear_ew_data..., noise,
        feature_transformation_alg = QDELM.Polynomial2FeatureTransformation())
    r(x) = round(x, sigdigits = 3)
    println("Performance at σE = $σE (raw, normalized)")
    println("  Spin estimation (mean of 15): MSE = $(r(mean(spin_mse))), ",
        "$(r(mean(spin_mse ./ spin_var)))")
    println("  Purity estimation:            MSE = $(r(purity_mse)), ",
        "$(r(purity_mse / var(purity_data.Y_test)))")
    println("  Linear EW:      fraction incorrect = $(r(linear_err)), $(r(linear_err / 0.5))")
    println("  Nonlinear EW:   fraction incorrect = $(r(nonlinear_err)), $(r(nonlinear_err / 0.5))")
end
