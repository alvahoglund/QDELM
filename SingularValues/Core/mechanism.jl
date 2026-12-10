# Mechanism tests for the ensemble-average singular values.
#
# The panels in ensemble_average_params.jl show *that* σ_min depends on the Hamiltonian
# parameters. These functions test *why*. Two independent claims are under test:
#
#   A. Spin blindness. Charge measurements carry no spin index, so spin information only
#      reaches the detector through spin-orbit coupling, at an efficiency set by the ratio
#      t_so / (whichever scale competes with it). Tested by `symmetry_sweep` (is the
#      t_so = 0 blind spot exactly the symmetry-forbidden subspace?), `weight_sweep`
#      (which observables are actually lost?) and `ray_sweep` (is it really a ratio?).
#
#   B. Mott freezing. At half filling and large u_intra the reservoir only moves charge
#      virtually, at the superexchange scale t²/U. σ_min ∝ 1/U is already established;
#      `scaling_sweep` tests the other half, σ_min ∝ t² at fixed U.
#
# Everything here uses SHARP parameters. `random_param_functions` draws each parameter
# from U[0, p] independently per bond, so there is no single value of t_so/t in a sample
# and any ratio dependence is smeared out. The ensemble here comes from reservoir on-site
# disorder alone, leaving the quantities under test deterministic.
#
# Requires Core/singular_values_multiplexing.jl (for `get_ensemble_average`).

using QDELM, LinearAlgebra, Statistics

"""
Deterministic Hamiltonian parameters, with disorder left only in the reservoir on-site
energies so that there is still an ensemble to average over.
"""
function sharp_param_functions(; ϵ_main = 0.5, ϵ_res_disorder = 1.0, ϵb = [0, 0, 1],
        u_intra = 10.0, t = 1.0, t_so = 0.1, u_inter = 0.5)
    QDELM.ParamFunctions(
        ϵ_func_main = () -> ϵ_main,
        ϵ_func_res = () -> rand() * ϵ_res_disorder,
        ϵb_func = () -> ϵb,
        u_intra_func = () -> u_intra,
        t_func = () -> t,
        t_so_func = () -> t_so,
        u_inter_func = () -> u_inter)
end

## ======================== Pauli basis bookkeeping ========================
# B = Pm[:, 2:end] / 2, so column j of B is the (j+1)-th two-qubit Pauli string in the
# order `for a in PauliKeys for b in PauliKeys`. Eigenvectors of G live in this basis,
# which is orthonormal, so Euclidean overlaps there are Hilbert-Schmidt overlaps.

const PAULI_PAIRS = [(a, b) for a in (:σ0, :σx, :σy, :σz)
                     for b in (:σ0, :σx, :σy, :σz)][2:end]
const CLASS_NAMES = [:longitudinal, :transverse_single, :transverse_pair, :mixed]

"Coarse spin content of a two-qubit Pauli string: 3 + 4 + 4 + 4 = 15 strings."
function pauli_class((a, b))
    at, bt = a in (:σx, :σy), b in (:σx, :σy)
    at && bt && return :transverse_pair          # σx/σy on both sites
    !at && !bt && return :longitudinal           # σ0/σz on both: charge-like
    (a === :σ0 || b === :σ0) && return :transverse_single
    return :mixed                                # one transverse, one σz
end

"""
Weight of a subspace (orthonormal columns of `V`) on each class in `CLASS_NAMES`, summing
to 1. Taking a subspace rather than a single vector keeps the answer basis-independent
when the extreme singular value is degenerate.
"""
function class_weights(V::AbstractMatrix)
    w = Dict(c => 0.0 for c in CLASS_NAMES)
    for (j, pair) in enumerate(PAULI_PAIRS)
        w[pauli_class(pair)] += sum(abs2, V[j, :])
    end
    return [w[c] / size(V, 2) for c in CLASS_NAMES]
end
class_weights(v::AbstractVector) = class_weights(reshape(v, :, 1))

"""
Orthonormal 15x5 basis of the Pauli strings invariant under a global spin rotation about
z: σ0⊗σz, σz⊗σ0, σz⊗σz, σx⊗σx+σy⊗σy and σx⊗σy-σy⊗σx. With t_so = 0 the Hamiltonian
commutes with total S_z and the charge observables are spin-blind, so the *measurable*
subspace should be exactly this one and the blind spot its 10-dimensional complement.
"""
function sz_invariant_basis()
    idx = Dict(pair => j for (j, pair) in enumerate(PAULI_PAIRS))
    Q = zeros(length(PAULI_PAIRS), 5)
    Q[idx[(:σ0, :σz)], 1] = 1
    Q[idx[(:σz, :σ0)], 2] = 1
    Q[idx[(:σz, :σz)], 3] = 1
    Q[idx[(:σx, :σx)], 4] = 1 / √2
    Q[idx[(:σy, :σy)], 4] = 1 / √2
    Q[idx[(:σx, :σy)], 5] = 1 / √2
    Q[idx[(:σy, :σx)], 5] = -1 / √2
    return Q
end

## ======================== Spectrum of the ensemble average ========================

"""
Singular values (ascending) of the ensemble-averaged information matrix, together with the
matching directions in the Pauli basis. The directions are the point of this file: σ_min
says only that something is lost, its eigenvector says *what*.
"""
function ensemble_spectrum(; nbr_dots_res, qn_res, ham_param_funcs, nbr_samples,
        t_func = () -> 100, noise_model = QDELM.ShotNoise,
        msf = QDELM.ChargeMeasurements01, b = 0.0147)
    G = get_ensemble_average(; nbr_dots_res, qn_res, ham_param_funcs,
        nbr_samples, t_func, noise_model, msf, b)
    F = eigen(Hermitian(G))                      # eigenvalues ascending
    return (sv = sqrt.(max.(F.values, 0)), vectors = F.vectors)
end

## ======================== Test A: is it the symmetry? ========================

"""
Turn spin-orbit coupling on from zero and watch the blind spot. For each t_so: the full
singular-value spectrum, the number of null directions, and how much of that null subspace
lies in the S_z-invariant operators.

Prediction if spin blindness is the mechanism: at t_so = 0 there are exactly 10 null
directions and their overlap with the invariant subspace is 0, both collapsing as soon as
t_so breaks the symmetry.

`invariant_weight` is normalised per blind direction, so it reads directly: a value of
k/n_null means exactly k of the blind directions lie inside the invariant subspace and are
therefore blind for some reason *other* than the S_z symmetry.
"""
function symmetry_sweep(t_so_range; nbr_dots_res = 2, qn_res = 1, nbr_samples = 30,
        rtol = 1e-6, kwargs...)
    Q = sz_invariant_basis()
    map(t_so_range) do t_so
        sp = ensemble_spectrum(; nbr_dots_res, qn_res, nbr_samples,
            ham_param_funcs = sharp_param_functions(; t_so, kwargs...))
        n_null = count(<(rtol * maximum(sp.sv)), sp.sv)
        blind = sp.vectors[:, 1:max(n_null, 1)]
        (t_so = t_so, sv = sp.sv, n_null = n_null,
            invariant_weight = norm(Q' * blind)^2 / size(blind, 2))
    end
end

"""
Which observables are lost, as one parameter is swept. Returns the Pauli-class weights of
the `n_extreme` worst-measured directions and of the `n_extreme` best-measured ones.

`param_symbol` is any keyword of `sharp_param_functions`; for `:ϵb` pass a range of
vectors, e.g. `[[0, 0, p] for p in 0:0.5:10]`.

Prediction if spin blindness is the mechanism: the worst directions are transverse-spin
and the best are longitudinal (charge-like), and the separation grows as t or ϵb comes to
dominate t_so.
"""
function weight_sweep(param_range, param_symbol; nbr_dots_res = 2, qn_res = 1,
        nbr_samples = 30, n_extreme = 1, kwargs...)
    map(param_range) do p
        pf = sharp_param_functions(; (; param_symbol => p)..., kwargs...)
        sp = ensemble_spectrum(; nbr_dots_res, qn_res, nbr_samples, ham_param_funcs = pf)
        D = length(sp.sv)
        (p = p, sv = sp.sv,
            worst = class_weights(sp.vectors[:, 1:n_extreme]),
            best = class_weights(sp.vectors[:, (D - n_extreme + 1):D]))
    end
end

"""
Test the ratio claim directly. "σ_min depends on (t_so, t) only through t_so/t" means it is
homogeneous of degree zero, so scaling both by λ changes nothing and σ_min is *flat in λ*
along a fixed direction — one 1D sweep per direction instead of a 2D grid, and a sharp
yes/no instead of a surface to interpret.

It will not be flat everywhere: u_intra and the fixed evolution time set absolute scales
that do not move with λ. The λ where flatness breaks is where one of them takes over,
which is the informative part.
"""
function ray_sweep(λ_range, directions; nbr_dots_res = 2, qn_res = 1, nbr_samples = 30,
        kwargs...)
    map(directions) do (t_so0, t0)
        svs = map(λ_range) do λ
            sp = ensemble_spectrum(; nbr_dots_res, qn_res, nbr_samples,
                ham_param_funcs = sharp_param_functions(;
                    t_so = λ * t_so0, t = λ * t0, kwargs...))
            minimum(sp.sv)
        end
        (direction = (t_so0, t0), ratio = t_so0 / t0,
            λ = collect(λ_range), sv_min = svs)
    end
end

## ======================== Test B: is it superexchange? ========================

"Least-squares slope of log(y) against log(x), skipping non-positive entries."
function loglog_slope(x, y)
    xv, yv = collect(x), collect(y)
    keep = [i for i in eachindex(yv) if yv[i] > 0 && xv[i] > 0]
    length(keep) < 2 && return NaN
    lx, ly = log.(xv[keep]), log.(yv[keep])
    return ((lx .- mean(lx))' * (ly .- mean(ly))) / sum(abs2, lx .- mean(lx))
end

"""
Sweep t at fixed large u_intra and half filling. σ_min ∝ 1/U is already confirmed to a few
percent over a decade; superexchange t²/U predicts the other half, a log-log slope of 2
here. Returns the sweep and the fitted slope.
"""
function scaling_sweep(t_range; nbr_dots_res = 2, qn_res = 2, u_intra = 150.0,
        nbr_samples = 30, kwargs...)
    svs = map(t_range) do t
        sp = ensemble_spectrum(; nbr_dots_res, qn_res, nbr_samples,
            ham_param_funcs = sharp_param_functions(; t, u_intra, kwargs...))
        minimum(sp.sv)
    end
    return (t = collect(t_range), sv_min = svs, slope = loglog_slope(t_range, svs))
end
