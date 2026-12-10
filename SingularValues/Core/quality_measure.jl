# What the smallest singular value of the ensemble average actually measures.
#
# With the optimal linear estimator and a Hilbert-Schmidt prior of variance b, the
# reconstruction error along eigendirection i of the information matrix is exactly
#
#     MSE_i = 1 / (1/b + M σ_i²)
#
# This is not an approximation: with B orthonormal it is `mse_theory` rewritten in its own
# eigenbasis, and the two agree to 10 significant digits. Two consequences are worth
# stating explicitly in a paper that uses σ_min as its figure of merit:
#
#   * σ_min FIXES the worst-case reconstruction error. It is not merely correlated with it.
#   * The measurement cost of a given accuracy scales as 1/σ_min², so one decade in σ_min
#     is two decades in the number of measurements.
#
# `get_ensemble_average` returns the information per scrambling map at unit shot noise, so
# M below counts multiplexed maps (times shots per map): F_total = M · G_avg. This matches
# `svd_lists_multiplexing_fromG`, which sums G over the multiplexed maps.
#
# Requires Core/singular_values_multiplexing.jl.

using LinearAlgebra, Statistics

"Per-direction MSE of the optimal linear estimator, from singular values of G_avg."
mse_from_sv(sv, b; M = 1) = 1 ./ (1 / b .+ M .* sv .^ 2)

"Total (trace) MSE summed over all directions."
total_mse(sv, b; M = 1) = sum(mse_from_sv(sv, b; M = M))

"Worst-case MSE over unit-norm targets; controlled entirely by σ_min."
worst_mse(sv, b; M = 1) = 1 / (1 / b + M * minimum(sv)^2)

"""
Multiplexed measurements needed to bring the worst direction's variance down to
`reduction` times the prior. `reduction = 0.5` gives the natural scale M* = 1/(b σ_min²).

Returns `Inf` for a singular direction, which is the correct answer: a symmetry-forbidden
observable is never learned, at any budget.
"""
function measurements_needed(σ_min, b; reduction = 0.5)
    σ_min > 0 || return Inf
    return (1 / reduction - 1) / (b * σ_min^2)
end

"""
Fraction of the total MSE carried by the single worst direction.

This is the validity check for using σ_min as *the* quality measure: it is a faithful
summary of overall reconstruction quality exactly when this fraction is large, and it
rises towards 1 as M grows, because the sum is eventually dominated by its smallest
singular value. Below that budget the measure is reporting a direction that contributes
almost nothing to the total error.
"""
worst_mse_fraction(sv, b; M = 1) = worst_mse(sv, b; M = M) / total_mse(sv, b; M = M)

"Ranks of a vector, ties broken arbitrarily."
_ranks(v) = invperm(sortperm(v))

"""
Spearman correlation between σ_min and total MSE across a set of parameter points.

σ_min ranks settings the same way the full information content does when this is close to
-1 (larger σ_min <=> smaller error). A value far from -1 means the worst direction and the
overall quality disagree about which settings are good.
"""
function sigma_min_rank_agreement(sv_points, b; M = 1)
    length(sv_points) < 3 && return NaN
    σ = [minimum(sv) for sv in sv_points]
    mse = [total_mse(sv, b; M = M) for sv in sv_points]
    return cor(float.(_ranks(σ)), float.(_ranks(mse)))
end
