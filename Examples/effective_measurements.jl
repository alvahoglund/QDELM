using QDELM, Random, Statistics, LinearAlgebra, Distributions, CairoMakie

#Example of efective measurements over time
nbr_dots_res = 3
qn_res = 1
sys = tight_binding_system(2, nbr_dots_res, qn_res)
seed = 39212
hams = QDELM.matrix_representation_hams(QDELM.hamiltonians(sys.grids, seed), sys)
ρ_res = ground_state(hams.res)
t_list = range(0, 30, 10000)

measurement = [matrix_representation(QDELM.p1((2, 1)), sys.H_total)]

S = scrambling_map(sys, measurement, ρ_res, hams.total, t_list)

Pm, Pm_dict = QDELM.pauli_matrix(sys.Hs_main, sys.H_main)

pauli_strings = [(:σ0, :σz), (:σz, :σz), (:σx, :σy)]
pauli_string_labels = [
    L"(\sigma_0 ⊗ \sigma_z)/2", L"(\sigma_z ⊗ \sigma_z)/2", L"(\sigma_x ⊗ \sigma_y)/2"]
overlaps = [abs2.(1/2 * S * Pm[:, Pm_dict[ps]]) for ps in pauli_strings]

fig = Figure(size = (600, 250))
ax = Axis(fig[1, 1], xgridvisible = false, ygridvisible = false,
    ylabel = L"\mathrm{Overlap}", xlabel = L"\tau",
    yticks = [0.005, 0.010, 0.015])
ax.xlabelsize=18
ax.ylabelsize=18

for i in 1:length(pauli_strings)
    lines!(ax, t_list, overlaps[i], label = pauli_string_labels[i], linewidth = 2)
end
ylims!(ax, 0, 0.017)
axislegend(
    ax, position = :rt, orientation = :horizontal, framevisible = false, labelsize = 18,
    patchsize = (15, 10), colgap = 8)
fig

save("Figures\\effective_measurement.png", fig)
