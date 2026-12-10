includet("..\\Core\\singular_values_multiplexing.jl")
using CairoMakie, Statistics, JLD2

nbr_samples_mean = 100
nbr_samples_median = 10
#parameter_range = logrange(0.001, 20, length = 50))
parameter_range = range(0, 15, length = 20)
t_func = () -> 100
settings = [(2, 1), (2, 2)]
noise_model = QDELM.ShotNoise
b = 0.0147   # Hilbert–Schmidt ensemble parameter, only used by ShotNoise
msf = QDELM.ChargeMeasurements01

# Vary SO
ham_param_func_list_so = [QDELM.random_param_functions(t_so = p)x
                          for p in parameter_range]
@time sv_list_setting_so = get_ensemble_average_sv_params_settings(;
    settings, ham_param_func_list = ham_param_func_list_so,
    nbr_samples_mean, nbr_samples_median, t_func, noise_model, msf, b)

save("SingularValues\\Data\\sv_list_setting_so.jld2",
    "sv_list_setting_so", sv_list_setting_so,
    "parameter_range", parameter_range, "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "b", b)

# Vary t
ham_param_func_list_t = [QDELM.random_param_functions(t = p, ϵb = [0, 0, 5])
                         for p in parameter_range]
sv_list_setting_t = get_ensemble_average_sv_params_settings(;
    settings, ham_param_func_list = ham_param_func_list_t, nbr_samples_mean,
    nbr_samples_median, t_func, noise_model, msf, b)
save("SingularValues\\Data\\sv_list_setting_t_temp100_eb5.jld2",
    "sv_list_setting_t", sv_list_setting_t,
    "parameter_range", parameter_range, "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "b", b)

# Vary u_intra
ham_param_func_list_u_intra = [QDELM.random_param_functions(u_intra = p)
                               for p in parameter_range]
sv_list_setting_u_intra = get_ensemble_average_sv_params_settings(;
    settings, ham_param_func_list = ham_param_func_list_u_intra,
    nbr_samples_mean, nbr_samples_median, t_func, noise_model, msf, b)
save("SingularValues\\Data\\sv_list_setting_u_intra.jld2",
    "sv_list_setting_u_intra", sv_list_setting_u_intra,
    "parameter_range", parameter_range, "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "b", b)

# Vary u_inter
ham_param_func_list_u_inter = [QDELM.random_param_functions(u_inter = p)
                               for p in parameter_range]
sv_list_setting_u_inter = get_ensemble_average_sv_params_settings(;
    settings, ham_param_func_list = ham_param_func_list_u_inter,
    nbr_samples_mean, nbr_samples_median, t_func, noise_model, msf, b)
save("SingularValues\\Data\\sv_list_setting_u_inter.jld2",
    "sv_list_setting_u_inter", sv_list_setting_u_inter,
    "parameter_range", parameter_range, "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "b", b)

#Vary ϵ
ham_param_func_list_ϵ = [QDELM.random_param_functions(ϵ_main = p, ϵ_res = p)
                         for p in parameter_range]
sv_list_setting_ϵ = get_ensemble_average_sv_params_settings(;
    settings, ham_param_func_list = ham_param_func_list_ϵ, nbr_samples_mean,
    nbr_samples_median, t_func, noise_model, msf, b)
save("SingularValues\\Data\\sv_list_setting_ϵ.jld2",
    "sv_list_setting_ϵ", sv_list_setting_ϵ,
    "parameter_range", parameter_range, "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "b", b)

#Vary ϵb
ham_param_func_list_ϵb = [QDELM.random_param_functions(ϵb = [0, 0, p])
                          for p in parameter_range]
sv_list_setting_ϵb = get_ensemble_average_sv_params_settings(;
    settings, ham_param_func_list = ham_param_func_list_ϵb, nbr_samples_mean,
    nbr_samples_median, t_func, noise_model, msf, b)
save("SingularValues\\Data\\sv_list_setting_ϵb.jld2",
    "sv_list_setting_ϵb", sv_list_setting_ϵb,
    "parameter_range", parameter_range, "settings", settings,
    "nbr_samples_mean", nbr_samples_mean, "nbr_samples_median", nbr_samples_median,
    "t_func", t_func, "noise_model", noise_model, "b", b)
