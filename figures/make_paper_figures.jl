# builds the paper figures, at fixed cm sizes, into output/paper_figures/. reuses make_figures
# (make_experiment_figures.jl) for the per-directory figures, make_grid_figures for the (alpha,lambda) grid,
# make_policy_s_dist for the baseline comparison between stochastic and deterministic dynamics,
# and make_visits for the visits via exploration (simulations of the exploration-visits branch).
# also writes the eps-greedy and discounting tables (frequency of gamma nash by bias interval).
# reads existing output/*/ data
# usage (from the rl_cheap_talk dir): julia --threads 8 figures/make_paper_figures.jl [OUTDIR | -o OUTDIR]
#   e.g. -o ../revision/figures writes the tikz into the figures directory (default: output/paper_figures/)

using PGFPlotsX
using StatsBase
using Base.Threads
using Printf

include(joinpath(pwd(), "figures/make_experiment_figures.jl"))   # provides make_figures (+ plots.jl, read_data.jl)

# capture repo root now: generating pdfs (latex) changes the working dir, so pwd() is
# unreliable after the first figure. all paths below use ROOT
const ROOT = pwd()

# paper sizing: absolute cm, golden aspect, scale only axis.
# plots.jl reads these globals; plot_unit_scale=10 turns the build's fractional sizes into cm
ratio = (1 + sqrt(5)) / 2          # golden ratio: baseline panel 5.663cm x 3.5cm
plot_unit = "cm"
plot_unit_scale = 10
plot_scale_only_axis = true

# manuscript \linewidth = \textwidth = 6.5in = 16.51cm (11pt article, 1in margins, letterpaper).
# the policy_profiles_* figures are the only ones sized as fractions of \linewidth (plot_policy
# builds its own axis and ignores plot_unit), so pgfsave's standalone document renders them at
# the standalone \linewidth instead of the manuscript's. pin those fractions to absolute cm.
linewidth_cm = 16.51

# line styling for the paper figures (make_figures uses lighter defaults)
lw_value = "2.5pt"             # benchmark + grey equilibria lines
lw_modal = "1.3pt"             # modal outcome (blue) line
jump_value = "jump mark right"  # value lines step right (modal lines stay left, set in make_figures)

# build the two paper grid figures from input_dir (output/hyperparameter_grid); grids are paper-only
#   grid_pmv_*  : per-panel size of the posterior-mean-variance 3x3 grid
#   grid_nash_* : per-panel size of the frequency-of-nash 5x5 grid
#   names       : nothing -> save both; Dict -> save renamed subset
function make_grid_figures(input_dir; step_bias = 0.01f0,
						grid_pmv_w = 0.375, grid_pmv_h = 0.375 * ratio^-1,
						grid_nash_w = 0.27, grid_nash_h = 0.27 * ratio^-1,
						save_dir = joinpath(input_dir, "tikz"),
						pdf_dir = joinpath(input_dir, "pdf"),
						names = nothing)

global set_biases = collect(0.00f0:step_bias:0.5f0)
n_biases, n_simulations = length(set_biases), 1000
grid = TOML.parsefile(joinpath(ROOT, "config.toml"))["hyperparameter_grid"]
set_alpha = Float32.(grid["alpha"])
set_lambda = Float32.(grid["expl_decay"])
n_alpha, n_lambda = length(set_alpha), length(set_lambda)

posterior_mean_variance = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
expected_reward_s = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
expected_reward_r = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
max_max_mass_on_suboptim = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
max_absolute_error = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
is_nash = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
n_episodes = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
is_converged = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
ranks = fill(NaN, n_alpha, n_lambda, n_simulations, n_biases);
babbling_reward_r = fill(NaN, n_alpha, n_lambda, n_biases);

for dir in readdir(input_dir, join = true)
	isdir(dir) || continue
	basename(dir) in ("pdf", "temp", "tikz") && continue   # skip output folders from earlier runs
	println("\nCurrent dir: ", basename(dir))
	config, extracted_data = read_data(dir)
	config != nothing || continue # 
	alpha::Float32, expl_decay::Float32 = config["alpha_s"], config["expl_decay_s"]
	alpha_idx, lambda_idx = findfirst(set_alpha .== alpha), findfirst(set_lambda .== expl_decay)

	expected_reward_s[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["expected_reward_s"]...,dims=2);
	expected_reward_r[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["expected_reward_r"]...,dims=2);
	posterior_mean_variance[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["posterior_mean_variance"]...,dims=2);
	max_max_mass_on_suboptim[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["max_max_mass_on_suboptim"]...,dims=2);
	max_absolute_error[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["max_absolute_error"]...,dims=2);
	is_nash[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["max_max_mass_on_suboptim"]...,dims=2) .< 1f-2 
	n_episodes[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["n_episodes"]...,dims=2);
	is_converged[alpha_idx,lambda_idx,:,:] .= cat(extracted_data["is_converged"]...,dims=2);
	babbling_reward_r[alpha_idx,lambda_idx,:] .= extracted_data["babbling_reward_r"]
end

mean_(x; dims=:) = dropdims(mean(x,dims=dims),dims=dims)
avg_expected_reward_s = mean_(expected_reward_s,dims=3)
avg_expected_reward_r = mean_(expected_reward_r,dims=3)
avg_posterior_mean_variance = mean_(posterior_mean_variance,dims=3)
avg_max_max_mass_on_suboptim = mean_(max_max_mass_on_suboptim,dims=3)
avg_max_absolute_error = mean_(max_absolute_error,dims=3)
avg_is_nash = mean_(is_nash,dims=3)
avg_n_episodes = mean_(n_episodes,dims=3)
avg_is_converged = mean_(is_converged,dims=3)

set_nash, best_nash = get_equilibria(1001)

format_scientific(x) = string(round(x / 10.0^floor(Int, log10(abs(x))), digits=3), " \\times 10^{", floor(Int, log10(abs(x))), "}")

pls_expected_reward_r = Axis[]
pls_posterior_mean_variance = Axis[]
pls_is_gamma_nash = Axis[]
for alpha_idx in 5:-1:1, lambda_idx in 1:1:5
	ylabel_ = lambda_idx == 1 ? string(raw"$",set_alpha[alpha_idx],raw"$") : ""
	xlabel_ = alpha_idx == 1 ? string(raw"$",format_scientific(set_lambda[lambda_idx]),raw"$") : ""
	ylabel_ = lambda_idx == 1 && alpha_idx == 3 ? string(raw"$\alpha$ \quad $",set_alpha[alpha_idx],raw"$") : ylabel_
	xlabel_ = alpha_idx == 1 && lambda_idx == 3 ? string(raw"$",format_scientific(set_lambda[lambda_idx]),raw"$ \\[5pt] $\lambda$") : xlabel_
	axis_style = lambda_idx == 3 && alpha_idx == 3 ? "axis line style={line width=0.75pt}" : ""

	# POSTERIOR MEAN VARIANCE
	pl_posterior_mean_variance = plot_dist(posterior_mean_variance[alpha_idx,lambda_idx,:,:];
									ylabel = ylabel_, xlabel = xlabel_,
									color = "blue",
									ymin=0, ymax=1, n_steps=65,
									additional = "ticks=none",
									width = grid_pmv_w, height = grid_pmv_h);
	pl_posterior_mean_variance = plot_interpolated_val!(pl_posterior_mean_variance, best_nash["posterior_mean_variance"]; color = "red", style = "solid, line width=2.5pt", opacity = 0.4, ymin=0, ymax=1, n_steps=65);
	babbling_posterior_mean_variance = fill(best_nash["posterior_mean_variance"][end],length(set_biases))
	pl_posterior_mean_variance = plot_val!(pl_posterior_mean_variance, babbling_posterior_mean_variance; color = "darkgray", style = "dotted");
	pl_posterior_mean_variance = plot_eq_bound!(pl_posterior_mean_variance,best_nash["posterior_mean_variance"]);

	# IS NASH
	pl_is_gamma_nash = plot_avg(is_nash[alpha_idx,lambda_idx,:,:];
									ylabel = ylabel_, xlabel = xlabel_,
									color = "green!80!black",
									ymin=0,
									ci_flag = false,
									additional = string("ticks=none, ",axis_style),
									width = grid_nash_w, height = grid_nash_h);
	pl_is_gamma_nash = plot_eq_bound!(pl_is_gamma_nash,best_nash["posterior_mean_variance"]);
	@pgf push!(pl_is_gamma_nash, HLine({"color = gray", "style = dashed, very thin", "on layer = axis background"}, 0))
	@pgf push!(pl_is_gamma_nash, HLine({"color = gray", "style = dashed, very thin", "on layer = axis background"}, 1))

	push!(pls_posterior_mean_variance, pl_posterior_mean_variance)
	push!(pls_is_gamma_nash, pl_is_gamma_nash)
end

pl_grid_posterior_mean_variance = @pgf GroupPlot(
							{ group_style = { group_size="3 by 3", raw"horizontal sep = 9.708pt", raw"vertical sep = 6pt" },
   							 }, pls_posterior_mean_variance[[1,3,5,11,13,15,21,23,25]]...);

pl_grid_frequency_nash = @pgf GroupPlot(
							{ group_style = { group_size="5 by 5", raw"horizontal sep = 8.09pt", raw"vertical sep = 5pt" },
   							 }, pls_is_gamma_nash...);

# save plots
tikz_dir = mkpath(save_dir)
pdf_dir = mkpath(pdf_dir)

save_plot(file_name, plot) = (pgfsave(joinpath(tikz_dir, "$file_name.tikz"), plot); pgfsave(joinpath(pdf_dir, "$file_name.pdf"), plot))

plots = [
    	("grid_posterior_mean_variance", pl_grid_posterior_mean_variance),
       	("grid_frequency_nash", pl_grid_frequency_nash),
	]

# when `names` is given, keep only those figures, renamed
names === nothing || (plots = [(names[k], p) for (k, p) in plots if haskey(names, k)])

counter = Atomic{Int}(0)
total_plots = length(plots)

Threads.@threads for (file_name, plot) in plots
    save_plot(file_name, plot)
    atomic_add!(counter, 1)
    print("\rGenerating plots $(counter[])/$total_plots")
    flush(stdout)
end
println()
return nothing

end  # make_grid_figures

# build the sender policy distribution from the stochastic and deterministic baseline sweeps
function make_policy_s_dist(data_sto, data_det)

partition_sto = cat(data_sto["partition"]...,dims=2);
informativeness_sto = cat(data_sto["posterior_mean_variance"]...,dims=2);
partition_det = cat(data_det["partition"]...,dims=2);
informativeness_det = cat(data_det["posterior_mean_variance"]...,dims=2);

# give non-partitional outcomes a separate row for each observed informativeness
tol_I = 1f-7
nonpartitional_I = Float32[]
for I in sort(unique([informativeness_sto[partition_sto .== 0]; informativeness_det[partition_det .== 0]]), rev = true)
	!isempty(nonpartitional_I) && nonpartitional_I[end] - I <= tol_I && continue
	push!(nonpartitional_I, I)
	partition_sto[(partition_sto .== 0) .& (abs.(informativeness_sto .- I) .<= tol_I)] .= -length(nonpartitional_I)
	partition_det[(partition_det .== 0) .& (abs.(informativeness_det .- I) .<= tol_I)] .= -length(nonpartitional_I)
end

# partition of the optimal equilibrium at each bias
optimal_partition = zeros(Int64, 1, length(set_biases))
for bias_idx in 1:length(set_biases)
	global bias = set_biases[bias_idx]
	global reward_matrix_s, reward_matrix_r = gen_reward_matrix()
	optimal_partition[bias_idx] = get_partition(get_best_nash()["best_policy_s"])
end

# always include partitions that are optimal at some bias
min_freq = 0.025   # minimum share of runs reaching a partition at any one bias under either dynamic
max_freq(partition, p) = maximum(mean(partition .== p, dims=1))
set_partitions = sort(unique([partition_sto; partition_det; optimal_partition]), rev = true)   # partition order for ties
set_partitions = [p for p in set_partitions if p in optimal_partition || max_freq(partition_sto, p) >= min_freq || max_freq(partition_det, p) >= min_freq]

# rank all rows by informativeness, keeping the partition order for ties
get_policy_s(p) = convert_partition_to_policy(digits(p-1, base=2, pad=n_states-1))   # inverts get_partition
informativeness = [p < 0 ? nonpartitional_I[-p] : get_posterior_mean_variance(get_policy_s(p)) for p in set_partitions]
partition_rank = [count(informativeness .- I .> tol_I) for I in informativeness]
row_order = sortperm(partition_rank)
set_partitions = set_partitions[row_order]

# labels: posterior mean of each type, a dash for the non-partitional policies
get_posterior_mean(policy_s) = round.(policy_s * get_posterior(policy_s)'T, digits=2)
nonpartitional_label(p) = count(set_partitions .< 0) == 1 ? "--" : string("-- (", raw"$I=", nonpartitional_I[-p], raw"$)")
labels = [p < 0 ? nonpartitional_label(p) : string(raw"$(", join(get_posterior_mean(get_policy_s(p)), ", "), raw")$") for p in set_partitions]

# PARTITION DISTRIBUTION (stochastic above each row line, deterministic below, optimal across both)
pl_policy_s_dist = plot_partition_dist(partition_sto, set_partitions; title = "distribution of sender policies",
													yticklabel = labels, width = H_MAIN * ratio, height = H_MAIN,
													legend = "stochastic", legend_pos = "out_bottom",
													color = "blue!50", yshift = "1.875pt");   # half the line width
pl_policy_s_dist = plot_partition_dist!(pl_policy_s_dist, partition_det, set_partitions; legend = "deterministic", color = "green!55!black!75", yshift = "-1.875pt");
pl_policy_s_dist = plot_partition_dist!(pl_policy_s_dist, optimal_partition, set_partitions; legend = "optimal", color = "red", style = "solid, line width=3.5pt", opacity = 0.4);
# tighter legend, so that it fits inside the panel width
push!(pl_policy_s_dist.options, raw"legend style={font=\footnotesize, column sep = 2pt}")

# informativeness column, with the heading centered over the two-decimal values
right_labels = [raw"\node[anchor=south west, inner sep=0pt, font=\footnotesize] at ([xshift=12pt,yshift=2pt]axis description cs:1,1) {\settowidth{\dimen0}{$0.00$}\makebox[\dimen0][c]{$I$}};"]
for (i, info) in enumerate(informativeness[row_order])
	y = 1 - (i - 0.5) / length(row_order)
	value = @sprintf("%.2f", clamp(info, 0, 1))
	push!(right_labels, raw"\node[anchor=west, inner sep=0pt, font=\footnotesize] at ([xshift=12pt]axis description cs:1," * string(y) * raw") {$" * value * raw"$};")
end
push!(pl_policy_s_dist.options, "extra description/.code={" * join(right_labels, " ") * "}")
pgfsave(joinpath(FIG_DIR, "policy_s_dist.tikz"), pl_policy_s_dist)
pgfsave(joinpath(PDF_DIR, "policy_s_dist.pdf"), pl_policy_s_dist)
return nothing

end  # make_policy_s_dist

# build the visits figure from input_dir (output/visits)
#   visits_* : per-panel size of the 2x5 grid
function make_visits(input_dir; visits_w = 0.264, visits_h = 0.268)

n_biases, n_simulations = length(set_biases), 1000
# tolerance on payoff losses (best reply if loss <= tol)
tol = 1f-6

N_s = zeros(Int64, n_states, n_messages, n_simulations, n_biases);
N_r = zeros(Int64, n_messages, n_actions, n_simulations, n_biases);
payoff_loss_s = fill(NaN32, n_states, n_messages, n_simulations, n_biases);
payoff_loss_r = fill(NaN32, n_messages, n_actions, n_simulations, n_biases);
estimation_error_s = fill(NaN32, n_states, n_messages, n_simulations, n_biases);
estimation_error_r = fill(NaN32, n_messages, n_actions, n_simulations, n_biases);
payoff_loss_at_min_N_s = fill(NaN32, n_simulations, n_biases);
payoff_loss_at_min_N_r = fill(NaN32, n_simulations, n_biases);
is_mutual_best_reply = falses(n_simulations, n_biases)

# visits to (m,0) when m reveals type 0 and a = 0.1
N_r_m0 = Int[]
underestimate_r = Float32[]
avg_type = Float32[]
a = findfirst(A .== 0.1f0)

for bias_idx in 1:n_biases
	# some variables must be global
	global bias = set_biases[bias_idx]
	dir = joinpath(input_dir, join([n_states, n_actions, n_messages, bias, loss_type, dist_type], "_"))
	config = load(joinpath(dir,"config.jld2"))
	global reward_matrix_s, reward_matrix_r = gen_reward_matrix()
	global get_policy = config["policy_type"] == "eps-greedy" ? get_epsgreedy_policy : get_softmax_policy
	results = load(joinpath(dir,"results.jld2"))
	Q_s = results["Q_s"]
	Q_r = results["Q_r"]
	n_visits = results["n_visits"]
	N_s[:,:,:,bias_idx] .= results["N_s"]
	N_r[:,:,:,bias_idx] .= results["N_r"]

	for z in 1:n_simulations
		# get policies at convergence
		policy_s = get_policy(Q_s[:,:,z], 1f-30)
		policy_r = get_policy(Q_r[:,:,z], 1f-30)
		# get true q-matrices
		q_s = get_q_s(policy_r)
		q_r = get_q_r(policy_s)
		# compute payoff loss wrt best reply
		payoff_loss_s[:,:,z,bias_idx] = maximum(q_s, dims=2) .- q_s
		payoff_loss_r[:,:,z,bias_idx] = maximum(q_r, dims=2) .- q_r
		# compute estimation error of the Q-values
		estimation_error_s[:,:,z,bias_idx] = abs.(Q_s[:,:,z] .- q_s)
		estimation_error_r[:,:,z,bias_idx] = abs.(Q_r[:,:,z] .- q_r)
		# exclude off-path messages for the receiver
		off_path_messages = get_off_path_messages(policy_s)
		payoff_loss_r[off_path_messages,:,z,bias_idx] .= NaN
		# payoff loss at the least explored on-path pair
		payoff_loss_at_min_N_s[z,bias_idx] = payoff_loss_s[:,:,z,bias_idx][argmin(N_s[:,:,z,bias_idx])]
		payoff_loss_at_min_N_r[z,bias_idx] = payoff_loss_r[.!off_path_messages,:,z,bias_idx][argmin(N_r[.!off_path_messages,:,z,bias_idx])]
		# check for exact mutual best replies
		mass_on_suboptim_s = get_mass_on_suboptim(policy_s, get_best_reply_s(policy_r))
		mass_on_suboptim_r = get_mass_on_suboptim(policy_r, get_best_reply_r(policy_s))
		is_mutual_best_reply[z,bias_idx] = all(iszero, mass_on_suboptim_s) && all(iszero, mass_on_suboptim_r[.!off_path_messages])

		# receiver's error at b = 0.075
		bias == 0.075f0 || continue
		is_mutual_best_reply[z,bias_idx] && continue
		posterior = get_posterior(policy_s)
		m = findfirst((posterior[1,:] .== 1) .& (policy_r[:,a] .== 1))
		m === nothing && continue
		push!(N_r_m0, N_r[m,1,z,bias_idx])
		push!(underestimate_r, q_r[m,1] - Q_r[m,1,z])
		# average type over all visits to (m,0)
		push!(avg_type, mean(T, weights(n_visits[:,m,1,z])))
	end
end

mid_idx = cld(n_biases, 2)   # middle column, w/ the x label and the legend
axis_style = "major tick length=2pt, title style={yshift=-2pt}"
# x tick labels: best replies, then the payoff loss intervals
xticklabel = [raw"$0.00$", raw"$(0.00,0.25]$", raw"$(0.25,0.50]$", raw"$(0.50,0.75]$", raw"$(0.75,1.00]$", raw"$(1.00,1.25]$"]

pls_expl_visits = Axis[]
pls_estimation_error = Axis[]
for bias_idx in 1:n_biases
	title_ = set_biases[bias_idx] == 0 ? raw"$b = 0$" : string(raw"$b = ",set_biases[bias_idx],raw"$")

	# VISITS VIA EXPLORATION (in thousands)
	pl_expl_visits = plot_by_payoff_loss(N_s[:,:,:,bias_idx] ./ 1000, payoff_loss_s[:,:,:,bias_idx];
									title = title_, xlabel = "", xticklabel = fill("", length(xticklabel)),
									ylabel = bias_idx == 1 ? raw"visits via\\exploration" : "", ylabel_style = "",
									color = "red", tol = tol,
									ymin = 5, ymax = 250,
									additional = axis_style,
									width = visits_w, height = visits_h);
	pl_expl_visits = plot_by_payoff_loss!(pl_expl_visits, N_s[:,:,:,bias_idx] ./ 1000, payoff_loss_s[:,:,:,bias_idx]; tol = tol, min_flag = true, color = "red", style = "densely dashed, thick", mark_size = "1.4pt", mark_fill = "white");
	pl_expl_visits = plot_by_payoff_loss!(pl_expl_visits, N_r[:,:,:,bias_idx] ./ 1000, payoff_loss_r[:,:,:,bias_idx]; tol = tol, color = "blue", mark = "square*", mark_size = "1.36pt");
	pl_expl_visits = plot_by_payoff_loss!(pl_expl_visits, N_r[:,:,:,bias_idx] ./ 1000, payoff_loss_r[:,:,:,bias_idx]; tol = tol, min_flag = true, color = "blue", style = "densely dashed, thick", mark = "square*", mark_size = "1.26pt", mark_fill = "white");
	push!(pl_expl_visits.options,
		"ymode = log",
		"ytick = {5,10,20,40,80,160}",
		bias_idx == 1 ? raw"yticklabels = {$5$,$10$,$20$,$40$,$80$,$160$}" : raw"yticklabels = \empty",
	)
	bias_idx == 1 && push!(pl_expl_visits.options, raw"extra description/.code={\node[anchor=south east, inner sep=1pt] at (axis description cs:0,1) {$\times 10^{3}$};}")

	# MEAN ESTIMATION ERROR
	pl_estimation_error = plot_by_payoff_loss(estimation_error_s[:,:,:,bias_idx], payoff_loss_s[:,:,:,bias_idx];
									xlabel = bias_idx == mid_idx ? "payoff loss" : "", xticklabel = xticklabel,
									ylabel = bias_idx == 1 ? raw"mean estimation\\error" : "", ylabel_style = "",
									color = "red", tol = tol,
									ymin = -0.021, ymax = 0.48,
									additional = axis_style,
									width = visits_w, height = visits_h);
	pl_estimation_error = plot_by_payoff_loss!(pl_estimation_error, estimation_error_r[:,:,:,bias_idx], payoff_loss_r[:,:,:,bias_idx]; tol = tol, color = "blue", mark = "square*", mark_size = "1.36pt");
	push!(pl_estimation_error.options, "ytick = {0,.1,.2,.3,.4}")
	bias_idx != 1 && push!(pl_estimation_error.options, raw"yticklabels = \empty")

	push!(pls_expl_visits, pl_expl_visits)
	push!(pls_estimation_error, pl_estimation_error)
end

# legend below the middle panel
pl_legend = pls_estimation_error[mid_idx]
add_legend!(pl_legend, "sender", "out_bottom")
push!(pl_legend, raw"\addlegendimage{red, only marks, mark=*, mark size=1.85pt}")
add_legend!(pl_legend, "receiver", "out_bottom")
push!(pl_legend, raw"\addlegendimage{blue, only marks, mark=square*, mark size=1.62pt}")
add_legend!(pl_legend, "average", "out_bottom")
push!(pl_legend, raw"\addlegendimage{black, solid, thick, no marks}")
add_legend!(pl_legend, "minimum", "out_bottom")
push!(pl_legend, raw"\addlegendimage{black, densely dashed, thick, no marks}")
# same height for all legend entries
push!(pl_legend.options, raw"legend style={yshift=-3pt, nodes={text height=1.5ex, text depth=0.5ex}}")

pl_visits = @pgf GroupPlot(
							{ group_style = { group_size="$n_biases by 2", raw"horizontal sep = 8pt", raw"vertical sep = 9pt" },
							 }, pls_expl_visits..., pls_estimation_error...);
pgfsave(joinpath(FIG_DIR, "visits.tikz"), pl_visits)
pgfsave(joinpath(PDF_DIR, "visits.pdf"), pl_visits)

# numbers reported in the text (sender, receiver)
is_on_path_r = .!isnan.(payoff_loss_r)
println("minimum visits via exploration: ", minimum(N_s), ", ", minimum(N_r[is_on_path_r]))
println("5th percentile of visits via exploration: ", quantile(N_s[:], 0.05), ", ", quantile(N_r[is_on_path_r], 0.05))
freq_loss_s = mean(payoff_loss_at_min_N_s .> 0.1f0 + tol)
freq_loss_r = mean(payoff_loss_at_min_N_r .> 0.1f0 + tol)
println("frequency of payoff loss > 0.1 at the least explored pair: ", freq_loss_s, ", ", freq_loss_r)
println("simulations converging to a Nash equilibrium: ", count(is_mutual_best_reply), " of ", length(is_mutual_best_reply))
is_mutual_best_reply_ = reshape(is_mutual_best_reply, 1, 1, n_simulations, n_biases)
is_best_reply_s = payoff_loss_s .<= tol
is_best_reply_r = payoff_loss_r .<= tol
println("mean estimation error (best replies, all): ", mean(estimation_error_s[is_best_reply_s]), ", ", mean(estimation_error_r[is_best_reply_r]))
println("mean estimation error (best replies, Nash): ", mean(estimation_error_s[is_best_reply_s .& is_mutual_best_reply_]), ", ", mean(estimation_error_r[is_best_reply_r .& is_mutual_best_reply_]))
is_large_loss_s = payoff_loss_s .> 0.3f0 + tol
is_large_loss_r = payoff_loss_r .> 0.3f0 + tol
println("mean estimation error (payoff loss > 0.3, all): ", mean(estimation_error_s[is_large_loss_s]), ", ", mean(estimation_error_r[is_large_loss_r]))
println("mean estimation error (payoff loss > 0.3, Nash): ", mean(estimation_error_s[is_large_loss_s .& is_mutual_best_reply_]), ", ", mean(estimation_error_r[is_large_loss_r .& is_mutual_best_reply_]))
println("simulations not converging to a Nash equilibrium at b = 0.075: ", count(.!is_mutual_best_reply[:,set_biases .== 0.075f0]))
println("at b = 0.075, receiver takes action 0.1 following a message revealing type 0: ", length(avg_type))
if !isempty(avg_type)
	println("average underestimate of the payoff of action 0: ", mean(underestimate_r))
	println("visits to (m,0) via exploration: ", extrema(N_r_m0))
	println("average type over all visits to (m,0): ", extrema(avg_type))
end

return nothing

end  # make_visits

# frequency of gamma nash at b = 0 and over each bias interval (lo, hi]
function write_nash_table(filename, header, table_rows, label)
	bias_lo = [0.0f0, 0.1f0, 0.2f0, 0.3f0, 0.4f0]
	bias_hi = [0.1f0, 0.2f0, 0.3f0, 0.4f0, 0.5f0]
	lines = [header]
	for i in 1:length(table_rows)
		name, alpha, data = table_rows[i]
		line = string("        ", name)
		if alpha != nothing
			line = string(line, raw" & $", @sprintf("%.3f", alpha), raw"$")
		end
		is_gamma_nash = cat(data["max_max_mass_on_suboptim"]...,dims=2) .< gtol
		# frequency of gamma nash at b = 0
		freq_nash = mean(is_gamma_nash[:, set_biases .== 0.0f0])
		line = string(line, raw" & $", @sprintf("%.2f", freq_nash), raw"$")
		# frequency of gamma nash in each bias interval
		for k in 1:length(bias_lo)
			freq_nash = mean(is_gamma_nash[:, bias_lo[k] .< set_biases .<= bias_hi[k]])
			line = string(line, raw" & $", @sprintf("%.2f", freq_nash), raw"$")
		end
		push!(lines, string(line, " \\\\"))
		i == 1 && push!(lines, raw"        \midrule")
	end
	footer = raw"""        \bottomrule
    \end{tabular}}
    \caption{\rev{Frequency of simulations in which both agents place less than $0.01$ probability mass on suboptimal actions across all states (on-path messages for the receiver), averaged across bias levels in each interval (1000 simulations per bias).}}
    \label{tab:LABEL}
\end{table}"""
	push!(lines, replace(footer, "LABEL" => label))
	open(joinpath(FIG_DIR, filename), "w") do file
		write(file, join(lines, "\n"))
	end
end

# numbers reported in the text for the positive discount factor
function show_discounting_statistics(data; tol = 1f-6)
	_, best_nash = get_equilibria(length(set_biases))
	posterior_mean_variance = cat(data["posterior_mean_variance"]...,dims=2)
	is_more_informative = posterior_mean_variance .> best_nash["posterior_mean_variance"]' .+ tol
	println("frequency more informative than the optimal equilibrium for b in (0.2,0.3]: ", mean(is_more_informative[:,0.2f0 .< set_biases .<= 0.3f0]))
	is_high_bias = set_biases .> 0.3f0
	println("frequency more informative than babbling for b > 0.3: ", mean(is_more_informative[:,is_high_bias]))
	max_mass_on_suboptim_s = cat(data["max_mass_on_suboptim_s"]...,dims=2)
	max_mass_on_suboptim_r = cat(data["max_mass_on_suboptim_r"]...,dims=2)
	freq_best_reply_s = mean(max_mass_on_suboptim_s[:,is_high_bias] .< gtol)
	freq_best_reply_r = mean(max_mass_on_suboptim_r[:,is_high_bias] .< gtol)
	println("frequency of approximate best replies for b > 0.3 (sender, receiver): ", freq_best_reply_s, ", ", freq_best_reply_r)
	reward_s = cat(data["expected_reward_s"]...,dims=2)
	reward_r = cat(data["expected_reward_r"]...,dims=2)
	is_better_s = reward_s .> data["babbling_reward_s"]' .+ tol
	is_better_r = reward_r .> data["babbling_reward_r"]' .+ tol
	println("frequency both agents better off than under babbling for b > 0.3: ", mean(is_better_s[:,is_high_bias] .& is_better_r[:,is_high_bias]))
end

const STEP_BIAS  = 0.005f0                                            # baseline + robustness + eps-greedy + discounting

# output dir from args: -o/--outdir OUTDIR, -o=OUTDIR, or bare positional (default output/paper_figures/)
# relative paths resolve against ROOT (latex moves the working dir during pdf generation)
function parse_outdir(args, default)
	out = default
	skip = false
	for (k, a) in enumerate(args)
		if skip
			skip = false
		elseif (a == "-o" || a == "--outdir") && k < length(args)
			out = args[k+1]; skip = true
		elseif startswith(a, "-o=") || startswith(a, "--outdir=")
			out = split(a, "=", limit = 2)[2]
		elseif !startswith(a, "-")
			out = a
		end
	end
	return isabspath(out) ? out : abspath(joinpath(ROOT, out))
end

const FIG_DIR    = parse_outdir(ARGS, "output/paper_figures")               # tikz + pdf output
const PDF_DIR    = joinpath(FIG_DIR, "pdf")

# heights (fractional unit; x10 -> cm)
const H_MAIN  = 0.35         # 3.5000 cm  (baseline expected_rewards, posterior_mean_variance_modal)
const H_ROB   = 0.2625       # 2.6250 cm  (robustness expected_rewards panels)
const H_ERROR = 0.35 * ratio / 2   # 2.8316 cm  (optimization_errors 2x2 panels; = width/2)

# the single parameter sub-directory inside an output/* directory (what read_data expects)
function data_subdir(out_dir)
	subs = filter(isdir, readdir(out_dir, join = true))
	subs = setdiff(subs, joinpath.(out_dir, ["pdf", "temp", "tikz"]))
	length(subs) == 1 || @warn "expected one parameter sub-dir in $out_dir, found $(length(subs)); using the first" subs
	return first(subs)
end

mkpath(FIG_DIR); mkpath(PDF_DIR)

# shared expected-rewards legend, set in the paper's 11pt Latin Modern font
pl_reward_legend = @pgf Axis({hide_axis, scale_only_axis, width = "1pt", height = "1pt",
	xmin = 0, xmax = 1, ymin = 0, ymax = 1,
	legend_style = {at = "(0,0)", anchor = "center", legend_columns = -1, column_sep = "3.5pt"}},
	LegendImage({only_marks, mark = "square*", fill = "blue", draw = "blue", opacity = 0.6}), LegendEntry("simulations"),
	LegendImage({color = "red", solid, line_width = lw_value, opacity = 0.4, blend_mode = "multiply"}), LegendEntry("optimal equilibrium"),
	LegendImage({color = "darkgray", dotted, blend_mode = "multiply"}), LegendEntry("babbling equilibrium"))
reward_legend = TikzPicture(raw"\fontencoding{T1}\fontfamily{lmr}\fontsize{10.95}{13.6}\selectfont", pl_reward_legend)
pgfsave(joinpath(FIG_DIR, "legend_expected_rewards.tikz"), reward_legend)
pgfsave(joinpath(PDF_DIR, "legend_expected_rewards.pdf"), reward_legend)

# ---- baseline figures (from output/basecase) ----
println("\n[paper figures] baseline (output/basecase)")
set_biases = collect(0.00f0:STEP_BIAS:0.5f0)
sto_dir = data_subdir(joinpath(ROOT, "output/basecase"))
config_sto, data_sto = read_data(sto_dir)
make_figures(sto_dir, data_sto;
	step_bias = STEP_BIAS, main_height = H_MAIN, error_height = H_ERROR, expected_hsep = "72pt",
	# tighter layout for policy_profiles_learned_vs_equilibria
	cmp_panel = "$(round(0.20 * linewidth_cm, digits=4))cm", cmp_gap = "50pt", cmp_vsep = "8pt", cmp_tickfont = raw"\scriptsize",
	policy_panel = "$(round(0.25 * linewidth_cm, digits=4))cm",
	save_dir = FIG_DIR, pdf_dir = PDF_DIR,
	names = Dict(
		"expected_rewards"                      => "expected_rewards",
		"posterior_mean_variance_modal"         => "posterior_mean_variance_modal",
		"optimization_errors"                   => "optimization_errors",
		"policy_profiles_learned_sample"        => "policy_profiles_learned_sample",
		"policy_profiles_learned_vs_equilibria" => "policy_profiles_learned_vs_equilibria",
		"state_action_distribution_learned_vs_equilibria" => "state_action_distribution_learned_vs_equilibria",
	))

# ---- sender policy distribution (from output/basecase and output/basecase_det) ----
println("\n[paper figures] sender policy distribution (output/basecase, output/basecase_det)")
_, data_det = read_data(data_subdir(joinpath(ROOT, "output/basecase_det")))
make_policy_s_dist(data_sto, data_det)

# ---- robustness figures: output/* directory => paper figure name ----
robustness = [
	("output/3states",       "expected_rewards_3states"),
	("output/9states",       "expected_rewards_9states"),
	("output/less_messages", "expected_rewards_3messages"),
	("output/more_messages", "expected_rewards_9messages"),
	("output/less_actions",  "expected_rewards_9actions"),
	("output/more_actions",  "expected_rewards_21actions"),
	("output/power32",       "expected_rewards_power32"),
	("output/fourthpower",   "expected_rewards_fourth"),
	("output/increasing",    "expected_rewards_increasing"),
	("output/decreasing",    "expected_rewards_decreasing"),
]
for (out, paper_name) in robustness
	println("\n[paper figures] robustness ($out -> $paper_name)")
	make_figures(data_subdir(joinpath(ROOT, out));
		step_bias = STEP_BIAS, main_height = H_ROB, expected_hsep = "72pt",
		save_dir = FIG_DIR, pdf_dir = PDF_DIR,
		names = Dict("expected_rewards" => paper_name))
end

# ---- grids (from output/hyperparameter_grid) ----
# grid panel sizes: 3x3 panel 4.3147cm x 2.6667cm ; 5x5 panel 2.5cm x 1.25cm
println("\n[paper figures] grids (output/hyperparameter_grid)")
make_grid_figures(joinpath(ROOT, "output/hyperparameter_grid");
	grid_pmv_w = 0.43147, grid_pmv_h = 0.26667,
	grid_nash_w = 0.25,   grid_nash_h = 0.125,
	save_dir = FIG_DIR, pdf_dir = PDF_DIR,
	names = Dict(
		"grid_posterior_mean_variance" => "grid_posterior_mean_variance",
		"grid_frequency_nash"          => "grid_frequency_nash",
	))

# ---- eps-greedy table (from output/basecase and output/epsilon_greedy) ----
println("\n[paper figures] eps-greedy table (output/basecase, output/epsilon_greedy)")
set_biases = collect(0.00f0:STEP_BIAS:0.5f0)
header = raw"""
\begin{table}[H]
    \centering
    \rev{\begin{tabular}{cccccccc}
        \toprule
        & & \multicolumn{6}{c}{$b$} \\
        \cmidrule(lr){3-8}
        Exploration method & $\alpha$ & $0.0$ & $(0.0, 0.1]$ & $(0.1, 0.2]$ & $(0.2, 0.3]$ & $(0.3, 0.4]$ & $(0.4, 0.5]$ \\
        \midrule"""
table_rows = [("Softmax (baseline)", config_sto["alpha_s"], data_sto)]
for alpha in [0.1, 0.01, 0.005, 0.001]
	_, data_eps = read_data(joinpath(ROOT, "output/epsilon_greedy", "$(alpha)_$(alpha)_2.5e-6_2.5e-6_0.5_0.5_random"))
	push!(table_rows, (raw"$\varepsilon$-greedy", alpha, data_eps))
end
write_nash_table("frequency_nash_eps_greedy.tex", header, table_rows, "eps-greedy")

# ---- discounting table (from output/basecase and output/discounting) ----
println("\n[paper figures] discounting table (output/basecase, output/discounting)")
config_discounting, data_discounting = read_data(data_subdir(joinpath(ROOT, "output/discounting")))
header = raw"""
\begin{table}[H]
    \centering
    \rev{\begin{tabular}{ccccccc}
        \toprule
        & \multicolumn{6}{c}{$b$} \\
        \cmidrule(lr){2-7}
        $\gamma$ & $0.0$ & $(0.0, 0.1]$ & $(0.1, 0.2]$ & $(0.2, 0.3]$ & $(0.3, 0.4]$ & $(0.4, 0.5]$ \\
        \midrule"""
table_rows = [(raw"$0$ (baseline)", nothing, data_sto), (string(raw"$", config_discounting["delta"], raw"$"), nothing, data_discounting)]
write_nash_table("frequency_nash_discounting.tex", header, table_rows, "discounting")
show_discounting_statistics(data_discounting)

# ---- visits via exploration (from output/visits) ----
println("\n[paper figures] visits via exploration (output/visits)")
set_biases = [0.0f0, 0.025f0, 0.075f0, 0.175f0, 0.375f0]
make_visits(data_subdir(joinpath(ROOT, "output/visits")))

println("\n[paper figures] done -> $FIG_DIR")
