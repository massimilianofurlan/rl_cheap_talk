# sources: Turocy (2005), Bland and Turocy (2026), Gambit (src/solvers/path, src/solvers/logit)

# primitives and policies
# T, M, A: sets of states t, messages m and actions a
# p: prior on T (uniform in the computation)
# b, τ: sender bias and logit temperature
# π_S(m|t): probability that the sender chooses m in state t
# π_R(a|m): probability that the receiver chooses a after m
# ρ(a|t) = Σ_m π_S(m|t) π_R(a|m): induced probability of action a given state t
# μ: vector of posterior means, with μ_m = E_{p,π_S}[t|m] for each m in M

# AQRE equations
# quadratic loss: receiver's logit policy depends on m only through μ_m (b fixed)
# π_R(a|m) = exp(-(a - μ_m)^2/τ) / Σ_{a'} exp(-(a' - μ_m)^2/τ)
# q_S(t,m) = -Σ_a π_R(a|m) (a - t - b)^2
# π_S(m|t) = exp(q_S(t,m)/τ) / Σ_{m'} exp(q_S(t,m')/τ)
# μ_hat(μ,τ)[m] = [Σ_t t p(t) π_S(m|t)] / [Σ_t p(t) π_S(m|t)]
# AQRE: fixed point μ = μ_hat(μ,τ)

# AQRE branches
# branch: curve of AQRE in y = (μ, log τ) along which the same messages have equal posterior means
# G(μ,τ) = μ - E[t] - P (μ_hat(μ,τ) - E[t]) = 0 on the branch, P averages over messages w/ equal means
# if b = 0, P also keeps profiles symmetric around 1/2

# AQRE branches searched
# forward: start from babbling at τ = 0.5 (the only AQRE there), follow all branches through all bifurcation points found
# between messages the receiver policies and the posteriors are exponential tilts w/ slopes 2 Δμ/τ and 2 ΔE[a]/τ
# since dE/dslope = V <= 1/4 (strict for actions), |Δμ_hat| < |Δμ|/(4 τ^2) for Δμ != 0
# backward: start near each monotone partitional Nash equilibrium w/ strict preferences across cells, follow towards higher τ
# a trace stops at an approximate Nash equilibrium, when distinct posterior means coincide, at τ = 0.5, back at its first point, or fails
# approximate Nash: max interim regret (sender in each state, receiver after each message) <= regret_tol * payoff range
# stop at an approximate Nash equilibrium if the AQRE residual is <= min(regret_tol * payoff range / 2, 2 τ logit_tol)
# failed trace moving to lower τ: accept the last point as a Nash end if it is a γ-nash (gtol) and the AQRE residual is <= aqre_tol
# to establish a Nash limit in either search require AQRE residual <= aqre_tol and contraction of μ_hat around the cell means for all lower τ
# the backward search uses all messages, so it may miss limits w/ off-path messages
# warning: branches not connected to babbling whose ends are all non-partitional equilibria are not found
# warning: an unresolved orientation change stops the trace at the last accepted point

# continuation (both figures), step h <= step_size (default 0.00025)
# predictor: y_pred = y + h v, v unit tangent at y with v' v_previous > 0
# corrector: Newton steps to y_new with G(y_new) = 0 and v' (y_new - y_pred) = 0
# reject step if a Newton step is longer than h or the contraction rate > max_contraction, then h <- h / max_decel (fails if h < min_step_size)
# after an accepted step h grows by up to max_decel (at most step_size)

# orientation: sign of det [J; v'], J Jacobian of G. reduce h if the orientation changes unless two posterior means coincide
# bifurcation points: sign change of a test function (compare signs outside test_tol for symmetric and reflection)
# symmetric: 1 - 4 V(t|m) V(a|m) / τ^2 for messages m, l w/ equal means (zero where they can separate)
# asymmetric: μ_l - μ_m for messages m, l w/ distinct means
# reflection (b = 0, profile symmetric around 1/2): det(I - B' dμ_hat/dμ B), B basis of the directions that keep ties and break the symmetry
# at a sign change solve for the bifurcation point on the symmetric branch (each point once)
# at asymmetric: trace the symmetric branch both ways
# at symmetric: trace each new branch from a predictor along its split (group splits into lower and upper messages)
# at symmetric w/ b = 0 and profile symmetric around 1/2: also the symmetric part of each split
# at reflection: trace the new branch along the null direction of I - B' dμ_hat/dμ B

# AQRE branches figure (aqre_branches.pdf)
# all branches found, drawn for τ in [10^-2.5, 0.5]
# lighter: at least one Nash end, none matching a monotone partition w/ strict preferences across cells
# dashed: failed trace unless the last point is accepted as a γ-nash
# orange: mean informativeness across learning runs (10th and 90th percentiles)
# aqre_branches_computed.pdf: same branches as computed (no window)

# AQRE paths to the principal branch (reachability.pdf)
# connected: babbling or a path between babbling and an AQRE satisfying the contraction condition for the partition
# approximate_only: the forward search matches the partition at a Nash end but the connection remains unresolved
# no_aqre_limit: some sender type does not strictly prefer its own cell
# no_path_found: no match, both searches finish w/out failures
# unresolved: no match, some step failed (including bifurcation points not followed)
# record the temperature, AQRE residual, max regret (ex-ante and interim) and contraction check for each Nash end

using NonlinearSolve
using ArgParse
using LinearAlgebra
using JLD2
using PGFPlotsX
using ProgressMeter
using StatsBase
using Random
using TOML

# load files
macro names(arg...) string.(arg) end
include("rl_agents.jl")
include("analysis.jl")
include("nash.jl")
include("figures/plots.jl")

# figure settings
push!(PGFPlotsX.CLASS_OPTIONS, "11pt")
push!(PGFPlotsX.CUSTOM_PREAMBLE, raw"\usepgfplotslibrary{fillbetween}")
ratio = (1 + sqrt(5)) / 2
plot_unit = "cm"
plot_unit_scale = 10
plot_scale_only_axis = true
lw_value = "2.5pt"

function parse_commandline()
    arg_settings = ArgParseSettings()
    @add_arg_table! arg_settings begin
        "--n_states", "-n"
            arg_type = Int64
            help = "number of states of the world (messages: n_states, actions: 2*n_states-1)"
            default = 3
            range_tester = x -> x > 1
        "--n_simulations", "-N"
            arg_type = Int64
            help = "number of learning runs in each panel of the AQRE branches figure"
            default = 1000
            range_tester = x -> x > 0
        "--biases", "-b"
            arg_type = Float64
            nargs = '+'
            help = "biases of the panels of the AQRE branches figure"
            default = [0.0, 0.1, 0.375]
        "--step_bias"
            arg_type = Float64
            help = "space between the biases of the reachability figure in [0.0,0.5], as in the stored learning runs"
            default = 0.01
        "--step_size"
            arg_type = Float64
            help = "largest step of the traces in y = (μ, log τ), for both figures"
            default = 0.00025
            range_tester = x -> x > 0
        "--in_dir", "-i"
            help = "directory containing the simulation runs (default: output/<n_states>states)"
        "output_dir"
            default = joinpath(@__DIR__, "output/aqre")
            help = "figure output directory"
    end
    return parse_args(arg_settings)
end

const args = parse_commandline()
const n_states = args["n_states"]
const n_messages = n_states
const n_actions = 2 * n_states - 1
const biases = args["biases"]
const reachability_biases = 0.0:args["step_bias"]:0.5
const n_simulations = args["n_simulations"]
const trace_step_size = args["step_size"]
const temp_min = 10^-2.5          # lower end of the figure window, for drawing and the learning record only
const temp_max = 0.5

# tolerances for AQRE
const corrector_tol = 1e-10     # tolerance on convergence of the corrector (length of a Newton step)
const aqre_tol = 1e-10          # tolerance on AQRE (branch starts, bifurcation points, failed traces and Nash limit checks)
const equal_tol = 1e-8          # tolerance on equality (posterior means, symmetry around 1/2, babbling, bifurcation points)
const test_tol = 1e-8           # tolerance on zeros of test functions
const solver_tol = 1e-12        # absolute tolerance of the trust region solver of the bifurcation points
const rank_tol = 1e-10          # relative tolerance on singular values (rank of the Jacobian at bifurcation points)
const ptol = 0.001f0            # tolerance on probabilities (partitional, as in main.jl)
# step control of the traces
const max_decel = 1.1           # largest factor by which the step shrinks or grows after a step
const max_contraction = 0.6     # maximum contraction rate of the corrector (step rejected if above)
const contraction_eta = 0.1     # offset avoiding cancellation in the contraction rate
const max_corrector_iter = 100  # Newton steps allowed per predictor step
const min_step_size = 1e-8      # minimum step size (trace fails if below)
const regret_tol = 1e-6         # tolerance on Nash (max interim regret <= regret_tol * payoff range)
const logit_tol = 1e-3          # tolerance on the receiver's logit response at a Nash end (total variation)
const gtol = 1f-5               # tolerance on gamma-nash at the last point of a failed trace (gamma < gtol)

# game settings
const T = collect(0:1f0/(n_states-1):1)
const A = collect(0:1f0/(n_actions-1):1)
const loss_type = "quadratic"
const dist_type = "uniform"
global bias::Float32 = 0.0f0
const reward_matrix_s, reward_matrix_r = gen_reward_matrix()
const p_t = gen_distribution()

# babbling rewards for initialization
const babbling_actions = argmax_(reward_matrix_r * p_t)
global babbling_reward_s::Float32 = mean(p_t'reward_matrix_s[a,:] for a in babbling_actions)
const babbling_reward_r::Float32 = mean(p_t'reward_matrix_r[a,:] for a in babbling_actions)

# baseline learning settings
const config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))["basecase"]
const n_max_episodes = config["n_max_episodes"]
const q_init = config["q_init"]
const convergence_threshold = config["convergence_threshold"]
const rtol = 0.001f0
const alpha_s::Float32 = config["alpha_s"]
const alpha_r::Float32 = config["alpha_r"]
const get_policy = get_softmax_policy
const expl_decay_s::Float32 = config["expl_decay_s"]
const expl_decay_r::Float32 = config["expl_decay_r"]
const expl0_s = Float32(temp_max)
const expl0_r = Float32(temp_max)
const expl_s = [max(expl0_s * exp(-expl_decay_s*(ep-1)), 1f-30) for ep in 1:n_max_episodes]
const expl_r = [max(expl0_r * exp(-expl_decay_r*(ep-1)), 1f-30) for ep in 1:n_max_episodes]

# game settings for AQRE (Float64)
const aqre_T = collect(0:1/(n_states-1):1)
const aqre_A = collect(0:1/(n_actions-1):1)
const aqre_p_t = ones(n_states) / n_states
global aqre_bias::Float64 = 0.0
const aqre_reward_matrix_s = [-abs2(a - t - aqre_bias) for a in aqre_A, t in aqre_T]
const temp_direction = vcat(zeros(n_messages), 1.0)         # direction of log τ in y = (μ, log τ)

function set_bias(b::Float64)
    # update bias and sender rewards
    global bias = Float32(b)
    global aqre_bias = b
    reward_matrix_s[:,:] = first(gen_reward_matrix())
    aqre_reward_matrix_s[:,:] = [-abs2(a - t - b) for a in aqre_A, t in aqre_T]
    global babbling_reward_s = mean(p_t'reward_matrix_s[a,:] for a in babbling_actions)
end

# AQRE equations and derivatives

function get_softmax!(x::AbstractArray{Float64,1})
    # replace x by its softmax and return the log of the sum of its exponentials
    max_val = maximum(x)
    x .= exp.(x .- max_val)
    cum_sum = sum(x)
    x ./= cum_sum
    return max_val + log(cum_sum)
end

function get_aqre_policies(point::Array{Float64,1}; policy_s = zeros(n_states,n_messages), policy_r = zeros(n_messages,n_actions), posterior = zeros(n_messages,n_states), mean_hat = zeros(n_messages))
    # logit policies, posterior p(t|m) and posterior means μ_hat induced by y = (μ, log τ)
    temp = exp(point[end])
    # E[-(a-t)^2|m] = -(a-E[t|m])^2 - V(t|m), and V(t|m) cancels in the softmax
    policy_r .= .-abs2.(aqre_A' .- view(point,1:n_messages)) ./ temp
    foreach(get_softmax!, eachrow(policy_r))
    for t in 1:n_states, m in 1:n_messages
        policy_s[t,m] = sum(aqre_reward_matrix_s[a,t] * policy_r[m,a] for a in 1:n_actions) / temp
    end
    # compute p(t|m) in logs: log p(t) + log π_S(m|t) (numerically stable if m is almost never sent)
    posterior .= policy_s'
    for t in 1:n_states
        view(posterior,:,t) .+= log(aqre_p_t[t]) - get_softmax!(view(policy_s,t,:))
    end
    foreach(get_softmax!, eachrow(posterior))
    for m in 1:n_messages
        mean_hat[m] = sum(posterior[m,t] * aqre_T[t] for t in 1:n_states)
    end
    return policy_s, policy_r, posterior, mean_hat
end

get_aqre_policy_s(point::Array{Float64,1}) = Float32.(first(get_aqre_policies(point)))     # for analysis.jl

function get_aqre_residual(point::Array{Float64,1}, mean_hat::Array{Float64,1} = last(get_aqre_policies(point)))
    # max_m |μ_m - μ_hat_m(μ,τ)|, zero at an AQRE
    return maximum(m -> abs(point[m] - mean_hat[m]), 1:n_messages)
end

function get_aqre_jacobian(point::Array{Float64,1}; jacobian = zeros(n_messages,n_messages+1), buffers...)
    # derivatives of μ_hat with respect to μ and s = log τ
    policy_s, policy_r, posterior, mean_hat = get_aqre_policies(point; buffers...)
    temp = exp(point[end])
    fill!(jacobian, 0.0)
    for k in 1:n_messages
        # dπ_R(a|k)/dμ_k = (2/τ)π_R(a|k)(a-E[a|k]) and dπ_R(a|k)/ds = π_R(a|k)((a-μ_k)^2-E[(a-μ_k)^2|k])/τ
        mean_a, mean_loss = 0.0, 0.0
        for a in 1:n_actions
            mean_a += policy_r[k,a] * aqre_A[a]
            mean_loss += policy_r[k,a] * abs2(aqre_A[a] - point[k])
        end
        for t in 1:n_states
            # derivatives of q_S(t,k)/τ with respect to μ_k and s
            dq_dmean, dq_dtemp = 0.0, 0.0
            for a in 1:n_actions
                dq_dmean += aqre_reward_matrix_s[a,t] * policy_r[k,a] * (aqre_A[a] - mean_a) * 2 / temp^2
                dq_dtemp += aqre_reward_matrix_s[a,t] * policy_r[k,a] * ((abs2(aqre_A[a] - point[k]) - mean_loss) / temp - 1) / temp
            end
            for m in 1:n_messages
                # dμ_hat_m/d(q_S(t,k)/τ) = p(t|m)(t-μ_hat_m)(δ_mk-π_S(k|t))
                response = posterior[m,t] * (aqre_T[t] - mean_hat[m]) * ((m == k) - policy_s[t,k])
                jacobian[m,k] += response * dq_dmean
                jacobian[m,end] += response * dq_dtemp
            end
        end
    end
    return jacobian
end

# messages with the same posterior mean

function get_aqre_projection(posterior_mean::Array{Float64,1})
    # P projects onto allowed changes: μ = E[t] + P(μ-E[t])
    # μ_m = μ_l is preserved by averaging over the messages with the same mean
    near = abs.(posterior_mean .- posterior_mean') .< equal_tol
    reflected = aqre_bias == 0 && maximum(abs, posterior_mean + reverse(posterior_mean) .- 1) < equal_tol
    if reflected == true
        near = near .& reverse(near, dims=(1,2))
    end
    # group messages by identical columns of near (near might not be transitive)
    is_equal = [near[:,m] == near[:,l] for m in 1:n_messages, l in 1:n_messages]
    projection = is_equal ./ sum(is_equal, dims=2)
    if reflected == true
        # restrict to changes that keep the profile symmetric around 1/2
        projection = (projection - projection[:,end:-1:1]) / 2
    end
    return projection
end

function get_branch_residual(point::Array{Float64,1}, projection::Array{Float64,2}, mean_hat::Array{Float64,1}; residual = zeros(n_messages))
    # G(μ,τ) = μ - E[t] - P(μ_hat(μ,τ) - E[t]), zero at the AQRE of the branch with projection P
    prior_mean = aqre_p_t'aqre_T
    for m in 1:n_messages
        residual[m] = point[m] - prior_mean
        for l in 1:n_messages
            residual[m] -= projection[m,l] * (mean_hat[l] - prior_mean)
        end
    end
    return residual
end

function get_branch_jacobian(point::Array{Float64,1}, projection::Array{Float64,2}; jacobian = zeros(n_messages,n_messages+1), dmean_hat = zeros(n_messages,n_messages+1), buffers...)
    # derivatives of G with respect to y = (μ, log τ)
    get_aqre_jacobian(point; jacobian = dmean_hat, buffers...)
    for m in 1:n_messages, j in 1:n_messages+1
        jacobian[m,j] = (m == j) - sum(projection[m,l] * dmean_hat[l,j] for l in 1:n_messages)
    end
    return jacobian
end

# continuation

function get_aqre_corrector(projection::Array{Float64,2})
    # correct(y_pred, v) solves G(y) = 0 and v' (y - y_pred) = 0 by Newton steps, with the acceptance test of the step control
    # return y, whether the corrector converged, and the factor by which to divide the next step
    buffers = (policy_s = zeros(n_states,n_messages), policy_r = zeros(n_messages,n_actions), posterior = zeros(n_messages,n_states), mean_hat = zeros(n_messages))
    jacobian, residual, step, dmean_hat = zeros(n_messages+1,n_messages+1), zeros(n_messages+1), zeros(n_messages+1), zeros(n_messages,n_messages+1)

    function correct(guess::Array{Float64,1}, direction::Array{Float64,1}, max_distance::Float64 = Inf)
        point = copy(guess)
        decel, previous_distance = 1 / max_decel, 0.0
        for iter in 1:max_corrector_iter
            get_branch_jacobian(point, projection; jacobian = view(jacobian,1:n_messages,:), dmean_hat = dmean_hat, buffers...)
            jacobian[end,:] .= direction
            factors = lu!(jacobian, check = false)
            issuccess(factors) || return point, false, max_decel
            # μ_hat already computed for the Jacobian
            get_branch_residual(point, projection, buffers.mean_hat; residual = view(residual,1:n_messages))
            residual[end] = sum(direction[j] * (point[j] - guess[j]) for j in eachindex(point))
            ldiv!(step, factors, residual)
            distance = norm(step)
            distance <= max_distance || return point, false, max_decel
            point .-= step
            if iter >= 2
                contraction = distance / (previous_distance + corrector_tol * contraction_eta)
                contraction > max_contraction && return point, false, max_decel
                decel = max(decel, sqrt(contraction / max_contraction) * max_decel)
            end
            distance <= corrector_tol && return point, true, min(decel, max_decel)
            previous_distance = distance
        end
        return point, false, max_decel
    end
    return correct
end

function get_test_functions(projection::Array{Float64,2})
    # test functions that are zero where another branch meets the branch with projection P, each with the messages involved
    # symmetric: 1 - d(μ_hat_l - μ_hat_m)/d(μ_l - μ_m) for messages with the same posterior mean, zero where they can separate
    # asymmetric: μ_l - μ_m for messages with distinct posterior means
    # reflection (b = 0, P keeps profiles symmetric around 1/2): det(I - B' dμ_hat/dμ B), with B an orthonormal basis of the directions
    # that keep the tied means equal and break the symmetry, zero where the profile can lose its symmetry
    groups = unique([findall(l -> norm(projection[:,l] - projection[:,m]) < equal_tol, 1:n_messages) for m in 1:n_messages])
    asymmetric = [("asymmetric", [groups[i][1], groups[j][1]]) for i in eachindex(groups) for j in i+1:length(groups)]
    symmetric = [("symmetric", group) for group in groups if length(group) > 1]
    reflection = Tuple{String,Array{Float64,2}}[]
    if aqre_bias == 0 && isapprox(projection[:,end:-1:1], -projection)
        tie_average = [(l in group) / length(group) for group in (groups[findfirst(g -> m in g, groups)] for m in 1:n_messages), l in 1:n_messages]
        breaking = (tie_average + tie_average[:,end:-1:1]) / 2
        r = rank(breaking)
        r > 0 && push!(reflection, ("reflection", svd(breaking).U[:,1:r]))
    end
    # declared element types avoid allocations at every step
    return Union{Tuple{String,Array{Int64,1}},Tuple{String,Array{Float64,2}}}[asymmetric; symmetric; reflection]
end

function get_aqre_tangent(point::Array{Float64,1}, projection::Array{Float64,2}, previous_tangent::Array{Float64,1}, test_functions;
                          jacobian = zeros(n_messages+1,n_messages+1), dmean_hat = zeros(n_messages,n_messages+1), buffers...)
    # unit tangent v to the branch at y, with J v = 0 and v' v_previous > 0, and the test functions at y
    get_branch_jacobian(point, projection; jacobian = view(jacobian,1:n_messages,:), dmean_hat = dmean_hat, buffers...)
    # v is proportional to the solution x of [J; v_previous'] x = (0,...,0,1)
    jacobian[end,:] .= previous_tangent
    factors = lu!(jacobian, check = false)
    test_values = map(test_functions) do (kind, messages)
        kind == "reflection" && return det(I - messages' * view(dmean_hat,:,1:n_messages) * messages)
        m, l = messages
        return kind == "symmetric" ? 1 - dmean_hat[m,m] + dmean_hat[m,l] : point[l] - point[m]
    end
    # no tangent if [J; v_previous'] is singular
    tangent = issuccess(factors) ? normalize(factors \ temp_direction) : nothing
    return tangent, test_values, last(logabsdet(factors))
end

function get_sign_change!(signs, brackets, i::Int, step::Int, previous::Float64, next::Float64)
    # interpolate between consecutive points bracketing zero
    if previous < 0 <= next || previous > 0 >= next
        brackets[i] = (step, previous / (previous - next))
    end
    # compare signs outside test_tol
    abs(next) <= test_tol && return nothing
    changed = signs[i] * next < 0
    signs[i] = sign(next)
    return changed ? brackets[i] : nothing
end

function trace_aqre(point::Array{Float64,1}, projection::Array{Float64,2}; lower_temp = 0.0, step_size,
                    direction = temp_direction, stop_at_symmetric_branch = false, stop_at_nash = false)
    # trace branch from y in given direction for τ in [lower_temp, temp_max]
    # returns points, stop reason and bifurcations (kind, messages, step i, weight on point i+1)
    correct = get_aqre_corrector(projection)
    max_step_size = step_size
    test_functions = get_test_functions(projection)
    buffers = (jacobian = zeros(n_messages+1,n_messages+1), dmean_hat = zeros(n_messages,n_messages+1), policy_s = zeros(n_states,n_messages),
               policy_r = zeros(n_messages,n_actions), posterior = zeros(n_messages,n_states), mean_hat = zeros(n_messages))
    points, bifurcations = [point], []
    tangent, test_values, orientation = get_aqre_tangent(point, projection, direction, test_functions; buffers...)
    # a trace may start at a bifurcation point
    signs = [abs(x) > test_tol ? sign(x) : 0.0 for x in test_values]
    brackets = fill((0,0.0), length(test_functions))
    meetings = Int[]
    while true
        tangent === nothing && return points, "singular_tangent", bifurcations
        next_point, accepted, decel = correct(point + step_size * tangent, tangent, step_size)
        log_temp = clamp(next_point[end], log(lower_temp), log(temp_max))
        at_limit = accepted && log_temp != next_point[end]
        if at_limit == true
            # solve at the temperature limit crossed by this step
            weight = (log_temp - point[end]) / (next_point[end] - point[end])
            next_point, accepted, _ = correct(point + weight * (next_point - point), temp_direction, step_size)
        end
        if accepted == false
            step_size /= max_decel
            step_size >= min_step_size || return points, "step_too_small", bifurcations
            continue
        end
        next_tangent, next_test_values, next_orientation = get_aqre_tangent(next_point, projection, tangent, test_functions; buffers...)
        # distinct posterior means can meet w/out changing order
        empty!(meetings)
        for (i,(kind,_)) in enumerate(test_functions)
            kind == "asymmetric" || continue
            previous, next = test_values[i], next_test_values[i]
            abs(previous) > equal_tol && (abs(next) <= equal_tol || previous * next < 0) && push!(meetings, i)
        end
        # if the orientation changes, use the step only to locate where two posterior means coincide
        at_meeting = stop_at_symmetric_branch && !isempty(meetings)
        if next_orientation != orientation && !at_meeting
            step_size /= max_decel
            step_size >= min_step_size || return points, "unresolved_orientation", bifurcations
            continue
        end
        for (i,(kind,messages)) in enumerate(test_functions)
            previous, next = test_values[i], next_test_values[i]
            if kind == "asymmetric"
                i in meetings || continue
                step, weight = length(points), min(previous / (previous - next), 1.0)
            else
                change = get_sign_change!(signs, brackets, i, length(points), previous, next)
                change === nothing && continue
                step, weight = change
                if step == length(points)
                    next_orientation != orientation && continue
                    # leave splits of messages meeting in this step to the symmetric branch
                    kind == "symmetric" && any(j -> messages[1] in test_functions[j][2], meetings) && continue
                end
            end
            push!(bifurcations, (kind, messages, step, weight))
        end
        push!(points, next_point)
        at_meeting && return points, "symmetric_branch", bifurcations
        at_limit && return points, "temperature_limit", bifurcations
        # policies and μ_hat at y_next already computed for the tangent
        if stop_at_nash && next_point[end] < point[end] && is_approximate_nash(buffers.policy_s, buffers.policy_r, buffers.mean_hat)
            # w/ AQRE residual r, errors in the receiver's payoff differences and logit policy (total variation) are <= 2r and r/(2τ)
            tol = min(regret_tol * get_payoff_range() / 2, 2 * exp(next_point[end]) * logit_tol)
            get_aqre_residual(next_point, buffers.mean_hat) <= tol && return points, "approximate_nash", bifurcations
        end
        # stop if back at the first point (closed curve)
        length(points) > 2 && norm(next_point - first(points)) <= step_size && return points, "closed_curve", bifurcations
        point, tangent, test_values, orientation = next_point, next_tangent, next_test_values, next_orientation
        step_size = min(step_size / decel, max_step_size)
    end
end

# limits of the branches as τ -> 0

function get_regrets(policy_s::Array{Float64,2}, policy_r::Array{Float64,2}, mean_hat::Array{Float64,1})
    # largest ex-ante gain of a player (absolute error in analysis.jl) and largest interim gain at any information set
    regret_s, regret_r, max_interim_regret = 0.0, 0.0, 0.0
    for t in 1:n_states
        # optimal expected payoff and expected payoff of the sender in state t
        optimal_expected_payoff, expected_payoff = -Inf, 0.0
        for m in 1:n_messages
            # true action value q_S(t,m)
            action_value = sum(policy_r[m,a] * aqre_reward_matrix_s[a,t] for a in 1:n_actions)
            optimal_expected_payoff = max(optimal_expected_payoff, action_value)
            expected_payoff += policy_s[t,m] * action_value
        end
        gain = optimal_expected_payoff - expected_payoff
        regret_s += aqre_p_t[t] * gain
        max_interim_regret = max(max_interim_regret, gain)
    end
    for m in 1:n_messages
        # optimal expected payoff and expected payoff of the receiver after message m
        optimal_expected_payoff, expected_payoff = -Inf, 0.0
        for a in 1:n_actions
            # V(t|m) cancels in the receiver's regret
            action_value = -abs2(aqre_A[a] - mean_hat[m])
            optimal_expected_payoff = max(optimal_expected_payoff, action_value)
            expected_payoff += policy_r[m,a] * action_value
        end
        gain = optimal_expected_payoff - expected_payoff
        regret_r += sum(aqre_p_t[t] * policy_s[t,m] for t in 1:n_states) * gain
        max_interim_regret = max(max_interim_regret, gain)
    end
    return max(regret_s, regret_r), max_interim_regret
end

get_payoff_range() = (1 + abs(aqre_bias))^2

function is_approximate_nash(policy_s::Array{Float64,2}, policy_r::Array{Float64,2}, mean_hat::Array{Float64,1})
    _, max_interim_regret = get_regrets(policy_s, policy_r, mean_hat)
    return max_interim_regret <= regret_tol * get_payoff_range()
end

function is_gamma_nash(point::Array{Float64,1})
    # check for a γ-nash as in analysis.jl (receiver only after on-path messages)
    policy_s, policy_r, _, _ = get_aqre_policies(point)
    policy_s, policy_r = Float32.(policy_s), Float32.(policy_r)
    mass_on_suboptim_s = vec(get_mass_on_suboptim(policy_s, get_best_reply_s(policy_r)))
    mass_on_suboptim_r = vec(get_mass_on_suboptim(policy_r, get_best_reply_r(policy_s)))
    return max(maximum_(mass_on_suboptim_s), maximum_(mass_on_suboptim_r[.!get_off_path_messages(policy_s)])) < gtol
end

function get_nash_cells(partition::Int)
    # receiver actions and smallest sender payoff gap across cells (partition as in get_partition)
    # each cell mean is on the action grid, so receiver errors vanish exponentially as τ -> 0
    # if t is indifferent between the cells of m and l, π_S(m|t)/π_S(l|t) -> 1
    cuts = [0; findall(==(1), digits(partition-1, base=2, pad=n_states-1)); n_states]
    sizes = diff(cuts)
    actions = (cuts[1:end-1] + cuts[2:end] .- 1) ./ (2*(n_states-1))
    gap = Inf
    for i in 1:length(sizes)-1
        # the two boundary types must strictly prefer their actions (bias bounds in units of 1/(4*(n_states-1)))
        d = sizes[i+1] - sizes[i]
        lower, upper = (d-2)/(4*(n_states-1)), (d+2)/(4*(n_states-1))
        gap = min(gap, 2 * (actions[i+1] - actions[i]) * min(aqre_bias - lower, upper - aqre_bias))
    end
    return actions, gap
end

function get_posterior_mean_tol(temp::Float64, gap::Float64)
    # tolerance r on posterior means around the cell means a_m
    # for all 0 < τ <= temp, μ_hat maps {μ: max_m |μ_m - a_m| <= r} into itself and is a contraction
    h = 1/(n_actions-1)
    gap > 0 && 0 < temp <= h^2/4 || return 0.0
    # w/ the receiver playing the cell means, a message in a cell of k messages has probability >= 1/(|T| k) in the limit
    # the error in π_S relative to uniform play within cells is <= |M| exp(-gap/τ)/k for that message
    error_mean = n_states * n_messages * exp(-gap/temp)
    # try h/4, then r = τ/(2h) minimising exp(2 h r/τ)/r for the nearest actions
    for r in (h/4, temp/(2*h))
        # at most two actions at distance d from a_m, each w/ payoff loss >= d(d-2r). bound E[(a - a_m)^2 | m]
        error_a = 2 * sum(d^2 * exp(-d*(d-2*r)/temp) for d in aqre_A)
        # sender payoffs are 2(1+|b|)-Lipschitz in a and d <= d^2/h on the grid
        error_q = 2 * (1 + abs(aqre_bias)) * error_a / h
        # row sums of |dμ_hat/d(q_S/τ)| <= 2 E[|t-μ_hat| | m] <= 1. by covariance |dq_S/dμ| <= 2 h error_q/τ
        # for d >= h and r <= h/4, d(d-2r) >= h^2/2 >= 2τ, so both bounds decrease as τ decreases
        error_mean + error_q / temp < r && 2 * h * error_q / temp^2 < 1 && return r
    end
    return 0.0     # sufficient condition not met
end

function has_nash_limit(point::Array{Float64,1}, partition::Int, policy_s::Array{Float64,2})
    # same sufficient condition in both searches
    partition == 0 && return false
    actions, gap = get_nash_cells(partition)
    tol = get_posterior_mean_tol(exp(point[end]), gap)
    tol > 0 || return false
    any(get_off_path_messages(Float32.(policy_s))) && return false
    # each message is close to its cell mean and every cell is used
    near = abs.(point[1:n_messages] .- actions') .< tol
    return all(any(near, dims=1)) && all(any(near, dims=2))
end

function get_nash_end(point::Array{Float64,1}, partition)
    partition === nothing && return nothing
    policy_s, policy_r, _, mean_hat = get_aqre_policies(point)
    max_exante_regret, max_interim_regret = get_regrets(policy_s, policy_r, mean_hat)
    residual = get_aqre_residual(point, mean_hat)
    established = residual <= aqre_tol && has_nash_limit(point, partition, policy_s)
    return (; partition, temp = exp(point[end]), residual, max_exante_regret, max_interim_regret, established)
end

function get_trace_record(trace)
    points, stop, end_partition, start_partition, parent = trace
    return (stop = stop, start = get_nash_end(points[1], start_partition), finish = get_nash_end(points[end], end_partition),
            parent = parent, first_point = points[1])
end

# paths to the principal branch

function solve_bifurcation_point(guess::Array{Float64,1}, projection::Array{Float64,2}, kind::String, messages)
    # point of the branch with projection P at which messages m and l, with the same posterior mean, can separate,
    # or (reflection) at which the profile can lose its symmetry around 1/2
    function get_residual(point::AbstractVector, parameters)
        mean_hat = zeros(n_messages)
        dmean_hat = get_aqre_jacobian(point; mean_hat = mean_hat)
        test_value = kind == "reflection" ? det(I - messages' * dmean_hat[:,1:n_messages] * messages) : 1 - dmean_hat[messages[1],messages[1]] + dmean_hat[messages[1],messages[2]]
        return vcat(get_branch_residual(point, projection, mean_hat), test_value)
    end
    solution = solve(NonlinearProblem(get_residual, guess), TrustRegion(autodiff = AutoFiniteDiff()); abstol = solver_tol, reltol = 0.0, maxiters = 100)
    accepted = SciMLBase.successful_retcode(solution) && exp(solution.u[end]) <= temp_max
    accepted = accepted && max(maximum(abs, solution.resid), get_aqre_residual(solution.u)) <= aqre_tol
    return solution.u, accepted
end

is_trace_failure(stop::String) = !(stop in ("approximate_nash", "symmetric_branch", "closed_curve"))

function follow_branches(initial::Tuple, step_size::Float64; until_babbling = false, trace_offset = 0)
    # follow all branches reached from (y, P, direction, partition) through their bifurcation points
    # returns traces (points, stop, end partition, start partition, parent), failures (reason, y) and the bifurcation on the babbling branch
    # partition: get_partition in analysis.jl (0 if not monotone partitional), nothing if no Nash end
    # parent: trace index, step and bifurcation point (nothing for the initial trace)
    is_babbling(y) = maximum(abs, y[1:n_messages] .- aqre_p_t'aqre_T) <= equal_tol
    pending = Any[(initial..., nothing)]
    traces, bifurcation_points, failures = [], [], []
    while isempty(pending) == false
        point, projection, direction, start_partition, parent = popfirst!(pending)
        points, stop, bifurcations = trace_aqre(point, projection; step_size = step_size, direction = direction, stop_at_symmetric_branch = true, stop_at_nash = true)
        is_cooling = length(points) > 1 && points[end][end] < points[end-1][end]
        is_nash = stop == "approximate_nash"
        if is_trace_failure(stop) && is_cooling && is_gamma_nash(points[end])
            is_nash = get_aqre_residual(points[end]) <= aqre_tol
            is_nash || (stop = "unresolved_aqre")
        end
        end_partition = is_nash ? get_partition(get_aqre_policy_s(points[end])) : nothing
        push!(traces, (points, stop, end_partition, start_partition, parent))
        # keep the failure even if the last point is accepted as a γ-nash
        is_trace_failure(stop) && push!(failures, (stop, points[end]))
        # projection of the symmetric branch (means that meet in the last step stay equal)
        differences = [projection[:,messages[2]] - projection[:,messages[1]] for (kind, messages) in bifurcations if kind == "asymmetric"]
        differences = reduce(hcat, differences; init = zeros(n_messages,0))
        tied_projection = projection - differences * pinv(differences)
        # a sign change may have been confirmed several steps later
        sort!(bifurcations, by = x -> x[3])
        for (kind, messages, step, weight) in bifurcations
            previous_point, next_point = points[step], points[step+1]
            # projection of the branch the bifurcation point is on
            symmetric_projection = kind == "asymmetric" ? tied_projection : projection
            guess = previous_point + weight * (next_point - previous_point)
            bifurcation_point, accepted = solve_bifurcation_point(guess, symmetric_projection, kind, messages)
            if accepted == false || norm(bifurcation_point - guess) > norm(next_point - previous_point)
                push!(failures, ("unresolved_" * kind, guess))
                continue
            end
            # start from each bifurcation point once
            any(x -> norm(x - bifurcation_point) <= equal_tol, bifurcation_points) && continue
            push!(bifurcation_points, bifurcation_point)
            bifurcation = (trace = trace_offset + length(traces), step = step, point = bifurcation_point)
            until_babbling && is_babbling(bifurcation_point) && return traces, failures, bifurcation
            test_functions = get_test_functions(symmetric_projection)
            tangent, test_values, _ = get_aqre_tangent(bifurcation_point, symmetric_projection, temp_direction, test_functions)
            # check if symmetric branch is a curve at the bifurcation point (Jacobian of G has full rank)
            is_curve = tangent !== nothing && rank(get_branch_jacobian(bifurcation_point, symmetric_projection); rtol = rank_tol) == n_messages
            if kind == "asymmetric" && is_curve == false
                push!(failures, ("singular_tangent", bifurcation_point))
            elseif kind == "asymmetric"
                # trace the symmetric branch in both directions
                push!(pending, (bifurcation_point, symmetric_projection, tangent, nothing, bifurcation))
                push!(pending, (bifurcation_point, symmetric_projection, -tangent, nothing, bifurcation))
            end
            # asymmetric branches: split each group that can separate into k lower and the rest upper messages (group mean fixed)
            # if b = 0 and profile is symmetric around 1/2, also the symmetric part of each split (d = -reverse(d))
            reflected = aqre_bias == 0 && maximum(abs, bifurcation_point[1:n_messages] + reverse(bifurcation_point[1:n_messages]) .- 1) < equal_tol
            separations = []
            for (i,(kind_,group)) in enumerate(test_functions), k in 1:length(group)-1
                kind_ == "symmetric" && abs(test_values[i]) <= test_tol || continue
                separation = zeros(n_messages+1)
                separation[group] .= k / length(group)
                separation[group[1:k]] .-= 1
                for candidate in (reflected ? [separation, vcat(separation[1:n_messages] - reverse(separation[1:n_messages]), 0.0)] : [separation])
                    norm(candidate) > equal_tol || continue
                    candidate = normalize(candidate)
                    any(x -> isapprox(x, candidate), separations) || push!(separations, candidate)
                end
            end
            # reflection: new branch leaves along the null direction of I - B' dμ_hat/dμ B
            if kind == "reflection"
                dmean_hat = get_aqre_jacobian(bifurcation_point)
                push!(separations, normalize(vcat(messages * svd(I - messages' * dmean_hat[:,1:n_messages] * messages).V[:,end], 0.0)))
            end
            for separation in separations
                # the split need not be tangent to the new branch, so halve h on failure but allow a correction of step_size
                asymmetric_projection = get_aqre_projection(bifurcation_point[1:n_messages] + step_size * separation[1:n_messages])
                isapprox(asymmetric_projection, projection) && continue         # the branch of this trace
                correct = get_aqre_corrector(asymmetric_projection)
                h = step_size
                while h >= min_step_size
                    guess = bifurcation_point + h * separation
                    start, accepted, _ = correct(guess, separation, step_size)
                    if accepted && exp(start[end]) <= temp_max && norm(start - guess) <= step_size && get_aqre_residual(start) <= aqre_tol
                        push!(pending, (start, asymmetric_projection, separation, nothing, bifurcation))
                        break
                    end
                    h /= 2
                end
                h < min_step_size && push!(failures, ("unresolved_branch", bifurcation_point))
            end
        end
    end
    return traces, failures, nothing
end

function get_babbling_start()
    # babbling at temp_max: every posterior mean equal to E[t]
    point = vcat(fill(aqre_p_t'aqre_T, n_messages), log(temp_max))
    return point, get_aqre_projection(point[1:n_messages]), -temp_direction, nothing
end

function get_nash_start(partition::Int, initial_mean::Array{Float64,1}, gap::Float64)
    # halve τ until the corrected AQRE is close to this allocation and approximately Nash
    temp = temp_max
    correct = get_aqre_corrector(get_aqre_projection(initial_mean))
    while temp > eps()
        temp /= 2
        tol = get_posterior_mean_tol(temp, gap)
        tol > 0 || continue
        start, accepted, _ = correct(vcat(initial_mean, log(temp)), temp_direction)
        accepted && maximum(abs, start[1:n_messages] - initial_mean) < tol || continue
        policy_s, policy_r, _, mean_hat = get_aqre_policies(start)
        get_aqre_residual(start, mean_hat) <= aqre_tol || continue
        is_approximate_nash(policy_s, policy_r, mean_hat) || continue
        policy_s = Float32.(policy_s)
        get_partition(policy_s) == partition && !any(get_off_path_messages(policy_s)) || continue
        return start, get_aqre_projection(start[1:n_messages]), temp_direction, partition
    end
    return nothing
end

function get_nash_starts(partition::Int)
    # babbling is traced from temp_max. indifference between cells rules out an AQRE limit
    actions, gap = get_nash_cells(partition)
    length(actions) > 1 && gap > 0 || return []
    # allocate all messages across the cells, in every nondecreasing way that uses each cell
    cuts = Iterators.product(ntuple(i -> (true,false), n_messages-1)...)
    initial_means = [actions[cumsum([1, cut...])] for cut in cuts if count(cut) == length(actions)-1]
    return ((initial_mean, get_nash_start(partition, initial_mean, gap)) for initial_mean in initial_means)
end

# keep partitions distinct even when they have the same informativeness
get_nash_partitions(set_nash::Dict) = [get_partition(set_nash["policy_s"][:,:,idx]) for idx in 1:set_nash["n_nash"]]

function get_branches(set_nash::Dict, step_size::Float64)
    # forward search from babbling and backward search from monotone partitional equilibria w/ strict preferences across cells
    # backward search stops at babbling (its branches are followed by the forward search)
    traces, failures, _ = follow_branches(get_babbling_start(), step_size)
    for partition in get_nash_partitions(set_nash), (initial_mean, start) in get_nash_starts(partition)
        start === nothing && (push!(failures, ("no_nash_start", initial_mean)); continue)
        backward, backward_failures, _ = follow_branches(start, step_size; until_babbling = true, trace_offset = length(traces))
        append!(traces, backward)
        append!(failures, backward_failures)
    end
    return traces, failures
end

function get_nash_reachability(set_nash::Dict)
    # search backward until one allocation connects to babbling, unless a forward end already establishes the limit
    forward, forward_failures, _ = follow_branches(get_babbling_start(), trace_step_size)
    records = get_trace_record.(forward)
    ends = [record.finish for record in records if record.finish !== nothing]
    partitions = get_nash_partitions(set_nash)
    statuses, attempts = String[], []
    for (idx,partition) in enumerate(partitions)
        last(get_nash_cells(partition)) > 0 || (push!(statuses, "no_aqre_limit"); continue)
        # babbling is known analytically
        matches = filter(x -> x.partition == partition, ends)
        (partition == 1 || any(x -> x.established, matches)) && (push!(statuses, "connected"); continue)
        backward = String[]
        for (initial_mean, start) in get_nash_starts(partition)
            if start === nothing
                status, traces, failures, babbling = "no_nash_start", [], [], nothing
            else
                traces, failures, babbling = follow_branches(start, trace_step_size; until_babbling = true)
                status = babbling !== nothing ? "connected" : (isempty(failures) ? "no_path_found" : "unresolved")
            end
            push!(backward, status)
            push!(attempts, Dict("nash_idx" => idx, "initial_mean" => initial_mean, "status" => status, "failures" => failures,
                                 "traces" => get_trace_record.(traces), "babbling" => babbling))
            status == "connected" && break
        end
        if "connected" in backward
            push!(statuses, "connected")
        elseif !isempty(matches)
            push!(statuses, "approximate_only")
        else
            push!(statuses, isempty(forward_failures) && all(==("no_path_found"), backward) ? "no_path_found" : "unresolved")
        end
    end
    return statuses, Dict("partitions" => partitions, "forward" => records, "forward_failures" => forward_failures, "backward" => attempts)
end

# stochastic learning paths

function run_simulation_path(Q_s::Array{Float32,2}, Q_r::Array{Float32,2}, record_episodes::Array{Int64,1}; rng::MersenneTwister)
    # run_stochastic in rl_agents.jl, recording informativeness during learning
    policy_s, policy_r = get_policy(Q_s, expl0_s), get_policy(Q_r, expl0_r) # initialize policies
    policy_s_, policy_r_ = copy(policy_s), copy(policy_r)
    n_s, n_r = 0, 0
    posterior_mean_variance = Float32[]                                     # informativeness at the recorded episodes
    for ep in 1:record_episodes[end]
        t = sample_(rng, p_t)                                               # draw state of the world from prior
        m = get_action(policy_s, Q_s, expl_s[ep], t, rng)                   # update policy and get action of sender
        a = get_action(policy_r, Q_r, expl_r[ep], m, rng)                   # update policy and get action of receiver
        reward_s, reward_r = reward_matrix_s[a,t], reward_matrix_r[a,t]     # get utilities
        Q_s = update_q(Q_s, t, m, reward_s, alpha_s)                        # update Q-matrix of sender
        Q_r = update_q(Q_r, m, a, reward_r, alpha_r)                        # update Q-matrix of receiver
        insorted(ep, record_episodes) && push!(posterior_mean_variance, get_posterior_mean_variance(policy_s))
        n_s = is_approx_unchanged(policy_s, policy_s_, n_s)
        n_r = is_approx_unchanged(policy_r, policy_r_, n_r)
        min(n_s, n_r) == convergence_threshold && break
    end
    return posterior_mean_variance
end

function get_learning_paths(record_episodes::Array{Int64,1})
    posterior_mean_variance = Vector{Vector{Float32}}(undef, n_simulations)
    progress = Progress(n_simulations, color=:white, showspeed=true)
    Threads.@threads for z in 1:n_simulations
        rng = MersenneTwister(z)
        Q0_s, Q0_r = init_agents(rng)
        posterior_mean_variance[z] = run_simulation_path(Q0_s, Q0_r, record_episodes, rng=rng)
        next!(progress)
    end
    n_recorded = minimum(length, posterior_mean_variance)
    return [path[i] for path in posterior_mean_variance, i in 1:n_recorded]
end

function get_terminal_information(input_dir::String)
    # get informativeness of terminal sender policy in stored runs (one column per bias) and learning settings of the runs
    isdir(input_dir) || error("simulation directory not found: $input_dir (use --in_dir)")
    get_game(b) = join([n_states, n_actions, n_messages, Float32(b), loss_type, dist_type], "_")
    if isdir(joinpath(input_dir, get_game(0.0))) == false
        # use subdirectory if runs are inside a single one (named after the learning parameters)
        dirs = setdiff(filter(isdir, readdir(input_dir, join = true)), joinpath.(input_dir, ["pdf","temp","tikz"]))
        length(dirs) == 1 || error("specify the simulation parameter directory with --in_dir")
        input_dir = only(dirs)
    end
    information, settings = [], nothing
    for b in reachability_biases
        config_ = load(joinpath(input_dir, get_game(b), "config.jld2"))
        Q_s = load(joinpath(input_dir, get_game(b), "results.jld2"), "Q_s")
        # check stored runs match the game (softmax, same learning settings at every bias)
        game = (config_["n_states"], config_["n_actions"], config_["n_messages"], Float32(config_["bias"]), config_["loss"], config_["dist"], config_["policy_type"])
        game == (n_states, n_actions, n_messages, Float32(b), loss_type, dist_type, "softmax") || error("archive game mismatch at b=$b")
        size(Q_s) == (n_states, n_messages, config_["n_simulations"]) || error("archive dimensions mismatch at b=$b")
        settings_b = Dict(key => config_[key] for key in ("expl0_s","expl0_r","expl_decay_s","expl_decay_r","alpha_s","alpha_r","q_init","convergence_threshold","n_max_episodes","n_simulations"))
        settings === nothing && (settings = settings_b)
        settings_b == settings || error("inconsistent archive settings at b=$b")
        push!(information, [get_posterior_mean_variance(get_policy(Q_s[:,:,z], 1f-30)) for z in 1:size(Q_s,3)])
    end
    return hcat(information...), settings
end

# figures

function get_plot_indices(x::Array{Float64,1}, y::Array{Float64,1}, i = 1, j = length(x))
    # points of a trace needed to draw it between i and j by straight segments within 1e-5 in x and y
    weights = (0:j-i) ./ (j-i)
    x_error = abs.(x[i:j] - (x[i] .+ weights .* (x[j] - x[i])))
    y_error = abs.(y[i:j] - (y[i] .+ weights .* (y[j] - y[i])))
    max_error, k = findmax(max.(x_error, y_error))
    max_error > 1e-5 || return [i, j]
    # keep the point with the largest error and repeat on both sides
    return vcat(get_plot_indices(x, y, i, i+k-1)[1:end-1], get_plot_indices(x, y, i+k-1, j))
end

function plot_aqre(traces::Array; light::Array{Bool,1}, undetermined::Array{Bool,1}, learning = nothing, temps = nothing)
    # initialize tikz plot
    pl = @pgf Axis(
        {
            title = string(raw"$b = ", isinteger(aqre_bias) ? Int(aqre_bias) : aqre_bias, raw"$"),
            scale_only_axis = true, width = "4.2cm", height = "3.15cm",
            xmode = "log", xmin = temp_min, xmax = temp_max, x_dir = "reverse",
            xtick = [0.01,0.1,0.5], xticklabels = [raw"$10^{-2}$",raw"$10^{-1}$",raw"$5 \times 10^{-1}$"],
            ymin = 0, ymax = 1, enlarge_y_limits = 0.1,
            xlabel = raw"$\tau$",
            y_tick_label_style = "{/pgf/number format/fixed, /pgf/number format/precision=2}",
            scaled_y_ticks = true, tick_align = "outside", clip = true,
        }
    )
    # informativeness along each trace
    light_temp, light_information = Float64[], Float64[]
    for (i,points) in enumerate(traces)
        temps_ = [exp(point[end]) for point in points]
        posterior_mean_variance_ = [Float64(get_posterior_mean_variance(get_aqre_policy_s(point))) for point in points]
        indices = get_plot_indices(log.(temps_), posterior_mean_variance_)
        if light[i] == false || undetermined[i]
            options = @pgf {no_marks, color = "black!55", line_width = "0.8pt"}
            undetermined[i] && (options["dashed"] = nothing)
            push!(pl, Plot(options, Table(x = temps_[indices], y = posterior_mean_variance_[indices])))
        else
            append!(light_temp, temps_[indices], NaN)
            append!(light_information, posterior_mean_variance_[indices], NaN)
        end
    end
    # draw the light traces as one path so that overlapping traces keep the same shade
    if isempty(light_temp) == false
        pushfirst!(pl.contents, @pgf Plot({unbounded_coords = "jump", no_marks, color = "black!55", draw_opacity = 0.25, line_width = "0.8pt"}, Table(x = light_temp[1:end-1], y = light_information[1:end-1])))
    end
    # learning data: arithmetic mean and pointwise 10th and 90th percentiles
    learning === nothing && return pl
    average = mean(learning, dims = 1)[:]
    percentiles = quantile_(learning, [0.1,0.9], dims = 1)
    push!(pl, @pgf Plot({no_marks, draw = "none", fill = "orange", fill_opacity = 0.15, forget_plot}, Table(x = vcat(temps, reverse(temps), temps[1]), y = vcat(percentiles[1,:], reverse(percentiles[2,:]), percentiles[1,1]))))
    push!(pl, @pgf Plot({no_marks, color = "orange", line_width = "2.5pt", opacity = 0.4, line_join = "round"}, Table(x = temps, y = average)))
    return pl
end

function is_drawn_lighter(record)
    # no Nash end matches a monotone partition w/ strict preferences across cells
    partitions = [x.partition for x in (record.start, record.finish) if x !== nothing]
    return isempty(partitions) == false && all(p -> p == 0 || last(get_nash_cells(p)) <= 0, partitions)
end

function continue_to_window(point::Array{Float64,1})
    # drawing only: the branch through a Nash end above temp_min, down to temp_min
    exp(point[end]) <= temp_min && return [point]
    return first(trace_aqre(point, get_aqre_projection(point[1:n_messages]); lower_temp = temp_min, step_size = trace_step_size, direction = -temp_direction))
end

function get_drawn_points(trace)
    # the points of a branch inside the figure window, each Nash end above temp_min continued down to it
    points, stop, _, start_partition, _ = trace
    start_partition === nothing || (points = vcat(reverse(continue_to_window(points[1])), points[2:end]))
    stop == "approximate_nash" && (points = vcat(points, continue_to_window(points[end])[2:end]))
    # keep points inside the window and their neighbours (curves reach the edge)
    inside = [exp(point[end]) >= temp_min for point in points]
    keep = inside .| [i > 1 && inside[i-1] for i in eachindex(points)] .| [i < length(points) && inside[i+1] for i in eachindex(points)]
    return points[keep]
end

function plot_aqre_reachability(posterior_mean_variance::Array{Float32,2}, posterior_mean_variance_nash::Array, is_connected::Array)
    # simulations and optimal equilibrium
    posterior_mean_variance_best = maximum.(posterior_mean_variance_nash)
    pl = plot_dist(posterior_mean_variance; title = "normalised posterior mean variance", legend = "simulations", color = "blue", legend_pos = "out_bottom", ymin=0, ymax=1, n_steps=65)
    pl = plot_interpolated_val!(pl, posterior_mean_variance_best; legend = "optimal equilibrium", color = "red", style = "solid, line width=$(lw_value)", opacity = 0.4, ymin=0, ymax=1, n_steps=65)
    # connected equilibria, including levels observed at just one bias
    set_biases = range(0.0, 0.5, length(is_connected))
    step_size = 1 / (65-4)
    edges = range(-3*step_size/2, 1+3*step_size/2, length=65)
    labelled = false
    for level in unique(vcat(posterior_mean_variance_nash...))
        present = [any(is_connected[i][posterior_mean_variance_nash[i] .== level]) for i in eachindex(is_connected)]
        changes = diff([false; present; false])
        y = edges[searchsortedfirst(edges, level)] - step_size/2
        for (i,j) in zip(findall(changes .== 1), findall(changes .== -1) .- 1)
            if i == j
                push!(pl, @pgf Plot({only_marks, mark = "*", mark_size = "1pt", color = "green!80!black", opacity = 0.4, forget_plot = labelled}, Coordinates([(set_biases[i],y)])))
            else
                push!(pl, @pgf Plot({no_marks, line_width = lw_value, color = "green!80!black", opacity = 0.4, forget_plot = labelled}, Coordinates([(set_biases[i],y),(set_biases[j],y)])))
            end
            labelled == false && push!(pl, LegendEntry("connected"))
            labelled = true
        end
    end
    plot_eq_bound!(pl, posterior_mean_variance_best)
    return pl
end

function main(input_dir::String, output_dir::String)
    reachability_biases == range(0.0, 0.5, length(reachability_biases)) || error("the reachability plot requires evenly spaced biases from 0 to 0.5")
    println("\n [GAME]")
    println(" n_states: \t ", n_states)
    println(" n_actions: \t ", n_actions)
    println(" n_messages: \t ", n_messages)
    println(" n_simulations:  ", n_simulations, "\n")
    println("reading simulation data...")
    @time terminal_information, archive_settings = get_terminal_information(input_dir)
    mkpath(output_dir)
    # record episodes
    record_episodes = unique(floor.(Int, range(0, log(Float64(expl0_s)/temp_min)/expl_decay_s, length = 100)) .+ 1)
    filter!(ep -> ep <= n_max_episodes && temp_min <= expl_s[ep] <= temp_max, record_episodes)
    panels, computed_panels, branches = [], [], []
    for b in biases
        set_bias(b)
        println("\n b = ", b, "\ncomputing aqre branches...")
        @time traces, failures = get_branches(get_monotone_partitional_equilibria(), trace_step_size)
        records = get_trace_record.(traces)
        light = [is_drawn_lighter(record) for record in records]
        undetermined = [record.finish === nothing && is_trace_failure(record.stop) for record in records]
        push!(computed_panels, plot_aqre(first.(traces); light = light, undetermined = undetermined))
        println("running the simulation...")
        @time learning = get_learning_paths(record_episodes)
        temps = expl_s[record_episodes[1:size(learning,2)]]
        drawn = [get_drawn_points(trace) for trace in traces]
        is_drawn = length.(drawn) .> 1
        push!(panels, plot_aqre(drawn[is_drawn]; light = light[is_drawn], undetermined = undetermined[is_drawn], learning = learning, temps = temps))
        push!(branches, Dict("bias" => b, "traces" => traces, "failures" => failures, "light" => light, "nash_ends" => records))
    end
    pl = TikzPicture(@pgf(GroupPlot({group_style = {group_size = "$(length(panels)) by 1", horizontal_sep = "1.1cm"}}, panels...)),
        raw"\node[anchor = south] at (current bounding box.north) {normalised posterior mean variance};")
    pgfsave(joinpath(output_dir, "aqre_branches.tikz"), pl)
    pgfsave(joinpath(output_dir, "aqre_branches.pdf"), pl)
    # the branches as computed, down to the coldest end
    temp_low = 10.0^floor(log10(minimum(exp(point[end]) for branch in branches for (points, _, _, _, _) in branch["traces"] for point in (points[1], points[end]))))
    decades = ceil(Int, log10(temp_low)):2:-1
    for pl in computed_panels
        pl.options["xmin"] = temp_low
        pl.options["xtick"] = 10.0 .^ decades
        pl.options["xticklabels"] = [string(raw"$10^{", d, raw"}$") for d in decades]
    end
    pl = TikzPicture(@pgf(GroupPlot({group_style = {group_size = "$(length(computed_panels)) by 1", horizontal_sep = "1.1cm"}}, computed_panels...)),
        raw"\node[anchor = south] at (current bounding box.north) {normalised posterior mean variance};")
    pgfsave(joinpath(output_dir, "aqre_branches_computed.tikz"), pl)
    pgfsave(joinpath(output_dir, "aqre_branches_computed.pdf"), pl)

    posterior_mean_variance_nash, reachability_status, reachability_attempts = [], [], []
    println("\ncomputing paths to the principal branch...")
    @time for b in reachability_biases
        set_bias(b)
        set_nash = get_monotone_partitional_equilibria()
        # round so that the same partition has the same level at every bias
        push!(posterior_mean_variance_nash, round.(Float64.(set_nash["posterior_mean_variance"]), digits = 6))
        statuses, attempts = get_nash_reachability(set_nash)
        push!(reachability_status, statuses)
        push!(reachability_attempts, attempts)
    end
    println("saving figures to ", output_dir, "...")
    is_connected = [status .== "connected" for status in reachability_status]
    pl = plot_aqre_reachability(terminal_information, posterior_mean_variance_nash, is_connected)
    pgfsave(joinpath(output_dir, "reachability.tikz"), pl)
    pgfsave(joinpath(output_dir, "reachability.pdf"), pl)
    # numerical results: the branches of the AQRE branches figure, and the searches of the reachability figure
    aqre_settings = (; n_states, n_actions, n_messages, n_simulations, temp_min, temp_max, step_size = trace_step_size, min_step_size,
                       max_decel, max_contraction, contraction_eta, max_corrector_iter, corrector_tol, aqre_tol, equal_tol, test_tol,
                       solver_tol, rank_tol, ptol, regret_tol, logit_tol, gtol, rtol)
    jldsave(joinpath(output_dir, "aqre.jld2"); branches, reachability_biases, posterior_mean_variance_nash, reachability_status,
            reachability_attempts, archive_settings, aqre_settings)
end

if abspath(PROGRAM_FILE) == @__FILE__
    input_dir = something(args["in_dir"], joinpath(@__DIR__, "output/$(n_states)states"))
    main(abspath(input_dir), abspath(args["output_dir"]))
end
