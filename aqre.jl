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
# no branch leaves babbling above τ = 0.5 (on babbling 1 - 4 V(t) V(a|m)/τ^2 > 0 for τ > sqrt(V(t)) <= 0.5)
# backward: start from each monotone partitional Nash equilibrium at the largest τ where its posterior means are an AQRE (aqre_tol), follow towards higher τ
# a trace stops at a Nash equilibrium as τ -> 0, where tied messages meet, at τ = 0.5, back at its first point, or fails
# Nash equilibrium: max regret (largest ex-ante gain from a unilateral deviation) <= regret_tol * payoff range
# limit: partition index of a Nash end (get_partition in analysis.jl, 0 if not partitional)
# failed trace moving to lower τ: last point is a Nash end if max regret <= failed_regret_tol * payoff range or if γ-nash (gtol, as in analysis.jl), otherwise failure is recorded and the end has no limit
# warning: branches not connected to babbling whose ends are all non-partitional equilibria are not found
# warning: branches crossing where only the orientation changes sign are not followed (recorded as failure)

# continuation (both figures), step h <= step_size (default 0.0005)
# predictor: y_pred = y + h v, v unit tangent at y with v' v_previous > 0
# corrector: Newton steps to y_new with G(y_new) = 0 and v' (y_new - y_pred) = 0
# reject step if contraction rate of the Newton steps > max_contraction, then h <- h / max_decel (fails if h < min_step_size)
# after an accepted step h grows by up to max_decel (at most step_size)

# bifurcation points: sign change of a test function between consecutive points (zero if within test_tol)
# orientation: det [J; v'], J Jacobian of G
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
# lighter: branch has a τ -> 0 limit and no limit is a monotone partitional Nash equilibrium
# dashed: failed trace w/ no limit at its end
# orange: mean informativeness across learning runs (10th and 90th percentiles)
# aqre_branches_computed.pdf: same branches as computed (no window)

# AQRE paths to the principal branch (reachability.pdf)
# connected: forward search reaches the equilibrium as τ -> 0 or backward search from it reaches babbling
# no path found: not connected, both searches finish w/out failures
# unresolved: not connected, some step failed (including bifurcation points not followed)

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
include("scripts/plots.jl")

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
            default = 0.0005
            range_tester = x -> x > 0
        "--in_dir", "-i"
            help = "directory containing the simulation runs (default: out_<n_states>states)"
        "output_dir"
            default = joinpath(@__DIR__, "out_aqre")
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
const aqre_tol = 1e-10          # tolerance on AQRE (max_m |μ_m - μ_hat_m(μ,τ)| <= aqre_tol)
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
const regret_tol = 1e-8         # tolerance on Nash (max regret <= regret_tol * payoff range)
const failed_regret_tol = 1e-5  # tolerance on Nash at the last point of a failed trace (max regret <= failed_regret_tol * payoff range)
const gtol = 1f-5               # tolerance on gamma-nash at the last point of a failed trace (gamma < gtol, as in main.jl)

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

function get_aqre_residual(point::Array{Float64,1}; buffers...)
    # max_m |μ_m - μ_hat_m(μ,τ)|, zero at an AQRE
    _, _, _, mean_hat = get_aqre_policies(point; buffers...)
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

function get_branch_residual(point::Array{Float64,1}, projection::Array{Float64,2}; residual = zeros(n_messages), buffers...)
    # G(μ,τ) = μ - E[t] - P(μ_hat(μ,τ) - E[t]), zero at the AQRE of the branch with projection P
    _, _, _, mean_hat = get_aqre_policies(point; buffers...)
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

    function correct(guess::Array{Float64,1}, direction::Array{Float64,1})
        point = copy(guess)
        decel, previous_distance = 1 / max_decel, 0.0
        for iter in 1:max_corrector_iter
            get_branch_jacobian(point, projection; jacobian = view(jacobian,1:n_messages,:), dmean_hat = dmean_hat, buffers...)
            jacobian[end,:] .= direction
            factors = lu!(jacobian, check = false)
            issuccess(factors) || return point, false, max_decel
            get_branch_residual(point, projection; residual = view(residual,1:n_messages), buffers...)
            residual[end] = sum(direction[j] * (point[j] - guess[j]) for j in eachindex(point))
            ldiv!(step, factors, residual)
            point .-= step
            distance = norm(step)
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
    # orientation: det [J; v'], with J the Jacobian of G and v the tangent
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
    return Union{Tuple{String,Array{Int64,1}},Tuple{String,Array{Float64,2}}}[("orientation", Int[]); asymmetric; symmetric; reflection]
end

function get_aqre_tangent(point::Array{Float64,1}, projection::Array{Float64,2}, previous_tangent::Array{Float64,1}, test_functions;
                          jacobian = zeros(n_messages+1,n_messages+1), dmean_hat = zeros(n_messages,n_messages+1), buffers...)
    # unit tangent v to the branch at y, with J v = 0 and v' v_previous > 0, and the test functions at y
    get_branch_jacobian(point, projection; jacobian = view(jacobian,1:n_messages,:), dmean_hat = dmean_hat, buffers...)
    # v is proportional to the solution x of [J; v_previous'] x = (0,...,0,1)
    jacobian[end,:] .= previous_tangent
    factors = lu!(jacobian, check = false)
    test_values = map(test_functions) do (kind, messages)
        kind == "orientation" && return det(factors)
        kind == "reflection" && return det(I - messages' * view(dmean_hat,:,1:n_messages) * messages)
        m, l = messages
        return kind == "symmetric" ? 1 - dmean_hat[m,m] + dmean_hat[m,l] : point[l] - point[m]
    end
    # returns nothing if [J; v_previous'] is singular (no tangent)
    return (issuccess(factors) ? normalize(factors \ temp_direction) : nothing), test_values
end

function get_sign_change(kind::String, previous::Float64, next::Float64)
    # weight on the next point at which a test function reaches zero by linear interpolation
    # check if sign changes (not if both values are within test_tol of zero)
    is_sign_change = previous * next <= 0 && max(abs(previous), abs(next)) > test_tol
    # check if two posterior means meet w/out sign change (difference ends within equal_tol of zero)
    is_sign_change = is_sign_change || (kind == "asymmetric" && abs(next) <= equal_tol < abs(previous))
    return is_sign_change ? min(previous / (previous - next), 1.0) : nothing
end

function trace_aqre(point::Array{Float64,1}, projection::Array{Float64,2}; lower_temp = 0.0, step_size,
                    stop_at_symmetric_branch = false, direction = temp_direction, terminate = (y, y_next) -> false)
    # trace branch from y in given direction, stops outside [lower_temp, temp_max] or if terminate(y, y_next)
    # returns points, stop reason and bifurcations (kind, messages, y_previous, y_next, weight on y_next)
    correct = get_aqre_corrector(projection)
    max_step_size = step_size
    test_functions = get_test_functions(projection)
    buffers = (jacobian = zeros(n_messages+1,n_messages+1), dmean_hat = zeros(n_messages,n_messages+1), policy_s = zeros(n_states,n_messages),
               policy_r = zeros(n_messages,n_actions), posterior = zeros(n_messages,n_states), mean_hat = zeros(n_messages))
    points, bifurcations = [point], []
    tangent, test_values = get_aqre_tangent(point, projection, direction, test_functions; buffers...)
    # ignore test functions that are zero at the first point (trace starts from a bifurcation point)
    test_values[abs.(test_values) .<= test_tol] .= NaN
    while true
        tangent === nothing && return points, "singular_tangent", bifurcations
        next_point, accepted, decel = correct(point + step_size * tangent, tangent)
        log_temp = clamp(next_point[end], log(lower_temp), log(temp_max))
        at_limit = accepted && log_temp != next_point[end]
        if at_limit == true
            # solve at the temperature limit crossed by this step
            weight = (log_temp - point[end]) / (next_point[end] - point[end])
            next_point, accepted, _ = correct(point + weight * (next_point - point), temp_direction)
        end
        if accepted == false
            step_size /= max_decel
            step_size >= min_step_size || return points, "step_too_small", bifurcations
            continue
        end
        next_tangent, next_test_values = get_aqre_tangent(next_point, projection, tangent, test_functions; buffers...)
        sign_changes = []
        for (i,(kind,messages)) in enumerate(test_functions)
            weight = get_sign_change(kind, test_values[i], next_test_values[i])
            weight === nothing || push!(sign_changes, (kind, messages, point, next_point, weight))
        end
        tied_messages = [m for (kind, messages) in sign_changes if kind == "asymmetric" for m in messages]
        push!(points, next_point)
        # drop symmetric sign changes of messages that meet in this step (left to the symmetric branch)
        append!(bifurcations, filter(((kind, messages),) -> kind != "symmetric" || !(messages[1] in tied_messages), sign_changes))
        at_limit && return points, "temperature_limit", bifurcations
        terminate(point, next_point) && return points, "nash_equilibrium", bifurcations
        stop_at_symmetric_branch && !isempty(tied_messages) && return points, "symmetric_branch", bifurcations
        # stop if back at the first point (closed curve)
        length(points) > 2 && norm(next_point - first(points)) <= step_size && return points, "closed_curve", bifurcations
        point, tangent, test_values = next_point, next_tangent, next_test_values
        step_size = min(step_size / decel, max_step_size)
    end
end

# limits of the branches as τ -> 0

function get_max_regret(point::Array{Float64,1}; buffers...)
    # largest ex-ante gain of a player from a unilateral deviation (max regret, absolute error in analysis.jl)
    policy_s, policy_r, posterior, _ = get_aqre_policies(point; buffers...)
    regret_s, regret_r = 0.0, 0.0
    for t in 1:n_states
        # optimal expected payoff and expected payoff of the sender in state t
        optimal_expected_payoff, expected_payoff = -Inf, 0.0
        for m in 1:n_messages
            # true action value q_S(t,m)
            action_value = sum(policy_r[m,a] * aqre_reward_matrix_s[a,t] for a in 1:n_actions)
            optimal_expected_payoff = max(optimal_expected_payoff, action_value)
            expected_payoff += policy_s[t,m] * action_value
        end
        regret_s += aqre_p_t[t] * (optimal_expected_payoff - expected_payoff)
    end
    for m in 1:n_messages
        # optimal expected payoff and expected payoff of the receiver after message m, weighted by the probability of m
        optimal_expected_payoff, expected_payoff = -Inf, 0.0
        for a in 1:n_actions
            # true action value q_R(m,a)
            action_value = -sum(posterior[m,t] * abs2(aqre_A[a] - aqre_T[t]) for t in 1:n_states)
            optimal_expected_payoff = max(optimal_expected_payoff, action_value)
            expected_payoff += policy_r[m,a] * action_value
        end
        regret_r += sum(aqre_p_t[t] * policy_s[t,m] for t in 1:n_states) * (optimal_expected_payoff - expected_payoff)
    end
    return max(regret_s, regret_r)
end

function get_payoff_range()
    # largest minus smallest payoff of the game, the scale of regret_tol
    payoffs = vcat(vec(aqre_reward_matrix_s), [-abs2(a - t) for a in aqre_A for t in aqre_T])
    return maximum(payoffs) - minimum(payoffs)
end

function get_nash_end_test()
    # returns is_nash_end(y, y_next): true if trace moves to lower τ and y_next is a Nash equilibrium
    max_regret = regret_tol * get_payoff_range()
    buffers = (policy_s = zeros(n_states,n_messages), policy_r = zeros(n_messages,n_actions), posterior = zeros(n_messages,n_states), mean_hat = zeros(n_messages))
    is_nash_end(point, next_point) = next_point[end] < point[end] && get_max_regret(next_point; buffers...) <= max_regret
    return is_nash_end
end

function is_nash_at_failure(point::Array{Float64,1})
    # check if last point of a failed trace is a Nash equilibrium (max regret)
    get_max_regret(point) <= failed_regret_tol * get_payoff_range() && return true
    # if not, check if it is a γ-nash as in analysis.jl
    policy_s, policy_r, _, _ = get_aqre_policies(point)
    policy_s, policy_r = Float32.(policy_s), Float32.(policy_r)
    mass_on_suboptim_s = vec(get_mass_on_suboptim(policy_s, get_best_reply_s(policy_r)))
    mass_on_suboptim_r = vec(get_mass_on_suboptim(policy_r, get_best_reply_r(policy_s)))
    return max(maximum_(mass_on_suboptim_s), maximum_(mass_on_suboptim_r[.!get_off_path_messages(policy_s)])) < gtol
end

# paths to the principal branch

function get_initial_posterior_means(policy_s::Array{Float32,2})
    # allocate all messages across the cells of this Nash partition, in every nondecreasing way that uses each cell
    policy_s = Float64.(policy_s)
    posterior_mean = sort(unique(aqre_T' * policy_s ./ sum(policy_s, dims=1)))
    # cut[i] = true if message i+1 starts the next cell
    cuts = Iterators.product(ntuple(i -> (true,false), n_messages-1)...)
    return [posterior_mean[cumsum([1, cut...])] for cut in cuts if count(cut) == length(posterior_mean)-1]
end

function solve_bifurcation_point(guess::Array{Float64,1}, projection::Array{Float64,2}, kind::String, messages)
    # point of the branch with projection P at which messages m and l, with the same posterior mean, can separate,
    # or (reflection) at which the profile can lose its symmetry around 1/2
    function get_residual(point::AbstractVector, parameters)
        dmean_hat = get_aqre_jacobian(point)
        test_value = kind == "reflection" ? det(I - messages' * dmean_hat[:,1:n_messages] * messages) : 1 - dmean_hat[messages[1],messages[1]] + dmean_hat[messages[1],messages[2]]
        return vcat(get_branch_residual(point, projection), test_value)
    end
    solution = solve(NonlinearProblem(get_residual, guess), TrustRegion(autodiff = AutoFiniteDiff()); abstol = solver_tol, reltol = 0.0, maxiters = 100)
    accepted = SciMLBase.successful_retcode(solution) && exp(solution.u[end]) <= temp_max
    accepted = accepted && max(maximum(abs, solution.resid), get_aqre_residual(solution.u)) <= aqre_tol
    return solution.u, accepted
end

function follow_branches(pending::Array, step_size::Float64; until_babbling = false)
    # follow all branches reached from pending traces (y, P, direction, limit at y) through their bifurcation points
    # returns traces (points, stop, limit at the end, limit at the start), failures (reason, y) and whether babbling was reached
    # limit = partition index of a Nash end (get_partition, 0 if not partitional), nothing if not a Nash end
    is_babbling(y) = maximum(abs, y[1:n_messages] .- aqre_p_t'aqre_T) <= equal_tol
    is_nash_end = get_nash_end_test()
    traces, bifurcation_points, failures = [], [], []
    while isempty(pending) == false
        point, projection, direction, start_limit = popfirst!(pending)
        points, stop, bifurcations = trace_aqre(point, projection; step_size = step_size, stop_at_symmetric_branch = true, direction = direction, terminate = is_nash_end)
        # any stop at temp_max is a failure (babbling is the only AQRE at temp_max)
        is_failure = !(stop in ("nash_equilibrium", "symmetric_branch", "closed_curve"))
        is_cold = length(points) > 1 && points[end][end] < points[end-1][end]
        is_nash = stop == "nash_equilibrium" || (is_failure && is_cold && is_nash_at_failure(points[end]))
        end_limit = is_nash ? get_partition(Float32.(first(get_aqre_policies(points[end])))) : nothing
        push!(traces, (points, stop, end_limit, start_limit))
        is_failure && is_nash == false && push!(failures, (stop, points[end]))
        # projection of the symmetric branch (means that meet in the last step stay equal)
        differences = [projection[:,messages[2]] - projection[:,messages[1]] for (kind, messages) in bifurcations if kind == "asymmetric"]
        differences = reduce(hcat, differences; init = zeros(n_messages,0))
        tied_projection = projection - differences * pinv(differences)
        for (kind, messages, previous_point, next_point, weight) in bifurcations
            if kind == "orientation"
                # orientation sign change w/out asymmetric sign change in the same step: not followed (failure)
                any(x -> x[1] == "asymmetric" && x[3] == previous_point, bifurcations) || push!(failures, ("unresolved_orientation", next_point))
                continue
            end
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
            until_babbling && is_babbling(bifurcation_point) && return traces, failures, true
            test_functions = get_test_functions(symmetric_projection)
            tangent, test_values = get_aqre_tangent(bifurcation_point, symmetric_projection, temp_direction, test_functions)
            # check if symmetric branch is a curve at the bifurcation point (Jacobian of G has full rank)
            is_curve = tangent !== nothing && rank(get_branch_jacobian(bifurcation_point, symmetric_projection); rtol = rank_tol) == n_messages
            if kind == "asymmetric" && is_curve == false
                push!(failures, ("singular_tangent", bifurcation_point))
            elseif kind == "asymmetric"
                # trace the symmetric branch in both directions
                push!(pending, (bifurcation_point, symmetric_projection, tangent, nothing))
                push!(pending, (bifurcation_point, symmetric_projection, -tangent, nothing))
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
                # predictor along the separation and the corrector of the traces
                asymmetric_projection = get_aqre_projection(bifurcation_point[1:n_messages] + step_size * separation[1:n_messages])
                isapprox(asymmetric_projection, projection) && continue         # the branch of this trace
                start, is_start, _ = get_aqre_corrector(asymmetric_projection)(bifurcation_point + step_size * separation, separation)
                is_start = is_start && exp(start[end]) <= temp_max
                if is_start
                    push!(pending, (start, asymmetric_projection, separation, nothing))
                else
                    push!(failures, ("unresolved_branch", bifurcation_point))
                end
            end
        end
    end
    return traces, failures, false
end

function get_babbling_start()
    # babbling at temp_max: every posterior mean equal to E[t]
    point = vcat(fill(aqre_p_t'aqre_T, n_messages), log(temp_max))
    return point, get_aqre_projection(point[1:n_messages])
end

function get_nash_start(initial_mean::Array{Float64,1})
    # get AQRE at the largest τ at which the Nash posterior means are an AQRE, returns nothing if not found
    is_aqre(log_temp) = get_aqre_residual(vcat(initial_mean, log_temp)) <= aqre_tol
    upper, lower = log(temp_max), log(temp_max)
    while is_aqre(lower) == false
        upper, lower = lower, lower - log(2)
        lower < log(eps()) && return nothing
    end
    # bisection on log τ between an AQRE (lower) and a profile that is not (upper)
    while upper - lower > equal_tol
        middle = (upper + lower) / 2
        is_aqre(middle) ? (lower = middle) : (upper = middle)
    end
    point, accepted, _ = get_aqre_corrector(get_aqre_projection(initial_mean))(vcat(initial_mean, lower), temp_direction)
    return accepted ? point : nothing
end

function get_nash_starts(set_nash::Dict, idx::Int)
    # get Nash starts of all allocations of messages across the cells of equilibrium idx (babbling excluded)
    initial_means = filter(x -> maximum(abs, x .- aqre_p_t'aqre_T) > equal_tol, get_initial_posterior_means(set_nash["policy_s"][:,:,idx]))
    return [get_nash_start(initial_mean) for initial_mean in initial_means]
end

function get_branches(set_nash::Dict, step_size::Float64)
    # forward search from babbling and backward search from the Nash end of every monotone partitional equilibrium
    # backward search stops at babbling (its branches are followed by the forward search)
    traces, failures, _ = follow_branches(Any[(get_babbling_start()..., -temp_direction, nothing)], step_size)
    for idx in 1:set_nash["n_nash"], start in get_nash_starts(set_nash, idx)
        start === nothing && (push!(failures, ("no_nash_start", Float64[])); continue)
        backward, backward_failures, _ = follow_branches(Any[(start, get_aqre_projection(start[1:n_messages]), temp_direction, get_partition(set_nash["policy_s"][:,:,idx]))], step_size; until_babbling = true)
        append!(traces, backward)
        append!(failures, backward_failures)
    end
    return traces, failures
end

function get_nash_reachability(set_nash::Dict)
    # get status of each monotone partitional equilibrium, returns statuses and record of the searches
    # connected: forward search reaches it as τ -> 0 or backward search from its Nash start reaches babbling
    # no_path_found: both searches finish w/out failures ; unresolved: otherwise
    forward, forward_failures, _ = follow_branches(Any[(get_babbling_start()..., -temp_direction, nothing)], trace_step_size)
    forward_limits = [end_limit for (_, _, end_limit, _) in forward if end_limit !== nothing && end_limit > 0]
    statuses, attempts = String[], []
    for idx in 1:set_nash["n_nash"]
        partition = get_partition(set_nash["policy_s"][:,:,idx])
        partition in forward_limits && (push!(statuses, "connected"); continue)
        backward = map(get_nash_starts(set_nash, idx)) do start
            start === nothing && return "no_nash_start", []
            _, failures, is_connected = follow_branches(Any[(start, get_aqre_projection(start[1:n_messages]), temp_direction, partition)], trace_step_size; until_babbling = true)
            return (is_connected ? "connected" : (isempty(failures) ? "no_path_found" : "unresolved")), failures
        end
        append!(attempts, [Dict("nash_idx" => idx, "status" => status, "failures" => failures) for (status, failures) in backward])
        if any(x -> first(x) == "connected", backward)
            push!(statuses, "connected")
        else
            push!(statuses, isempty(forward_failures) && all(x -> first(x) == "no_path_found", backward) ? "no_path_found" : "unresolved")
        end
    end
    return statuses, Dict("forward_failures" => forward_failures, "backward" => attempts)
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

function plot_aqre(traces::Array; nonpartitional::Array{Bool,1}, undetermined::Array{Bool,1}, learning = nothing, temps = nothing)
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
        posterior_mean_variance_ = [Float64(get_posterior_mean_variance(Float32.(first(get_aqre_policies(point))))) for point in points]
        indices = get_plot_indices(log.(temps_), posterior_mean_variance_)
        if nonpartitional[i] == false || undetermined[i]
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

function has_nonpartitional_limit(trace)
    # the branch has a τ -> 0 limit and none of its limits is a monotone partitional Nash equilibrium (drawn lighter)
    limits = filter(!isnothing, [trace[3], trace[4]])
    return isempty(limits) == false && all(==(0), limits)
end

function continue_to_window(point::Array{Float64,1})
    # drawing only: the branch through a Nash end above temp_min, down to temp_min
    exp(point[end]) <= temp_min && return [point]
    return first(trace_aqre(point, get_aqre_projection(point[1:n_messages]); lower_temp = temp_min, step_size = trace_step_size, direction = -temp_direction))
end

function get_drawn_points(trace)
    # the points of a branch inside the figure window, each Nash end above temp_min continued down to it
    points, stop, _, start_limit = trace
    start_limit === nothing || (points = vcat(reverse(continue_to_window(points[1])), points[2:end]))
    stop == "nash_equilibrium" && (points = vcat(points, continue_to_window(points[end])[2:end]))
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
        nonpartitional = [has_nonpartitional_limit(trace) for trace in traces]
        # a trace that failed and whose end has no limit
        undetermined = [(stop, points[end]) in failures for (points, stop, _, _) in traces]
        push!(computed_panels, plot_aqre(first.(traces); nonpartitional = nonpartitional, undetermined = undetermined))
        println("running the simulation...")
        @time learning = get_learning_paths(record_episodes)
        temps = expl_s[record_episodes[1:size(learning,2)]]
        drawn = [get_drawn_points(trace) for trace in traces]
        is_drawn = length.(drawn) .> 1
        push!(panels, plot_aqre(drawn[is_drawn]; nonpartitional = nonpartitional[is_drawn], undetermined = undetermined[is_drawn], learning = learning, temps = temps))
        push!(branches, Dict("bias" => b, "traces" => traces, "failures" => failures, "nonpartitional_limit" => nonpartitional))
    end
    pl = TikzPicture(@pgf(GroupPlot({group_style = {group_size = "$(length(panels)) by 1", horizontal_sep = "1.1cm"}}, panels...)),
        raw"\node[anchor = south] at (current bounding box.north) {normalised posterior mean variance};")
    pgfsave(joinpath(output_dir, "aqre_branches.tikz"), pl)
    pgfsave(joinpath(output_dir, "aqre_branches.pdf"), pl)
    # the branches as computed, down to the coldest end
    temp_low = 10.0^floor(log10(minimum(exp(point[end]) for branch in branches for (points, _, _, _) in branch["traces"] for point in (points[1], points[end]))))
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
    jldsave(joinpath(output_dir, "aqre.jld2"); branches, reachability_biases, posterior_mean_variance_nash, reachability_status, reachability_attempts, archive_settings)
end

if abspath(PROGRAM_FILE) == @__FILE__
    input_dir = something(args["in_dir"], joinpath(@__DIR__, "out_$(n_states)states"))
    main(abspath(input_dir), abspath(args["output_dir"]))
end
