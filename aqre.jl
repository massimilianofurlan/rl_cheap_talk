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

const n_states = 3
const n_messages = n_states
const n_actions = 2 * n_states - 1
const biases = [0.0, 0.1, 0.375]
const reachability_biases = 0.0:0.01:0.5
const n_simulations = 1000
const n_grid_intervals = 100
const temp_min = 1/300
const temp_max = 0.5

# game settings for learning and Nash equilibria (Float32)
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

function set_bias(b::Float64)
    # update bias and sender rewards
    global bias = Float32(b)
    global aqre_bias = b
    reward_matrix_s[:,:] = first(gen_reward_matrix())
    aqre_reward_matrix_s[:,:] = [-abs2(a - t - b) for a in aqre_A, t in aqre_T]
    global babbling_reward_s = mean(p_t'reward_matrix_s[a,:] for a in babbling_actions)
end

# policies and expected rewards

function get_softmax_policy(Q::Array{Float64,2}, temp::Float64; policy::Array{Float64,2} = similar(Q))
    n_states, n_actions = size(policy)
    for state in 1:n_states
        cum_sum = 0.0
        max_val = maximum(view(Q,state,:))
        for action in 1:n_actions
            policy[state,action] = exp((Q[state,action] - max_val) / temp)
            cum_sum += policy[state,action]
        end
        for action in 1:n_actions
            policy[state,action] /= cum_sum
        end
    end
    return policy
end

function get_posterior(policy::Array{Float64,2}; posterior::Array{Float64,2} = similar(policy), mass::Array{Float64,1} = similar(policy, size(policy,2)))
    mul!(mass, policy', aqre_p_t)
    posterior .= aqre_p_t .* policy ./ mass'
    return posterior
end

function get_q_s(policy_r::Array{Float64,2}; q_s::Array{Float64,2} = similar(policy_r, n_states, size(policy_r,1)))
    # compute theoretical Q-matrix of the sender
    return mul!(q_s, aqre_reward_matrix_s', policy_r')
end

# AQRE equations and derivatives

function get_aqre_policies(posterior_mean::AbstractVector{Float64}, temp::Float64; policy_s = similar(posterior_mean, n_states, length(posterior_mean)), policy_r = similar(posterior_mean, length(posterior_mean), n_actions))
    # E[-(a-t)^2|m] = -(a-E[t|m])^2 - V(t|m), and V(t|m) cancels in the softmax
    policy_r .= .-abs2.(aqre_A' .- posterior_mean)
    policy_r = get_softmax_policy(policy_r, temp, policy = policy_r)
    policy_s = get_q_s(policy_r, q_s = policy_s)
    policy_s = get_softmax_policy(policy_s, temp, policy = policy_s)
    return policy_s, policy_r
end

function get_aqre_equations(n_messages::Int)
    # get_residual and get_jacobian each reuse their output array
    policy_s, policy_r = zeros(n_states,n_messages), zeros(n_messages,n_actions)
    mass, mean_t, mean_a = zeros(n_messages), zeros(n_messages), zeros(n_messages)
    weights, dq_s, product_s = similar(policy_s), similar(policy_s), similar(policy_s)
    dpolicy_r, loss_r = similar(policy_r), similar(policy_r)
    sum_m, sum_r, sum_s = zeros(1,n_messages), zeros(n_messages,1), zeros(n_states,1)
    identity = I(n_messages)
    residual, jacobian = zeros(n_messages), zeros(n_messages,n_messages+1)

    function get_posterior_mean(posterior_mean::AbstractVector{Float64}, temp::Float64)
        get_aqre_policies(posterior_mean, temp, policy_s = policy_s, policy_r = policy_r)
        get_posterior(policy_s, posterior = weights, mass = mass)
        return mul!(mean_t, weights', aqre_T)
    end

    function get_residual(posterior_mean::AbstractVector{Float64}, temp::Float64)
        # F_m(μ,τ) = μ_m - μ_hat_m(μ,τ), with μ_hat_m = Σ_t p(t|m) t
        residual .= posterior_mean .- get_posterior_mean(posterior_mean, temp)
        return residual
    end

    function get_jacobian(posterior_mean::AbstractVector{Float64}, temp::Float64)
        # derivatives of F with respect to μ and s = log(τ)
        get_posterior_mean(posterior_mean, temp)
        # dμ_hat_m/dx = Σ_t w(t,m) dlogπ_S(m|t)/dx, with w(t,m) = p(t|m)(t-μ_hat_m)
        weights .*= aqre_T .- mean_t'

        # dπ_R(a|m)/dμ_m = (2/τ)π_R(a|m)(a-E[a|m])
        mul!(mean_a, policy_r, aqre_A)
        dpolicy_r .= (2 / temp) .* policy_r .* (aqre_A' .- mean_a)
        # dv_S(t,m)/dμ_m = Σ_a u_S(t,a) dπ_R(a|m)/dμ_m
        get_q_s(dpolicy_r, q_s = dq_s)
        # dF_m/dμ_j = δ_mj - (1/τ)Σ_t w(t,m)(δ_mj-π_S(j|t)) dv_S(t,j)/dμ_j
        product_s .= policy_s .* dq_s
        dF_dposterior_mean = view(jacobian,:,1:n_messages)
        mul!(dF_dposterior_mean, weights', product_s)
        product_s .= weights .* dq_s
        sum!(sum_m, product_s)
        dF_dposterior_mean .= identity .- (Diagonal(view(sum_m,1,:)) .- dF_dposterior_mean) ./ temp

        # dπ_R(a|m)/ds = π_R(a|m)((a-μ_m)^2 - E[(a-μ_m)^2|m])/τ
        loss_r .= abs2.(aqre_A' .- posterior_mean)
        dpolicy_r .= policy_r .* loss_r
        sum!(sum_r, dpolicy_r)
        dpolicy_r .= policy_r .* (loss_r .- sum_r) ./ temp
        get_q_s(dpolicy_r, q_s = dq_s)
        # dlogπ_S(m|t)/ds = (dv_S(t,m)/ds - v_S(t,m))/τ - Σ_j π_S(j|t)(dv_S(t,j)/ds - v_S(t,j))/τ
        dlog_policy_s = get_q_s(policy_r, q_s = product_s)
        dlog_policy_s .= (dq_s .- dlog_policy_s) ./ temp
        dq_s .= policy_s .* dlog_policy_s
        sum!(sum_s, dq_s)
        dlog_policy_s .-= sum_s
        # dF_m/ds = -Σ_t w(t,m) dlogπ_S(m|t)/ds
        dq_s .= weights .* dlog_policy_s
        sum!(sum_m, dq_s)
        jacobian[:,end] .= .-view(sum_m,1,:)
        return jacobian
    end
    return get_residual, get_jacobian
end

function get_aqre_residual(posterior_mean::Array{Float64,1}, temp::Float64)
    # F_m(μ,τ) = μ_m - μ_hat_m(μ,τ), with μ_hat_m = Σ_t p(t|m) t
    policy_s, _ = get_aqre_policies(posterior_mean, temp)
    return posterior_mean - get_posterior(policy_s)' * aqre_T
end

function get_aqre_jacobian(posterior_mean::Array{Float64,1}, temp::Float64)
    _, jacobian = get_aqre_equations(length(posterior_mean))
    return jacobian(posterior_mean, temp)
end

# initial posterior means

function get_initial_posterior_means(policy_s::Array{Float32,2})
    # allocate all messages across the cells of this Nash partition
    posterior_mean = sort(unique(get_posterior(Float64.(policy_s))' * aqre_T))
    posterior_means = Array{Float64,1}[]
    for i in 0:2^(n_messages-1)-1
        partition = digits(i, base=2, pad=(n_messages-1))
        count(partition .== 1) + 1 == length(posterior_mean) || continue
        I_ = diff([0; findall(partition .== 1); n_messages])
        push!(posterior_means, vcat([fill(posterior_mean[j], I_[j]) for j in 1:length(I_)]...))
    end
    return posterior_means
end

# message symmetries during continuation

function get_aqre_projection(posterior_mean::Array{Float64,1})
    # P projects onto allowed changes: μ = E[t] + P(μ-E[t])
    # μ_m = μ_l is preserved by averaging over the messages with the same mean
    near = abs.(posterior_mean .- posterior_mean') .< 1e-10
    reflected = aqre_bias == 0 && maximum(abs, posterior_mean + reverse(posterior_mean) .- 1) < 1e-12
    if reflected == true
        near = near .& reverse(near, dims=(1,2))
    end
    # group messages with identical columns in near (closeness need not be transitive)
    is_equal = [near[:,m] == near[:,l] for m in 1:n_messages, l in 1:n_messages]
    projection = is_equal ./ sum(is_equal, dims=2)
    if reflected == true
        projection = projection * (I - reverse(I(n_messages), dims=1)) / 2
    end
    return projection
end

# continuation step

function get_continuation_solver(predicted_point::Array{Float64,1}, tangent::Array{Float64,1}, projection::Array{Float64,2})
    get_residual, get_jacobian = get_aqre_equations(n_messages)
    complement = I - projection
    difference = similar(predicted_point)
    centered, adjustment = zeros(n_messages), zeros(n_messages)

    function get_continuation_residual(residual, point, parameters)
        posterior_mean, temp = view(point,1:n_messages), exp(point[end])
        # y = (μ_1, ..., μ_n_messages, log(τ)), v = unit tangent
        # P F(μ,τ) + (I-P)(μ-E[t]) = 0
        # Σ_j v_j (y_j - y_pred_j) = 0
        mul!(view(residual,1:n_messages), projection, get_residual(posterior_mean, temp))
        centered .= posterior_mean .- dot(aqre_p_t, aqre_T)
        mul!(adjustment, complement, centered)
        view(residual,1:n_messages) .+= adjustment
        difference .= point .- predicted_point
        residual[end] = dot(tangent, difference)
        return residual
    end

    function get_projected_jacobian(jacobian, point)
        # P is fixed along the branch
        mul!(jacobian, projection, get_jacobian(view(point,1:n_messages), exp(point[end])))
        view(jacobian,:,1:n_messages) .+= complement
        return jacobian
    end

    function get_continuation_jacobian(jacobian, point, parameters)
        get_projected_jacobian(view(jacobian,1:n_messages,:), point)
        jacobian[end,:] .= tangent
        return jacobian
    end

    f = NonlinearFunction{true}(get_continuation_residual; jac = get_continuation_jacobian)
    problem = NonlinearProblem(f, copy(predicted_point))
    solver = init(problem, TrustRegion(); abstol = 1e-12, reltol = 0.0, maxiters = 100)
    return solver, get_residual, get_projected_jacobian
end

function get_continuation_tangent(point, reference_tangent, jacobian, get_projected_jacobian)
    # tangent to the constrained AQRE equations, oriented using the previous direction
    get_projected_jacobian(jacobian, point)
    basis = nullspace(jacobian; rtol = 1e-10)
    size(basis,2) == 1 || return nothing
    tangent = view(basis,:,1)
    alignment = dot(tangent, reference_tangent)
    abs(alignment) > 1e-12 || return nothing
    reference_tangent .= sign(alignment) .* tangent
    return reference_tangent
end

# solve at a fixed temperature (log(τ) = point[end])
function solve_aqre(point::Array{Float64,1}, projection::Array{Float64,2})
    solver, _, _ = get_continuation_solver(point, vcat(zeros(n_messages), 1.0), projection)
    return solve!(solver)
end

# trace a branch

function get_merger_weight(previous_point, next_point, projection, m, l)
    # a gap can cross zero or reach the tie from one side
    previous_gap = previous_point[l] - previous_point[m]
    next_gap = next_point[l] - next_point[m]
    crossed = previous_gap * next_gap <= 0 && max(abs(previous_gap), abs(next_gap)) > 1e-8
    reached = abs(next_gap) <= 1e-8 < abs(previous_gap)
    (crossed || reached) && norm(projection[:,l] - projection[:,m]) > 1e-8 || return nothing
    return clamp(previous_gap / (previous_gap - next_gap), 0.0, 1.0)
end

function has_merger(previous_point, next_point, projection)
    return any(get_merger_weight(previous_point, next_point, projection, m, l) !== nothing for m in 1:n_messages for l in m+1:n_messages)
end

function trace_aqre(point::Array{Float64,1}, projection::Array{Float64,2}; lower_temp = temp_min, step_size = 0.005, min_step_size = 1e-8, max_steps = 10000, stop_at_merger = false, direction = vcat(zeros(n_messages), 1.0))
    # orient the first step towards higher temperatures unless a direction is supplied
    points = [point]
    predicted_point, tangent = copy(point), copy(direction)
    solver, get_residual, get_projected_jacobian = get_continuation_solver(predicted_point, tangent, projection)
    jacobian = zeros(n_messages, length(point))
    tangent = get_continuation_tangent(point, tangent, jacobian, get_projected_jacobian)
    for step in 1:max_steps
        tangent === nothing && return points, "singular_tangent"
        predicted_point .= point .+ step_size .* tangent
        SciMLBase.reinit!(solver, predicted_point)
        solution = solve!(solver)
        if SciMLBase.successful_retcode(solution) && norm(solution.u - predicted_point) <= step_size / 2
            temp = exp(solution.u[end])
            if temp < lower_temp || temp > temp_max
                # solve at the boundary bracketed by the last step
                boundary = clamp(temp, lower_temp, temp_max)
                abs(point[end] - log(boundary)) <= 1e-12 && return points, "temperature_limit"
                weight = (log(boundary) - point[end]) / (solution.u[end] - point[end])
                guess = point + weight * (solution.u - point)
                endpoint = solve_aqre(guess, projection)
                if SciMLBase.successful_retcode(endpoint) && norm(endpoint.u - guess) <= norm(solution.u - point)
                    maximum(abs, get_aqre_residual(endpoint.u[1:n_messages], boundary)) <= 1e-10 || return points, "unresolved_boundary"
                    push!(points, endpoint.u)
                    return points, "temperature_limit"
                end
                return points, "unresolved_boundary"
            end
            if maximum(abs, get_residual(view(solution.u,1:n_messages), temp)) <= 1e-10
                point = copy(solution.u)
                push!(points, point)
                stop_at_merger && has_merger(points[end-1], point, projection) && return points, "merger_candidate"
                tangent = get_continuation_tangent(point, tangent, jacobian, get_projected_jacobian)
                continue
            end
        end
        step_size /= 2
        step_size >= min_step_size || return points, "step_too_small"
    end
    return points, "step_limit"
end

# symmetry-breaking junctions

function get_aqre_merger_residual(point::Array{Float64,1}, parameters::Tuple)
    projection, m = parameters
    posterior_mean, temp = point[1:n_messages], exp(point[end])
    policy_s, policy_r = get_aqre_policies(posterior_mean, temp)
    posterior = get_posterior(policy_s)
    var_t = sum(posterior[:,m] .* (aqre_T .- dot(posterior[:,m], aqre_T)).^2)
    var_a = sum(policy_r[m,:] .* (aqre_A .- dot(policy_r[m,:], aqre_A)).^2)
    # at a split, 1 - 4 V(t|m) V(a|m) / τ^2 = 0
    residual = projection * (posterior_mean - posterior' * aqre_T) + (I - projection) * (posterior_mean .- aqre_p_t'aqre_T)
    return vcat(residual, 1 - 4 * var_t * var_a / temp^2)
end

function get_message_gap_residual(point::Array{Float64,1}, parameters::Tuple)
    projection, m, l, gap = parameters
    posterior_mean = point[1:n_messages]
    residual = projection * get_aqre_residual(posterior_mean, exp(point[end])) + (I - projection) * (posterior_mean .- aqre_p_t'aqre_T)
    # divide the splitting equation by the imposed nonzero gap
    contrast = projection[:,l] - projection[:,m]
    residual += (1/gap - 1) * contrast * (dot(contrast, residual) / dot(contrast, contrast))
    return vcat(residual, posterior_mean[l] - posterior_mean[m] - gap)
end

function solve_aqre_junction(residual, guess::Array{Float64,1}, parameters::Tuple, lower_temp::Float64; abstol = 1e-12)
    problem = NonlinearProblem(residual, guess, parameters)
    solution = solve(problem, TrustRegion(autodiff = AutoFiniteDiff()); abstol = abstol, reltol = 0.0, maxiters = 100)
    SciMLBase.successful_retcode(solution) || return nothing
    temp = exp(solution.u[end])
    lower_temp <= temp <= temp_max || return nothing
    max(maximum(abs, solution.resid), maximum(abs, get_aqre_residual(solution.u[1:n_messages], temp))) <= 1e-10 || return nothing
    return solution.u
end

function approaches_aqre_junction(point, junction, projection, m, l, lower_temp)
    # halve the gap four times and check that the solutions approach the junction
    # cannot distinguish junctions closer than the last gap
    distance = norm(point - junction)
    for i in 1:4
        gap = (point[l] - point[m]) / 2
        next_point = solve_aqre_junction(get_message_gap_residual, (point + junction)/2, (projection,m,l,gap), lower_temp; abstol = 1e-10)
        next_point === nothing && return false
        norm(next_point - point) < norm(point - junction) && norm(next_point - junction) < norm(point - junction) || return false
        point = next_point
    end
    return norm(point - junction) <= distance / 8
end

function solve_aqre_merger(previous_point::Array{Float64,1}, next_point::Array{Float64,1}, projection::Array{Float64,2}, m::Int, l::Int, lower_temp::Float64, weight::Float64)
    # locate the split on the face where messages m and l have the same mean
    contrast = projection[:,l] - projection[:,m]
    parent = projection - contrast * contrast' / dot(contrast, contrast)
    guess = previous_point + weight * (next_point - previous_point)
    merger = solve_aqre_junction(get_aqre_merger_residual, guess, (parent,m), lower_temp)
    merger === nothing && return nothing
    norm(merger - guess) <= norm(next_point - previous_point) || return nothing
    # start from the endpoint farther from the tie
    child = weight >= 0.5 ? previous_point : next_point
    approaches_aqre_junction(child, merger, projection, m, l, lower_temp) || return nothing
    return merger, parent
end

function get_message_ties(projection)
    # two messages stay tied if their columns in the projection are equal
    return [norm(projection[:,m] - projection[:,l]) < 1e-10 for m in 1:n_messages, l in 1:n_messages]
end

function get_split_junctions(points, projection, lower_temp)
    # locate splits on the face where each group of messages stays tied
    tied = get_message_ties(projection)
    junctions = []
    for group in unique(eachcol(tied))
        count(group) > 1 || continue
        m = findfirst(group)
        splitting = [last(get_aqre_merger_residual(point, (projection,m))) for point in points]
        for i in 2:length(points)
            # skip the split a trace starts from
            splitting[i-1] * splitting[i] < 0 && abs(splitting[i-1]) > 1e-8 || continue
            weight = splitting[i-1] / (splitting[i-1] - splitting[i])
            previous_point, next_point = points[i-1], points[i]
            guess = previous_point + weight * (next_point - previous_point)
            junction = solve_aqre_junction(get_aqre_merger_residual, guess, (projection,m), lower_temp)
            junction === nothing && continue
            norm(junction - guess) <= norm(next_point - previous_point) && push!(junctions, (junction,m))
        end
    end
    return junctions, tied
end

function get_aqre_connection(point::Array{Float64,1}, projection::Array{Float64,2}, lower_temp::Float64; mergers = [], splits = [], step_size = 0.005, max_traces = 100)
    # follow the merger path first, then any additional branches found at a split
    pending, starts = [], [point]
    path, path_splits = mergers, []
    status = nothing
    direction = vcat(zeros(n_messages), 1.0)

    function add_branches!(junction, tied, message, prior_mergers, prior_splits)
        # keep the other tied groups together when this group splits
        group = findall(tied[:,message])
        for k in 1:length(group)-1
            lower, upper = group[1:k], group[k+1:end]
            is_equal = copy(tied)
            is_equal[lower,upper] .= false
            is_equal[upper,lower] .= false
            split_projection = is_equal ./ sum(is_equal, dims=2)
            # keep the first solve close to the tie even when the continuation step is larger
            gap = min(step_size, 0.004)
            guess = copy(junction)
            guess[lower] .-= gap * (length(upper)/length(group))
            guess[upper] .+= gap * (length(lower)/length(group))
            m, l = first(lower), first(upper)
            start = solve_aqre_junction(get_message_gap_residual, guess, (split_projection,m,l,gap), lower_temp; abstol = 1e-10)
            start === nothing && continue
            any(previous -> norm(previous - start) < 1e-7, starts) && continue
            approaches_aqre_junction(start, junction, split_projection, m, l, lower_temp) || continue
            push!(starts, start)
            # the number of preceding mergers locates this split on the path
            record = Dict("after_mergers" => length(prior_mergers), "lower" => lower, "upper" => upper, "junction" => junction, "start" => start)
            push!(pending, (start,split_projection,normalize(start - junction),copy(prior_mergers),[prior_splits; [record]]))
        end
    end

    n_traces = 0
    while true
        if maximum(abs, point[1:n_messages] .- aqre_p_t'aqre_T) <= 1e-10
            if isempty(path_splits) == false
                empty!(mergers)
                append!(mergers, path)
                append!(splits, path_splits)
            end
            return "connected"
        end
        n_traces >= max_traces && return "trace_limit"
        n_traces += 1
        points, stop = trace_aqre(point, projection; lower_temp = lower_temp, step_size = step_size, stop_at_merger = true, direction = direction)
        junctions, tied = get_split_junctions(points, projection, lower_temp)
        for (junction, m) in junctions
            add_branches!(junction, tied, m, path, path_splits)
        end
        junction = nothing
        for i in 2:length(points)
            previous_point, next_point = points[i-1], points[i]
            unresolved = false
            for m in 1:n_messages, l in m+1:n_messages
                weight = get_merger_weight(previous_point, next_point, projection, m, l)
                weight === nothing && continue
                junction = solve_aqre_merger(previous_point, next_point, projection, m, l, lower_temp, weight)
                if junction !== nothing
                    merger, parent = junction
                    push!(path, (m,l,merger))
                    tied = get_message_ties(parent)
                    add_branches!(merger, tied, m, path, path_splits)
                    break
                end
                unresolved = true
            end
            junction !== nothing && break
            if unresolved == true
                stop = "unresolved_merger"
                break
            end
        end
        # continue through each merger before taking the next branch at a split
        if junction !== nothing
            point, projection = junction
            direction = vcat(zeros(n_messages), 1.0)
        else
            # report where the original merger path stopped if no branch connects
            isempty(path_splits) && (status = stop)
            isempty(pending) && return status
            point, projection, direction, path, path_splits = popfirst!(pending)
        end
    end
end

function get_aqre_roots(n_intervals::Int; failures = Dict())
    # solve at temp_min from every ordered tuple of posterior means on a grid, and keep the distinct solutions
    same_root(x,y) = all(abs(x[m] - y[m]) < 1e-7 for m in 1:n_messages)
    grid = range(0, 1, length = n_intervals+1)
    projection = Matrix(1.0I, n_messages, n_messages)
    roots_by_last = [Array{Float64,1}[] for _ in grid]
    failures_by_last = [Dict() for _ in grid]
    # independent searches conditional on the largest starting mean
    Threads.@threads :greedy for k in length(grid):-1:1
        local_roots, local_failures = roots_by_last[k], failures_by_last[k]
        predicted_point, tangent = [zeros(n_messages-1); grid[k]; log(temp_min)], vcat(zeros(n_messages), 1.0)
        solver, get_residual, _ = get_continuation_solver(predicted_point, tangent, projection)
        posterior_mean = zeros(n_messages)
        smaller = view(grid, 1:k)
        for guess in Iterators.product(ntuple(i -> smaller, n_messages-1)...)
            issorted(guess) || continue
            predicted_point[1:n_messages-1] .= guess
            SciMLBase.reinit!(solver, predicted_point)
            solution = solve!(solver)
            if SciMLBase.successful_retcode(solution) == false
                reason = solution.retcode
                local_failures[reason] = get(local_failures, reason, 0) + 1
                continue
            end
            posterior_mean .= view(solution.u,1:n_messages)
            sort!(posterior_mean)
            any(x -> same_root(x,posterior_mean), local_roots) && continue
            if maximum(abs, get_residual(posterior_mean, temp_min)) <= 1e-10
                push!(local_roots, copy(posterior_mean))
            else
                local_failures["residual"] = get(local_failures, "residual", 0) + 1
            end
        end
    end
    # collect in grid order so results are independent of the number of threads
    posterior_means = Array{Float64,1}[]
    for k in eachindex(grid)
        for (reason, n) in failures_by_last[k]
            key = string(reason)
            failures[key] = get(failures, key, 0) + n
        end
        for root in roots_by_last[k]
            any(x -> same_root(x,root), posterior_means) || push!(posterior_means, root)
        end
    end
    return posterior_means
end

function get_aqre_nash_match(initial_mean::Array{Float64,1}, temp::Float64, induced_actions::Array{Float32,3}, idx::Int)
    # match P(a|t) to the Nash outcome at τ and τ/2
    posterior_mean = initial_mean
    point = nothing
    for tau in (temp, temp/2)
        solution = solve_aqre(vcat(posterior_mean, log(tau)), get_aqre_projection(posterior_mean))
        SciMLBase.successful_retcode(solution) || return nothing, "cold_solve_failed"
        posterior_mean = solution.u[1:n_messages]
        maximum(abs, get_aqre_residual(posterior_mean, tau)) <= 1e-10 || return nothing, "cold_solve_failed"
        policy_s, policy_r = get_aqre_policies(posterior_mean, tau)
        actions = policy_s * policy_r
        matches = [maximum(abs, actions - induced_actions[:,:,j]) <= 0.001 for j in 1:size(induced_actions,3)]
        matches[idx] == true && count(matches) == 1 || return nothing, "no_cold_match"
        tau == temp && (point = solution.u)
    end
    return point, "matched"
end

function get_connected_nash(set_nash::Dict; attempts = [])
    is_connected = falses(set_nash["n_nash"])
    for idx in 1:set_nash["n_nash"], initial_mean in get_initial_posterior_means(set_nash["policy_s"][:,:,idx])
        # try a lower temperature if there is no Nash match
        for temp in (temp_min, temp_min/2, temp_min/4)
            point, status = get_aqre_nash_match(initial_mean, temp, set_nash["induced_actions"], idx)
            mergers, splits = [], []
            if status == "matched"
                status = get_aqre_connection(point, get_aqre_projection(point[1:n_messages]), temp; mergers = mergers, splits = splits)
            end
            attempt = Dict("nash_idx" => idx, "initial_mean" => initial_mean, "temp" => temp, "status" => status, "mergers" => mergers)
            isempty(splits) == false && (attempt["splits"] = splits)
            push!(attempts, attempt)
            status == "connected" && (is_connected[idx] = true)
            point !== nothing && break
        end
    end
    return is_connected
end

function get_partitional_endpoints(roots, traces, set_nash)
    # match the sender partition and P(a|t) at the cold ends of each trace
    tol = 1f-5
    partitions = [get_partition(set_nash["policy_s"][:,:,j], tol = tol) for j in 1:set_nash["n_nash"]]
    matched = falses(length(roots))
    step = log(2)/8
    for (i,root) in enumerate(roots)
        posterior_mean = root
        point = vcat(root, log(temp_min))
        solver, get_residual, _ = get_continuation_solver(point, vcat(zeros(n_messages), 1.0), get_aqre_projection(root))
        previous_idx, n_matched = 0, 0
        # check the same Nash match over a halving of the temperature
        for k in 0:24
            point[1:n_messages] .= posterior_mean
            point[end] = log(temp_min) - k*step
            SciMLBase.reinit!(solver, point)
            solution = solve!(solver)
            SciMLBase.successful_retcode(solution) || break
            next_mean = solution.u[1:n_messages]
            norm(next_mean - posterior_mean) <= step/2 || break
            temp = exp(point[end])
            maximum(abs, get_residual(next_mean, temp)) <= 1e-10 || break
            posterior_mean = next_mean
            policy_s, policy_r = get_aqre_policies(posterior_mean, temp)
            idx = findfirst(==(get_partition(Float32.(policy_s), tol = tol)), partitions)
            if idx === nothing || maximum(abs, policy_s * policy_r - set_nash["induced_actions"][:,:,idx]) > tol
                previous_idx, n_matched = 0, 0
                continue
            end
            n_matched = idx == previous_idx ? n_matched + 1 : 1
            previous_idx = idx
            if n_matched == 9
                matched[i] = true
                break
            end
        end
    end
    partitional = copy(matched)
    for (i,(points,stop)) in enumerate(traces)
        endpoint = last(points)
        stop == "temperature_limit" && abs(endpoint[end] - log(temp_min)) <= 1e-10 || continue
        posterior_mean = sort(endpoint[1:n_messages])
        partitional[i] = matched[i] || any(matched[j] && maximum(abs, roots[j] - posterior_mean) < 1e-7 for j in eachindex(roots))
    end
    return partitional
end

# stochastic learning paths

function get_aqre_information(policy_s::Array{Float32,2})
    # I = V(E[t|m]) / V(t)
    @fastmath e_t = p_t'T
    @fastmath v_t = sum(p_t[t] * (T[t]-e_t)^2 for t in 1:n_states)
    @fastmath p_m = policy_s'p_t
    e_tm = [sum((@fastmath p_t[t] * policy_s[t,m] / p_m[m]) * T[t] for t in 1:n_states) for m in 1:n_messages]
    return @fastmath (v_t - sum(p_t[t] * policy_s[t,m] * (T[t] - e_tm[m])^2 for m in 1:n_messages, t in 1:n_states if p_m[m] != 0)) / v_t
end

function run_simulation_path(Q_s::Array{Float32,2}, Q_r::Array{Float32,2}, record_episodes::Array{Int64,1}; rng::MersenneTwister=MersenneTwister())
    # record informativeness during learning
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
        insorted(ep, record_episodes) && push!(posterior_mean_variance, get_aqre_information(policy_s))
        n_s = is_approx_unchanged(policy_s, policy_s_, n_s)
        n_r = is_approx_unchanged(policy_r, policy_r_, n_r)
        min(n_s, n_r) == convergence_threshold && break
    end
    return posterior_mean_variance
end

function get_learning_paths(record_episodes::Array{Int64,1})
    # preallocate output array
    posterior_mean_variance = Vector{Vector{Float32}}(undef, n_simulations)
    rngs = [MersenneTwister(z) for z in 1:n_simulations]
    progress = Progress(n_simulations, color=:white, showspeed=true)
    Threads.@threads for z in 1:n_simulations
        rng = rngs[z]
        # initialize Q-matrices
        Q0_s, Q0_r = init_agents(rng)
        # run simulation
        posterior_mean_variance[z] = run_simulation_path(Q0_s, Q0_r, record_episodes, rng=rng)
        next!(progress)
    end
    n_recorded = minimum(length, posterior_mean_variance)
    return [path[i] for path in posterior_mean_variance, i in 1:n_recorded]
end

# figures

function get_aqre_plot_indices(temps, information)
    # keep temperature reversals and both ends of the trace
    n_points = length(temps)
    n_points <= 2 && return collect(1:n_points)
    log_temp = log.(Float64.(temps))
    information = Float64.(information)
    changes = diff(log_temp)
    moving = findall(!iszero, changes)
    indices = [1]
    for k in 2:length(moving)
        i, j = moving[k-1], moving[k]
        if sign(changes[i]) != sign(changes[j])
            push!(indices, i+1)
            i+1 < j && push!(indices, j)
        end
    end
    push!(indices, n_points)
    intervals = collect(zip(indices[1:end-1], indices[2:end]))

    # replace a segment by a line only within 1e-5 in log(τ) and I
    while isempty(intervals) == false
        i, j = pop!(intervals)
        j - i <= 1 && continue
        log_temp_error = abs.(log_temp[i:j] - range(log_temp[i], log_temp[j], length = j - i + 1))
        information_error = abs.(information[i:j] - range(information[i], information[j], length = j - i + 1))
        max_error, split_idx = findmax(max.(log_temp_error, information_error))
        if max_error > 1e-5
            split_idx += i-1
            push!(indices, split_idx)
            push!(intervals, (i,split_idx), (split_idx,j))
        end
    end
    return sort!(indices)
end

function plot_aqre(traces; partitional = trues(length(traces)), learning = nothing, temps = nothing)
    # initialize tikz plot
    pl = @pgf Axis(
        {
            title = string(raw"$n = ", n_states, raw",\ b = ", aqre_bias, raw"$"),
            scale_only_axis = true, width = "4.2cm", height = "3.15cm",
            xmode = "log", xmin = temp_min, xmax = temp_max, x_dir = "reverse",
            xtick = [0.01,0.1,0.5], xticklabels = [raw"$10^{-2}$",raw"$10^{-1}$",raw"$0.5$"],
            ymin = 0, ymax = 1, enlarge_y_limits = 0.1,
            xlabel = raw"$\tau$", ylabel = raw"$I(\pi^S)$", ylabel_style = "rotate=-90",
            y_tick_label_style = "{/pgf/number format/fixed, /pgf/number format/precision=2}",
            scaled_y_ticks = true, tick_align = "outside", clip = true,
        }
    )
    # informativeness along each trace
    light_temp, light_information = Float64[], Float64[]
    for (i,(points,stop)) in enumerate(traces)
        temps_ = [exp(point[end]) for point in points]
        posterior_mean_variance_ = [get_aqre_information(Float32.(first(get_aqre_policies(point[1:n_messages], exp(point[end]))))) for point in points]
        indices = get_aqre_plot_indices(temps_, posterior_mean_variance_)
        if partitional[i] == true
            push!(pl, @pgf Plot({no_marks, color = "black!55", line_width = "0.8pt"}, Table(x = temps_[indices], y = posterior_mean_variance_[indices])))
        else
            append!(light_temp, temps_[indices])
            append!(light_information, posterior_mean_variance_[indices])
            push!(light_temp, NaN)
            push!(light_information, NaN)
        end
        if stop != "temperature_limit" || length(points) == 1
            opacity = partitional[i] ? 1.0 : 0.25
            push!(pl, @pgf Plot({only_marks, mark = "*", mark_size = "0.6pt", color = "black!55", opacity = opacity}, Coordinates([(temps_[end],posterior_mean_variance_[end])])))
        end
    end
    if isempty(light_temp) == false
        pushfirst!(pl.contents, @pgf Plot({unbounded_coords = "jump", no_marks, color = "black!55", draw_opacity = 0.25, line_width = "0.8pt"}, Table(x = light_temp[1:end-1], y = light_information[1:end-1])))
    end
    # learning data: rows are runs, columns are recorded episodes
    # arithmetic mean and pointwise 10th and 90th percentiles
    learning === nothing && return pl
    average = mean(learning, dims = 1)[:]
    percentiles = quantile_(learning, [0.1,0.9], dims = 1)
    push!(pl, @pgf Plot({no_marks, draw = "none", fill = "orange", fill_opacity = 0.15, forget_plot}, Table(x = vcat(temps, reverse(temps), temps[1]), y = vcat(percentiles[1,:], reverse(percentiles[2,:]), percentiles[1,1]))))
    push!(pl, @pgf Plot({no_marks, color = "orange", line_width = "2.5pt", opacity = 0.4, line_join = "round"}, Table(x = temps, y = average)))
    return pl
end

function plot_aqre_branches(traces, partitional)
    # one panel per root found at temp_min
    panels = []
    for (i,trace) in enumerate(traces)
        pl = plot_aqre([trace]; partitional = [partitional[i]])
        stop = last(trace)
        title = string(raw"$b = ", aqre_bias, raw"$, root ", i)
        pl.options["title"] = stop == "temperature_limit" ? title : title * ", " * replace(stop, "_" => " ")
        (i-1) % 3 != 0 && (pl.options["ylabel"] = "")
        push!(panels, pl)
    end
    return @pgf GroupPlot({group_style = {group_size = "3 by $(cld(length(panels),3))", horizontal_sep = "0.9cm", vertical_sep = "1.8cm"}}, panels...)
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

function get_terminal_information(input_dir::String)
    # read learning parameters and terminal sender Q-matrices
    isdir(input_dir) || error("simulation directory not found: $input_dir (use --in_dir)")
    first_game = join([n_states, n_actions, n_messages, Float32(first(reachability_biases)), loss_type, dist_type], "_")
    if isdir(joinpath(input_dir, first_game)) == false
        dirs = filter(isdir, readdir(input_dir, join = true))
        dirs = setdiff(dirs, joinpath.(input_dir, ["pdf","temp","tikz"]))
        length(dirs) == 1 || error("specify the simulation parameter directory with --in_dir")
        input_dir = first(dirs)
    end
    information = []
    settings = Dict()
    schedule_keys = ("expl0_s","expl0_r","expl_decay_s","expl_decay_r","alpha_s","alpha_r","q_init","convergence_threshold","n_max_episodes","n_simulations")
    for b in reachability_biases
        dir = joinpath(input_dir, join([n_states, n_actions, n_messages, Float32(b), loss_type, dist_type], "_"))
        cfg = load(joinpath(dir, "config.jld2"))
        game = (cfg["n_states"], cfg["n_actions"], cfg["n_messages"], Float32(cfg["bias"]))
        game == (n_states, n_actions, n_messages, Float32(b)) || error("archive game mismatch at b=$b")
        cfg["loss"] == loss_type && cfg["dist"] == dist_type && cfg["policy_type"] == "softmax" || error("archive specification mismatch at b=$b")
        schedule = Dict(k => cfg[k] for k in schedule_keys)
        isempty(settings) && (settings = schedule)
        schedule == settings || error("inconsistent archive settings at b=$b")
        Q_s = load(joinpath(dir, "results.jld2"), "Q_s")
        size(Q_s) == (n_states,n_messages,cfg["n_simulations"]) || error("archive dimensions mismatch at b=$b")
        push!(information, [get_posterior_mean_variance(get_policy(Q_s[:,:,z], 1f-30)) for z in 1:size(Q_s,3)])
    end
    return hcat(information...), settings
end

# main

function main(input_dir::String, output_dir::String)
    reachability_biases == range(0.0, 0.5, length(reachability_biases)) || error("the reachability plot requires evenly spaced biases from 0 to 0.5")
    println("\n [GAME]")
    println(" n_states: \t ", n_states)
    println(" n_actions: \t ", n_actions)
    println(" n_messages: \t ", n_messages)
    println(" loss type: \t ", loss_type)
    println(" distribution: \t ", dist_type)
    println("\n [Q-LEARNING]")
    println(" n_simulations:  ", n_simulations, "\n")
    println("reading simulation data...")
    @time terminal_information, archive_settings = get_terminal_information(input_dir)
    mkpath(output_dir)

    # record episodes
    record_episodes = unique(floor.(Int, range(0, log(Float64(expl0_s)/temp_min)/expl_decay_s, length = 100)) .+ 1)
    filter!(ep -> ep <= n_max_episodes && temp_min <= expl_s[ep] <= temp_max, record_episodes)
    panels, branches = [], []
    for (i,b) in enumerate(biases)
        set_bias(b)
        println("\n b = ", b)
        println("computing aqre branches...")
        # trace from every AQRE found at temp_min
        failures = Dict()
        @time roots = get_aqre_roots(n_grid_intervals; failures = failures)
        isempty(roots) && error("no cold roots found")
        @time traces = [trace_aqre(vcat(root,log(temp_min)), get_aqre_projection(root)) for root in roots]
        partitional = get_partitional_endpoints(roots, traces, get_monotone_partitional_equilibria())
        println("running the simulation...")
        @time learning = get_learning_paths(record_episodes)
        temps = expl_s[record_episodes[1:size(learning,2)]]
        println("saving figures...")
        push!(panels, plot_aqre(traces; partitional = partitional, learning = learning, temps = temps))
        push!(branches, Dict("bias" => b, "roots" => roots, "traces" => traces, "grid_failures" => failures, "partitional" => partitional))
        appendix = plot_aqre_branches(traces, partitional)
        pgfsave(joinpath(output_dir, "branches_$(i).tikz"), appendix)
        pgfsave(joinpath(output_dir, "branches_$(i).pdf"), appendix)
    end
    for i in 2:length(panels)
        panels[i].options["ylabel"] = ""
    end
    pl = @pgf GroupPlot({group_style = {group_size = "$(length(panels)) by 1", horizontal_sep = "0.9cm"}}, panels...)
    pgfsave(joinpath(output_dir, "aqre_branches.tikz"), pl)
    pgfsave(joinpath(output_dir, "aqre_branches.pdf"), pl)

    posterior_mean_variance_nash, is_connected = [], []
    attempts = []
    println("\ncomputing paths to babbling...")
    @time for b in reachability_biases
        set_bias(b)
        set_nash = get_monotone_partitional_equilibria()
        # uniform prior: I = 1 - Σ_c k_c(k_c^2-1) / [n(n^2-1)], where k_c is the size of cell c
        information = Float64[]
        for policy_s in eachslice(set_nash["policy_s"], dims=3)
            cells = [argmax(policy_s[t,:]) for t in 1:n_states]
            sizes = [count(==(m), cells) for m in unique(cells)]
            push!(information, 1 - sum(k -> k*(k^2-1), sizes) / (n_states*(n_states^2-1)))
        end
        push!(posterior_mean_variance_nash, information)
        starts = []
        push!(is_connected, get_connected_nash(set_nash; attempts = starts))
        push!(attempts, starts)
    end
    println("saving figures to ", output_dir, "...")
    pl = plot_aqre_reachability(terminal_information, posterior_mean_variance_nash, is_connected)
    pgfsave(joinpath(output_dir, "reachability.tikz"), pl)
    pgfsave(joinpath(output_dir, "reachability.pdf"), pl)
    return Dict("biases" => biases, "branches" => branches, "reachability_biases" => reachability_biases, "is_connected" => is_connected, "attempts" => attempts, "archive_settings" => archive_settings)
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg_settings = ArgParseSettings()
    @add_arg_table! arg_settings begin
        "--in_dir", "-i"
            default = joinpath(@__DIR__, "out_$(n_states)states")
            help = "directory containing the simulation runs"
        "output_dir"
            default = joinpath(@__DIR__, "out_aqre")
            help = "figure output directory"
    end
    args = parse_args(arg_settings)
    main(abspath(args["in_dir"]), abspath(args["output_dir"]))
end
