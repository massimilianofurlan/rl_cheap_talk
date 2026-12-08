
# play and learn: training 

function run_stochastic(Q_s::Array{Float32,2}, Q_r::Array{Float32,2}; rng::MersenneTwister=MersenneTwister())
    # main function, runs simulation and returns Q matrices of the agents 
    n_visits = zeros(Int64, n_states, n_messages, n_actions)                    # initialize visit counts
    policy_s, policy_r = get_policy(Q_s, expl0_s), get_policy(Q_r, expl0_r)     # initialize policies
    policy_s_, policy_r_ = copy(policy_s), copy(policy_r)                       # copy of agents policies to asess convergence
    n_r, n_s = 0, 0                                                             # n_s, s_r count episodes w/ similar policy
    for ep in 1:n_max_episodes
        t = sample_(rng, p_t)                                                   # draw state of the world from prior
        m = get_action(policy_s, Q_s, expl_s[ep], t, rng)                       # update policy and get action of sender
        a = get_action(policy_r, Q_r, expl_r[ep], m, rng)                       # update policy and get action of receiver
        n_visits[t, m, a] += 1                                                  # increment visit count for (t,m,a)
        reward_s, reward_r = reward_matrix_s[a,t], reward_matrix_r[a,t]         # get utilities
        Q_s = update_q(Q_s, t, m, reward_s, alpha_s)                            # update Q-matrix of sender
        Q_r = update_q(Q_r, m, a, reward_r, alpha_r)                            # update Q-matrix of receiver
        n_s = is_approx_unchanged(policy_s, policy_s_, n_s)                     # if policy approx unchanged increment else reset
        n_r = is_approx_unchanged(policy_r, policy_r_, n_r)                     # if policy approx unchanged increment else reset
        min(n_s, n_r) == convergence_threshold && return Q_s, Q_r, ep, n_visits # break if policies have converged
    end
    return Q_s, Q_r, n_max_episodes, n_visits
end

function run_deterministic(Q_s::Array{Float32,2}, Q_r::Array{Float32,2}; rng=nothing)
    # run expected updates and return Q matrices of the agents
    n_visits = zeros(Int64, n_states, n_messages, n_actions)
    policy_s, policy_r = get_policy(Q_s, expl0_s), get_policy(Q_r, expl0_r)
    policy_s_, policy_r_ = copy(policy_s), copy(policy_r)
    n_r, n_s = 0, 0
    for ep in 1:n_max_episodes
        policy_s = get_policy(Q_s, expl_s[ep], policy = policy_s)
        policy_r = get_policy(Q_r, expl_r[ep], policy = policy_r)
        Q_s = expected_update_q_s(Q_s, policy_s, policy_r)
        Q_r = expected_update_q_r(Q_r, policy_s, policy_r)
        n_s = is_approx_unchanged(policy_s, policy_s_, n_s)
        n_r = is_approx_unchanged(policy_r, policy_r_, n_r)
        min(n_s, n_r) == convergence_threshold && return Q_s, Q_r, ep, n_visits
    end
    return Q_s, Q_r, n_max_episodes, n_visits
end

function is_approx_unchanged(policy::Array{Float32,2}, policy_::Array{Float32,2}, n::Int64)
    # if policy is approximately equal to policy_ increment n else reset to 0 and set new current policy
    if is_approx(policy, policy_)
        n += 1
    else
        n = 0
        copy!(policy_, policy) 
    end
    return n
end

# Q-learning

function init_agents(rng::MersenneTwister)
    # initialize Q matrices and policies
    if q_init == "random"
        # randomly inizialize Q-matrices in interval [babbling_reward_i,0]
        Q_s = babbling_reward_s * rand(rng, Float32, n_states, n_messages)
        Q_r = babbling_reward_r * rand(rng, Float32, n_messages, n_actions)
    elseif q_init == "optimistic"
        # optimistic initialization (agents get take more than 0)
        Q_s = zeros(Float32, n_states, n_messages)
        Q_r = zeros(Float32, n_messages, n_actions)
    elseif q_init == "pessimistic"
        # pessimistic initialization
        Q_s = babbling_reward_s * ones(Float32, n_states, n_messages)
        Q_r = babbling_reward_r * ones(Float32, n_messages, n_actions)
    end
    return Q_s, Q_r
end

function update_q(Q::Array{Float32,2}, state::Int64, action::Int64, reward::Float32, alpha::Float32)
    # value iteration:  Q(s,a) <-  (1 - alpha) * Q[state,action] + alpha * reward
    @fastmath Q[state,action] += alpha * (reward - Q[state,action])
    return Q
end

function expected_update_q_s(Q_s::Array{Float32,2}, policy_s::Array{Float32,2}, policy_r::Array{Float32,2})
    # expected Q update of sender
    @fastmath for t in 1:n_states, m in 1:n_messages
        Q_s_ = Q_s[t,m]
        cum_sum = 0.0f0
        for a in 1:n_actions
            cum_sum += policy_r[m,a] * reward_matrix_s[a,t]
        end
        cum_sum -= Q_s_
        Q_s[t,m] += alpha_s * p_t[t] * policy_s[t,m] * cum_sum
    end
    return Q_s
end

function expected_update_q_r(Q_r::Array{Float32,2}, policy_s::Array{Float32,2}, policy_r::Array{Float32,2})
    # expected Q update of receiver
    @fastmath for m in 1:n_messages, a in 1:n_actions
        Q_r_ = Q_r[m,a]
        cum_sum = 0.0f0
        for t in 1:n_states
            cum_sum += p_t[t] * policy_s[t,m] * (reward_matrix_r[a,t] - Q_r_)
        end
        Q_r[m,a] += alpha_r * policy_r[m,a] * cum_sum
    end
    return Q_r
end

function get_action(policy::Array{Float32,2}, Q::Array{Float32,2}, expl::Float32, state::Int64, rng::MersenneTwister)
    # update policy and sample action from it
    policy = get_policy(Q, expl, policy = policy)
    return sample_(rng, view(policy,state,:))
end

function get_softmax_policy(Q::Array{Float32,2}, temp::Float32; policy::Array{Float32,2} = similar(Q))
    # get action according to softmax distribution and update policy by reference
    # ∀c∈R softmax_i(x+c) = exp(x_i+c)/sum_i{exp(x_i+c)} = exp(x_i)/sum_i{exp(x_i)} = softmax_i(x)
    # exp.(x - max(x)) ensures softmax is numerically stable
    # warning: might result in NaN if temp gets extremely small
    n_states, n_actions = size(policy)
    @fastmath for state in 1:n_states
        cum_sum = 0.0f0
        max_val = maximum_(view(Q,state,:))
        @fastmath for action in 1:n_actions
            policy[state, action] = exp_((Q[state,action] - max_val) / temp)
            cum_sum += policy[state, action]
        end
        @fastmath for action in 1:n_actions
            policy[state, action] /= cum_sum
        end   
    end 
    return policy
end

function get_epsgreedy_policy(Q::Array{Float32,2}, epsilon::Float32; policy::Array{Float32,2} = similar(Q), tol = 1f-6)
    # get action according to eps-greedy (off-)policy
    # define A* = argmax_a Q(a,s) for given s in S
    # a ∈ A* with p = 1-ϵ/|A*| + ϵ/|A|  (|A*| of them)
    # a ∉ A* with p = ϵ / |A|           (|A|-|A*| of them)
    n_states, n_actions = size(policy)
    @fastmath for state in 1:n_states
        max_val = maximum_(view(Q,state,:))
        n_max = 0
        @fastmath for action in 1:n_actions
            abs(Q[state,action] - max_val) <= tol && (n_max += 1)
        end
        @fastmath for action in 1:n_actions
            policy[state, action] = epsilon / n_actions
            if abs(Q[state,action] - max_val) <= tol
                policy[state, action] += (1.0f0 - epsilon) / n_max
            end
        end
    end
    return policy
end

# reward of the agents

function reward(a::Int, t::Int, b::Float32, loss_type::String)
    if loss_type == "quadratic"
        return -abs2(A[a] - T[t] - b)
    elseif loss_type == "absolute"
        return -abs(A[a] - T[t] - b)
    elseif loss_type == "fourth"
        return -(A[a] - T[t] - b)^4
    elseif loss_type == "power32"
        return -abs(A[a] - T[t] - b)^1.5f0
    else
        error("Invalid loss type specified")
    end
end

function gen_reward_matrix()
    reward_matrix_s = Array{Float32,2}(undef, n_actions, n_states)
    reward_matrix_r = Array{Float32,2}(undef, n_actions, n_states)
    for t in 1:n_states, a in 1:n_actions
        reward_matrix_s[a,t] = reward(a,t,bias,loss_type)
        reward_matrix_r[a,t] = reward(a,t,0.0f0,loss_type)
    end
    return reward_matrix_s, reward_matrix_r
end

# communication channel
#=
function get_signal(m::Int64, rng::MersenneTwister)
    # get signal via noisy channel (TODO: transition probability, or use sample_())
    if noise == 0.0 || rand(rng) > noise
        # message is transmitted correctly with probability 1-noise
        return m
    else
        # message is transmitted incorrectly with probability noise
        m_ = rand(rng, 1:n_messages - 1)
        return m_ >= m ? m_ + 1 : m_
    end
end
=#

# prior distribution

function gen_distribution()
    # prior distribution over states of the world
    if dist_type == "uniform"
        p_t = ones(Float32, n_states) / n_states
    elseif dist_type == "increasing"
        p_t = Float32.((1:n_states))
        p_t ./= sum(p_t)
    elseif dist_type == "decreasing"
        p_t = Float32.((n_states:-1:1))
        p_t ./= sum(p_t)
    elseif dist_type == "vshaped"
        p_t = [abs(t - (n_states+1)/2) .+ 1.0 for t in 1:n_states]
        p_t ./= sum(p_t)
    elseif dist_type == "binomial"
        p = 0.5f0
        p_t::Array{Float32} = binomial.(n_states-1,0:n_states-1) .* (p).^(0:n_states-1) .* (1-p).^(n_states-1:-1:0)
    end
    return p_t
end

# generic functions

function norm_(A::Array{Float32,2})
    # fast l2 norm(), related to discussion at https://discourse.julialang.org/t/faster-isapprox/101202/8
    norm_A = 0.0f0
    @fastmath for i in eachindex(A)
        norm_A += abs2(A[i])
    end
    return sqrt(norm_A)
end

function is_approx(A::Array{Float32,2}, A_::Array{Float32,2}; tol::Float32 = rtol)
    # fast isapprox(), discussion at https://discourse.julialang.org/t/faster-isapprox/101202/8
    norm_A, norm_A_, norm_diff = 0.0f0, 0.0f0, 0.0f0
    @fastmath for i in eachindex(A)
        a, a_ = A[i], A_[i]
        norm_A += abs2(a)
        norm_A_ += abs2(a_)
        norm_diff += abs2(a - a_)
    end
    return norm_diff < abs2(tol) * max(norm_A, norm_A_)
end

function argmax_(A::AbstractArray{Float32,1}; idxs = Array{Int64,1}(undef,length(A)), tol = 0.0f0)
    # fast argmax(), discussion at https://discourse.julialang.org/t/how-to-efficiently-find-the-set-of-maxima-of-an-array/73423/5
    max_val = -Inf32
    n = 0
    @fastmath for i in eachindex(A)
        a = A[i]
        a < max_val - tol && continue
        if a > max_val + tol
            max_val = a
            n = 1
            idxs[n] = i
        else
            idxs[n+=1] = i
        end
    end
    return view(idxs,1:n)
end

function maximum_(A::AbstractArray{Float32,1})
    # fast maximum(), related to discussion at https://discourse.julialang.org/t/how-to-efficiently-find-the-set-of-maxima-of-an-array/73423/5  
    max_val = -Inf32
    @fastmath for i in eachindex(A)
        a = A[i]
        a < max_val && continue
        if a > max_val
            max_val = a
        end
    end
    return max_val
end

function exp_(x::Float32)
    # fast exponential
    return @inline Base.Math.exp_fast(x)
end

function sample_(rng::AbstractRNG, wv::AbstractArray{Float32,1})
    # fast weighted sampling, same as in StatsBase.jl w/out probability weights
    # weights wv need to sum to 1.0 (no checks in place)
    t = rand(rng)
    n = length(wv)
    i = 1
    cw = wv[1]
    @fastmath while cw < t && i < n
        cw += wv[i+=1]
    end
    return i
end
