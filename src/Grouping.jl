#=
The grouping model shared by every experiment. Experiments differ only in how they build the
mismatch matrix C (experiments/*.jl); the optimization and the read-out are the same.

One level (facility location), with a price per group or a cap on the number of groups:

    min  sum_ij c_ij x_ij + lambda sum_j y_j            (or: sum_j y_j <= K)
    s.t. sum_j x_ij = 1      for all i                  (every item is explained)
         x_ij <= y_j         for all i, j               (only by an open representative)
         y binary, x >= 0

Two levels: items are explained through a group, and groups through a supergroup, with
second-level mismatch discounted by r (see two_level).

Read-out: interpretation s is chosen with probability proportional to exp(-F_s / temp).
=#
module Grouping

using JuMP, Gurobi

export facility, groups_of, two_level, two_level_solutions, minimax, softmax_rows, loglik

const ROOT = normpath(joinpath(@__DIR__, ".."))
const GRB = Ref{Gurobi.Env}()

"One silent Gurobi environment per session (license at Optimization-Methods/gurobi.lic)."
function gurobi_env()
    if !isassigned(GRB)
        ENV["GRB_LICENSE_FILE"] = normpath(joinpath(ROOT, "..", "..", "gurobi.lic"))
        GRB[] = redirect_stdout(() -> Gurobi.Env(output_flag = 0), devnull)
    end
    return GRB[]
end

function gurobi_model()
    m = direct_model(Gurobi.Optimizer(gurobi_env()))
    set_silent(m)
    return m
end

"""
    facility(C; lambda) or facility(C; K)

Facility location on the mismatch matrix C, with a price `lambda` per group or at most `K`
groups. Options: `relax = true` solves the LP relaxation (y in [0, 1]); `weak = true` uses the
aggregated linking constraints sum_i x_ij <= N y_j instead of x_ij <= y_j.

Returns `reps` (open representatives), `group` (each item's representative), `mismatch`,
`cost` (optimal objective), `integral` (is y integral), `alpha` (duals of the assignment
constraints, strong LP relaxation only), `nodes` (branch-and-bound nodes) and `time` (s).
"""
function facility(C::AbstractMatrix; lambda = nothing, K = nothing, relax = false, weak = false)
    N = size(C, 1)
    m = gurobi_model()
    relax ? @variable(m, 0 <= y[1:N] <= 1) : @variable(m, y[1:N], Bin)
    @variable(m, x[1:N, 1:N] >= 0)
    @constraint(m, explain[i in 1:N], sum(x[i, :]) == 1)
    if weak
        @constraint(m, [j in 1:N], sum(x[:, j]) <= N * y[j])
    else
        @constraint(m, [i in 1:N, j in 1:N], x[i, j] <= y[j])
    end
    mismatch = @expression(m, sum(C[i, j] * x[i, j] for i in 1:N, j in 1:N))
    if lambda !== nothing
        @objective(m, Min, mismatch + lambda * sum(y))
    else
        @constraint(m, sum(y) <= K)
        @objective(m, Min, mismatch)
    end
    optimize!(m)
    @assert termination_status(m) == MOI.OPTIMAL termination_status(m)
    yv = value.(y)
    reps = findall(>(0.5), yv)
    group = isempty(reps) ? zeros(Int, N) : [reps[argmin(C[i, reps])] for i in 1:N]
    return (reps = reps, group = group, mismatch = value(mismatch), cost = objective_value(m),
            integral = all(v -> v < 1e-6 || v > 1 - 1e-6, yv),
            alpha = relax && !weak ? dual.(explain) : nothing,
            nodes = relax ? 0 : MOI.get(m, MOI.NodeCount()), time = solve_time(m))
end

"Groups (lists of item ids) and each item's group index, from a facility solution."
function groups_of(sol)
    groups = [findall(==(r), sol.group) for r in sol.reps]
    return groups, [findfirst(==(g), sol.reps) for g in sol.group]
end

"""
    two_level(C, lambda, r; lambda2 = lambda) -> (cost, n1, n2)

Two-level facility location (path formulation). u_ijk = 1 if item i is explained through
group representative j, itself explained through supergroup representative k:

    min  sum_ijk (c_ij + r c_jk) u_ijk + lambda sum_j y_j + lambda2 sum_k w_k
    s.t. sum_jk u_ijk = 1        every item is explained
         u_ijk <= z_jk           only along an open group -> supergroup link
         sum_k z_jk = y_j        every open group sits in exactly one supergroup
         z_jk <= w_k <= y_k      supergroup representatives are open group representatives
         z_kk >= w_k             ... and sit in their own supergroup
         u, z >= 0;  y, w binary

Returns the optimal cost and the numbers of groups n1 and supergroups n2.
"""
function two_level(C::AbstractMatrix, lambda, r; lambda2 = lambda)
    n = size(C, 1)
    m = gurobi_model()
    @variable(m, y[1:n], Bin)
    @variable(m, w[1:n], Bin)
    @variable(m, z[1:n, 1:n] >= 0)
    @variable(m, u[1:n, 1:n, 1:n] >= 0)
    @constraint(m, [i in 1:n], sum(u[i, :, :]) == 1)
    @constraint(m, [i in 1:n, j in 1:n, k in 1:n], u[i, j, k] <= z[j, k])
    @constraint(m, [j in 1:n], sum(z[j, :]) == y[j])
    @constraint(m, [j in 1:n, k in 1:n], z[j, k] <= w[k])
    @constraint(m, [k in 1:n], w[k] <= y[k])
    @constraint(m, [k in 1:n], z[k, k] >= w[k])
    @objective(m, Min, sum((C[i, j] + r * C[j, k]) * u[i, j, k] for i in 1:n, j in 1:n, k in 1:n) +
                       lambda * sum(y) + lambda2 * sum(w))
    optimize!(m)
    return (cost = objective_value(m), n1 = round(Int, sum(value.(y))), n2 = round(Int, sum(value.(w))))
end

const PARTS3 = [[[1, 2, 3]], [[1, 2], [3]], [[2, 3], [1]], [[1, 3], [2]], [[1], [2], [3]]]
partitions(n) = n == 1 ? [[[1]]] : n == 2 ? [[[1, 2]], [[1], [2]]] : PARTS3

"""
    two_level_solutions(C) for three items

Every solution of the two-level problem, as (A, B, n1, n2): its cost is A + r B + lambda n1 +
lambda2 n2, where A is first-level and B second-level mismatch. Minimizing over this list
solves two_level exactly for any prices.
"""
function two_level_solutions(C::AbstractMatrix)
    @assert size(C, 1) == 3 "enumeration is written for three items"
    out = NamedTuple{(:A, :B, :n1, :n2),Tuple{Float64,Float64,Int,Int}}[]
    for P in PARTS3, reps in Iterators.product((g for g in P)...)
        A = sum(C[i, reps[k]] for (k, g) in enumerate(P) for i in g)
        for Q in partitions(length(P)), sreps in Iterators.product(([reps[k] for k in q] for q in Q)...)
            B = sum(length(P[k]) * C[reps[k], sreps[s]] for (s, q) in enumerate(Q) for k in q)
            push!(out, (A = A, B = B, n1 = length(P), n2 = length(Q)))
        end
    end
    return out
end

"""
    minimax(H)

Largest-hop distance: for every pair, the smallest possible largest hop along any route
through the other items, given hop costs H. Floyd-Warshall with max in place of +.
"""
function minimax(H::AbstractMatrix)
    G = float.(H)
    N = size(G, 1)
    for k in 1:N, i in 1:N, j in 1:N
        G[i, j] = min(G[i, j], max(G[i, k], G[k, j]))
    end
    return G
end

"Choice probabilities from costs (rows = trials, columns = interpretations)."
function softmax_rows(F::AbstractMatrix, temp)
    U = -F ./ temp
    U .-= maximum(U; dims = 2)
    P = exp.(U)
    return P ./ sum(P; dims = 2)
end

"Log-likelihood of observed choices (column indices into P)."
loglik(P, choice) = sum(log(max(P[i, choice[i]], 1e-12)) for i in eachindex(choice))

end
