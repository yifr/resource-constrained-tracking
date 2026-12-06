#=
The grouping model shared by every experiment: facility location with a price per group,

    min  sum_ij c_ij x_ij + lambda sum_j y_j
    s.t. sum_j x_ij = 1   for all i        (every item is explained)
         x_ij <= y_j      for all i, j     (only by an open representative)
         y binary, x >= 0,

plus the largest-hop distance used to build costs. Experiments differ only in how they
build the cost matrix C.
=#
module Grouping

using JuMP, Gurobi

export facility, minimax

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

"""
    facility(C, lambda) -> (reps, group, cost)

Solve facility location with Gurobi. `reps` are the representatives (open groups), `group[i]`
is the representative explaining item i, and `cost` is the optimal objective.
"""
function facility(C::AbstractMatrix, lambda::Real)
    N = size(C, 1)
    m = direct_model(Gurobi.Optimizer(gurobi_env()))
    set_silent(m)
    @variable(m, y[1:N], Bin)
    @variable(m, x[1:N, 1:N] >= 0)
    @constraint(m, [i in 1:N], sum(x[i, :]) == 1)
    @constraint(m, [i in 1:N, j in 1:N], x[i, j] <= y[j])
    @objective(m, Min, sum(C[i, j] * x[i, j] for i in 1:N, j in 1:N) + lambda * sum(y))
    optimize!(m)
    @assert termination_status(m) == MOI.OPTIMAL
    reps = findall(>(0.5), value.(y))
    group = [reps[argmin(C[i, reps])] for i in 1:N]
    return (reps = reps, group = group, cost = objective_value(m))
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

end
