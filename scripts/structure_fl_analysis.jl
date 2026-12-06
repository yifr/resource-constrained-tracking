#=
Analysis of the two-level facility-location model of Yang et al. (scripts/structure_fl.jl).

1. MILP check. The enumeration in structure_fl.jl is the following MILP (path formulation;
   u_ijk = dot i explained through group representative j, itself explained through
   supergroup representative k):

     min  sum_ijk (c_ij + r c_jk) u_ijk + lambda1 sum_j y_j + lambda2 sum_k w_k
     s.t. sum_jk u_ijk = 1            every dot is explained
          u_ijk <= z_jk               only along an open group -> supergroup link
          sum_k z_jk = y_j            every open group sits in exactly one supergroup
          z_jk <= w_k,  w_k <= y_k    supergroup representatives are open group representatives
          z_kk >= w_k                 ... and sit in their own supergroup
          u, z >= 0;  y, w binary

   Solve it with Gurobi on every Exp 1 trial at the fitted parameters and compare with the
   enumeration (objective and reported class).

   (The fitted model uses one price lambda = lambda1 = lambda2 for groups at either level.)

2. Likelihood surface: Exp 1 log-likelihood over (lambda, r), best temperature per cell.

3. Price map: for the average mismatch matrix of each true structure, which class is
   optimal at each (lambda, r).

4. Robustness vs behavior: for each trial, the interval of prices (r fixed) over which the
   model's percept at the fitted price stays optimal (sensitivity analysis). Does its width
   predict the participant's confidence and response time?

Usage: julia --project=. scripts/structure_fl_analysis.jl
Writes output/analysis/yang_{milp,surface,pricemap,robustness}.json.
=#

include(joinpath(@__DIR__, "structure_fl.jl"))
using JuMP, Gurobi

ENV["GRB_LICENSE_FILE"] = normpath(joinpath(ROOT, "..", "..", "gurobi.lic"))

function two_level_milp(env, c, l1, l2, r)
    n = size(c, 1)
    m = direct_model(Gurobi.Optimizer(env))
    set_silent(m)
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
    @objective(m, Min, sum((c[i, j] + r * c[j, k]) * u[i, j, k] for i in 1:n, j in 1:n, k in 1:n) +
                       l1 * sum(y) + l2 * sum(w))
    optimize!(m)
    n1, n2 = round(Int, sum(value.(y))), round(Int, sum(value.(w)))
    cls = n2 == 3 ? "I" : n2 == 2 ? "C" : n1 == 2 ? "H" : "G"
    return objective_value(m), cls
end

function main_analysis()
    OUTA = joinpath(ROOT, "output", "analysis")
    mkpath(OUTA)
    fit = JSON3.read(read(joinpath(ROOT, "output", "model", "facility", "fit.json"), String))
    exp1 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp1.json"), String)))
    cs = [mismatch(evidence(r, :innovation)) for r in exp1]
    cf = configurations.(cs)
    ch = [findfirst(==(r[:choice]), CLASSES) for r in exp1]
    truth = [r[:ground_truth] for r in exp1]

    # 1. MILP vs enumeration
    env = redirect_stdout(devnull) do
        Gurobi.Env(output_flag = 0)
    end
    agree_obj, agree_cls = 0, 0
    for (c, cfg) in zip(cs, cf)
        v, cls = two_level_milp(env, c, fit.lambda, fit.lambda, fit.r)
        costs = [x.A + fit.r * x.B + fit.lambda * (x.n1 + x.n2) for x in cfg]
        agree_obj += isapprox(v, minimum(costs); atol = 1e-6)
        agree_cls += cls == cfg[argmin(costs)].cls
    end
    @printf("MILP vs enumeration on %d trials: objective agrees %d, class agrees %d\n",
            length(cs), agree_obj, agree_cls)
    open(joinpath(OUTA, "yang_milp.json"), "w") do f
        JSON3.write(f, (n = length(cs), objective_agree = agree_obj, class_agree = agree_cls))
    end

    # 2. likelihood surface over (lambda, r)
    L = collect(0.0:0.025:1.5)
    R = collect(0.05:0.05:1.0)
    temps = exp.(range(log(0.005), log(5.0); length = 60))
    LL = zeros(length(L), length(R))
    for (b, l) in enumerate(L), (a, r) in enumerate(R)
        F = class_costs(cf, l, l, r, CLASSES)
        LL[b, a] = maximum(ll(softmax_rows(F, T), ch) for T in temps)
    end
    @printf("surface: max loglik %.1f\n", maximum(LL))
    open(joinpath(OUTA, "yang_surface.json"), "w") do f
        JSON3.write(f, (lambda = L, r = R, chance = length(exp1) * log(1 / 4),
                        loglik = [LL[b, :] for b in eachindex(L)], fit = fit))
    end

    # 3. price map over (lambda, r) for the average trial of each structure
    GL = collect(0.0:0.01:1.5)
    GR = collect(0.02:0.01:1.0)
    maps = Dict{String,Any}()
    for s in CLASSES
        cbar = mean(cs[truth .== s])
        cfg = configurations(cbar)
        maps[s] = [[cfg[argmin([x.A + r * x.B + l * (x.n1 + x.n2) for x in cfg])].cls for r in GR] for l in GL]
        @printf("mean mismatch, %s: c12 %.2f  c13 %.2f  c23 %.2f\n", s, cbar[1, 2], cbar[1, 3], cbar[2, 3])
    end
    open(joinpath(OUTA, "yang_pricemap.json"), "w") do f
        JSON3.write(f, (lambda = GL, r = GR, fit = fit, classes = CLASSES, maps = maps))
    end

    # 4. price interval of each trial's percept vs confidence and RT
    grid = collect(0.0:0.005:3.0)
    k0 = argmin(abs.(grid .- fit.lambda))
    rob = map(eachindex(cf)) do t
        best = [cf[t][argmin([x.A + fit.r * x.B + l * (x.n1 + x.n2) for x in cf[t]])].cls for l in grid]
        c0 = best[k0]
        lo = k0; while lo > 1 && best[lo-1] == c0; lo -= 1; end
        hi = k0; while hi < length(grid) && best[hi+1] == c0; hi += 1; end
        (model = c0, lo = grid[lo], hi = grid[hi], width = grid[hi] - grid[lo],
         choice = exp1[t][:choice], conf = exp1[t][:confidence], rt = exp1[t][:rt], pid = exp1[t][:pid],
         truth = truth[t])
    end
    open(joinpath(OUTA, "yang_robustness.json"), "w") do f
        JSON3.write(f, (lambda = fit.lambda, r = fit.r, grid_max = grid[end], trials = rob))
    end
    println("robustness: done")
end

abspath(PROGRAM_FILE) == (@__FILE__) && main_analysis()
