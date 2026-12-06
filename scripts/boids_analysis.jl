#=
Optimization analysis of the Boids facility-location observer (scripts/boids_observer.jl),
on the stored runs in output/boids/.

1. Formulations. For every window of a sample of runs, at several prices lambda, solve
     - the MILP with the strong linking constraints  x_ij <= y_j          (N^2 rows)
     - the MILP with the weak (aggregated) ones      sum_i x_ij <= N y_j  (N rows)
     - the LP relaxations of both (y in [0, 1]).
   Record objective values, whether the LP solution is already integral, and solve times.

2. Duals. The strong LP's dual is
       max  sum_i alpha_i   s.t.  sum_i max(0, alpha_i - c_ij) <= lambda   for every j.
   alpha_i (the multiplier on "bird i is explained") is what bird i costs to explain.
   For one run, store alpha per bird per window (when the LP is integral, these are
   valid prices for the integer solution too).

3. Parametric analysis in lambda. For two runs, solve the priced MILP on a grid of
   lambdas in every window: the optimal number of groups K*(t, lambda).

Usage: julia --project=. scripts/boids_analysis.jl [duals]
Writes output/analysis/boids_{formulations,duals,duals_startle,phase}.json.
=#

include(joinpath(@__DIR__, "boids_observer.jl"))
using Statistics

const OUTA = joinpath(ROOT, "output", "analysis")

"Frames x birds x 2 positions from a stored run (JSON3 writes each N x 2 frame column-major)."
function positions(d)
    N = length(d.label)
    P = zeros(length(d.P), N, 2)
    for (f, fr) in enumerate(d.P)
        P[f, :, 1] = fr[1:N]
        P[f, :, 2] = fr[N+1:2N]
    end
    return P
end

window_frames(d) = [round(Int, w.t / d.dt) + 1 for w in d.windows]

function solve_fl(C, lambda; weak = false, relax = false)
    N = size(C, 1)
    m = grb()
    if relax
        @variable(m, 0 <= y[1:N] <= 1)
    else
        @variable(m, y[1:N], Bin)
    end
    @variable(m, x[1:N, 1:N] >= 0)
    @constraint(m, serve[i in 1:N], sum(x[i, :]) == 1)
    if weak
        @constraint(m, [j in 1:N], sum(x[:, j]) <= N * y[j])
    else
        @constraint(m, [i in 1:N, j in 1:N], x[i, j] <= y[j])
    end
    @objective(m, Min, sum(C[i, j] * x[i, j] for i in 1:N, j in 1:N) + lambda * sum(y))
    optimize!(m)
    yv = value.(y)
    alpha = relax && !weak ? dual.(serve) : nothing
    return (obj = objective_value(m), integral = all(v -> v < 1e-6 || v > 1 - 1e-6, yv),
            K = count(>(0.5), yv), t = solve_time(m), nodes = relax ? 0 : MOI.get(m, MOI.NodeCount()),
            alpha = alpha)
end

function formulations(files, lambdas)
    rows = []
    for file in files
        d = JSON3.read(read(file, String))
        P = positions(d)
        for f in window_frames(d), lam in lambdas
            C = cost_matrix(P, d.dt, f; sig_p = d.sig_p, sig_v = d.sig_v)
            ms = solve_fl(C, lam)
            mw = solve_fl(C, lam; weak = true)
            ls = solve_fl(C, lam; relax = true)
            lw = solve_fl(C, lam; weak = true, relax = true)
            push!(rows, (run = basename(file), lambda = lam, opt = ms.obj, K = ms.K,
                         lp_strong = ls.obj, lp_weak = lw.obj, strong_integral = ls.integral,
                         t_milp_strong = ms.t, t_milp_weak = mw.t, nodes_strong = ms.nodes,
                         nodes_weak = mw.nodes, milp_agree = isapprox(ms.obj, mw.obj; rtol = 1e-6)))
        end
    end
    return rows
end

function duals(file, lam)
    d = JSON3.read(read(file, String))
    P = positions(d)
    map(window_frames(d)) do f
        C = cost_matrix(P, d.dt, f; sig_p = d.sig_p, sig_v = d.sig_v)
        lp = solve_fl(C, lam; relax = true)
        sol = facility(C; lambda = lam)
        groups, lab = groups_of(sol)
        (t = (f - 1) * d.dt, alpha = lp.alpha, integral = lp.integral, lp = lp.obj,
         milp = sol.mismatch + lam * length(sol.reps), finest = lab)
    end
end

function phase(file, lambdas)
    d = JSON3.read(read(file, String))
    P = positions(d)
    K = map(window_frames(d)) do f
        C = cost_matrix(P, d.dt, f; sig_p = d.sig_p, sig_v = d.sig_v)
        [facility(C; lambda = lam).reps |> length for lam in lambdas]
    end
    return (run = basename(file), t = [w.t for w in d.windows], t_event = d.t_event,
            lambdas = lambdas, K = K, sizes = d.sizes)
end

function run_duals(B)
    for (run, file) in (("predator_0.0_s2", "boids_duals.json"), ("startle_2.5_s3", "boids_duals_startle.json"))
        dv = duals(joinpath(B, run * ".json"), 8.0)
        open(joinpath(OUTA, file), "w") do f
            JSON3.write(f, (run = run, lambda = 8.0, windows = dv))
        end
        @printf("duals %s: %d windows, LP integral in %d\n", run, length(dv), count(w -> w.integral, dv))
    end
end

function main_analysis()
    redirect_stdout(devnull) do
        GRB_ENV[] = Gurobi.Env(output_flag = 0)
    end
    mkpath(OUTA)
    B = joinpath(ROOT, "output", "boids")
    all = sort(filter(endswith(".json"), readdir(B; join = true)))
    sample = all[1:4:end]
    t0 = time()
    rows = formulations(sample, [2.0, 8.0, 32.0])
    open(joinpath(OUTA, "boids_formulations.json"), "w") do f
        JSON3.write(f, rows)
    end
    n = length(rows)
    gap(r, k) = (r.opt - getfield(r, k)) / r.opt
    @printf("formulations: %d problems from %d runs (%.0f s)\n", n, length(sample), time() - t0)
    @printf("  strong LP integral: %.3f   mean gap strong %.4f  weak %.4f   MILPs agree %.3f\n",
            mean(r.strong_integral for r in rows), mean(gap(r, :lp_strong) for r in rows),
            mean(gap(r, :lp_weak) for r in rows), mean(r.milp_agree for r in rows))
    @printf("  MILP time (ms) strong %.1f  weak %.1f;  B&B nodes strong %.2f  weak %.2f\n",
            1000mean(r.t_milp_strong for r in rows), 1000mean(r.t_milp_weak for r in rows),
            mean(r.nodes_strong for r in rows), mean(r.nodes_weak for r in rows))

    run_duals(B)

    lams = exp2.(range(0, 8; length = 33))
    ph = [phase(joinpath(B, r * ".json"), lams) for r in ("predator_0.0_s2", "startle_2.5_s3")]
    open(joinpath(OUTA, "boids_phase.json"), "w") do f
        JSON3.write(f, ph)
    end
    println("phase: done (", round(time() - t0), " s total)")
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    if ARGS == ["duals"]          # only the dual prices
        redirect_stdout(() -> (GRB_ENV[] = Gurobi.Env(output_flag = 0)), devnull)
        mkpath(OUTA)
        run_duals(joinpath(ROOT, "output", "boids"))
    else
        main_analysis()
    end
end
