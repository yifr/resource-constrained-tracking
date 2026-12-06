#=
Motion-structure perception as sparse covariance decomposition (Yang et al. 2021 data).

Evidence. In each trial the observer sees the three dots' angular velocities v_t (from
frame differences of the dot angles). Their second-moment matrix S = (1/T) sum_t v_t v_t'
is normalized so its mean diagonal is 1.

Model. Candidate motion sources are membership vectors b_k in {0,1}^3:
    k = 1      global   (1,1,1)
    k = 2,3,4  pairs    (1,1,0), (0,1,1), (1,0,1)
    k = 5,6,7  single   (1,0,0), (0,1,0), (0,0,1)
In the generative model the velocity covariance is exactly sum_k w_k b_k b_k' with
w_k >= 0 (w_k = variance contributed by source k). The observer explains S with as few
SHARED sources (k = 1..4) as possible:

    min_{w, z}  || S - sum_k w_k b_k b_k' ||_F^2  +  lambda * sum_{k shared} z_k
    s.t.        0 <= w_k <= M z_k            (k shared; big-M link)
                z_2 + z_3 + z_4 <= 1          (nested groups: two pairs of 3 dots overlap)
                z binary,  w_k >= 0           (k single, always available)

Read-out: no shared source -> I, global only -> G, one pair -> C, global + pair -> H.

Because there are only 8 feasible supports, the MIQP optimum for ANY lambda is
    argmin_support  F(support) + lambda * |support|,
where F(support) is the least-squares fit with that support (a small convex QP).
So we solve the 8 QPs once per trial ("cost table") and sweep lambda for free, then
check the full MIQP against the table at the fitted lambda.

Choice model. Humans are not deterministic (65% agreement on repeated scenes), so
choices are a softmax over the four structure classes:
    P(class) ∝ exp( -(F_class + lambda * n_class) / temp ),   F_class = min over its supports.
Two free parameters (lambda, temp), fit by maximum likelihood on Exp 1 only.
Exp 2 (C vs H, 2AFC) is then predicted with NO refitting.

Solver: Gurobi, licensed by Optimization-Methods/gurobi.lic (as in the homeworks).

Usage:
    julia --project=. scripts/structure_model.jl [velocity|innovation] [gls|ls]   (defaults: velocity gls)
Writes output/model/<evidence>_<discrepancy>/{exp1,exp2}_costs.json, fit.json, predictions.json.
=#

using JuMP, Gurobi, JSON3, LinearAlgebra, Statistics, Printf

const ROOT = normpath(joinpath(@__DIR__, ".."))
const GRB_ENV = Ref{Gurobi.Env}()
ENV["GRB_LICENSE_FILE"] = normpath(joinpath(ROOT, "..", "..", "gurobi.lic"))

function new_model()
    m = direct_model(Gurobi.Optimizer(GRB_ENV[]))
    set_silent(m)
    return m
end

const B = Float64[1 1 0 1 1 0 0;
                  1 1 1 0 0 1 0;
                  1 0 1 1 0 0 1]
const BB = [B[:, k] * B[:, k]' for k in 1:7]
const SHARED = 1:4
const CLASSES = ["I", "G", "C", "H"]
const NSHARED = Dict("I" => 0, "G" => 1, "C" => 1, "H" => 2)
# the 8 feasible supports of shared sources, with their class
const SUPPORTS = [(Int[], "I"), ([1], "G"),
                  ([2], "C"), ([3], "C"), ([4], "C"),
                  ([1, 2], "H"), ([1, 3], "H"), ([1, 4], "H")]
const BIG_M = 10.0

const TAU = 1.5   # velocity time constant of the stimuli (s): tau_omega = 2 / volatility_factor

"""
Normalized 3x3 evidence matrix for one trial (mean diagonal = 1).
  :velocity    second moment of the angular velocities v_t. Velocities change slowly
               (time constant TAU = 1.5 s), so 4 s is only a few independent samples.
  :innovation  second moment of the random forces e_t = v_{t+1} - (1 - dt/TAU) v_t,
               which have the same covariance structure (L L' dt) but are nearly
               independent from frame to frame: ~200 samples per trial.
"""
function evidence(trial, mode::Symbol)
    X = evidence_rows(trial, mode)
    S = X' * X / size(X, 1)
    return S ./ mean(diag(S))
end

"The per-frame rows (velocities or innovations) whose second moment is the evidence."
function evidence_rows(trial, mode::Symbol)
    t = Float64.(trial[:t])
    phi = reduce(vcat, (Float64.(r)' for r in trial[:phi]))
    dt = diff(t)
    v = diff(phi; dims = 1) ./ dt
    X = mode == :velocity ? v :
        mode == :innovation ? v[2:end, :] .- (1 .- dt[2:end] ./ TAU) .* v[1:end-1, :] :
        error("unknown evidence mode $mode")
    return X
end

"""
Residual of the fit, as a matrix whose squared Frobenius norm is the cost.
  :ls   plain least squares,         S - Sigma(w)
  :gls  generalized least squares,   S^(-1/2) (S - Sigma(w)) S^(-1/2)
        (Browne 1974). Weighting by the data's own inverse covariance makes a mismatch
        count by how detectable it is given the data, and is asymptotically equivalent
        to the Gaussian likelihood. Still a convex quadratic in w.
"""
function residual(S, w, disc::Symbol)
    Sig = sum(w[k] .* BB[k] for k in 1:7)
    disc == :ls && return S .- Sig
    W = Symmetric(S)^(-1 / 2)
    return Matrix(W) * (S .- Sig) * Matrix(W)
end

"Least-squares fits for all 8 supports. Returns a Dict class => best cost within class."
cost_table(S, disc) = Dict(c => v.cost for (c, v) in fit_table(S, disc))

"Per class: the best least-squares cost and the source strengths w that achieve it."
function fit_table(S, disc)
    m = new_model()
    @variable(m, w[1:7] >= 0)
    R = residual(S, w, disc)
    @objective(m, Min, sum(R[i, j]^2 for i in 1:3, j in 1:3))
    best = Dict(c => (cost = Inf, w = zeros(7)) for c in CLASSES)
    for (supp, cls) in SUPPORTS
        for k in SHARED
            k in supp ? set_upper_bound(w[k], BIG_M) : set_upper_bound(w[k], 0.0)
        end
        optimize!(m)
        @assert termination_status(m) == MOI.OPTIMAL
        objective_value(m) < best[cls].cost && (best[cls] = (cost = objective_value(m), w = value.(w)))
    end
    return best
end

"The full mixed-integer QP at price lambda. Returns the chosen class."
function solve_miqp(S, lambda, disc)
    m = new_model()
    @variable(m, w[1:7] >= 0)
    @variable(m, z[SHARED], Bin)
    @constraint(m, [k in SHARED], w[k] <= BIG_M * z[k])
    @constraint(m, z[2] + z[3] + z[4] <= 1)
    R = residual(S, w, disc)
    @objective(m, Min, sum(R[i, j]^2 for i in 1:3, j in 1:3) + lambda * sum(z))
    optimize!(m)
    @assert termination_status(m) == MOI.OPTIMAL
    zg, zp = value(z[1]) > 0.5, any(value(z[k]) > 0.5 for k in 2:4)
    return zg && zp ? "H" : zp ? "C" : zg ? "G" : "I"
end

"Trials x classes matrix of best least-squares costs, columns in the order of `classes`."
cost_matrix(costs, classes) = [c[k] for c in costs, k in classes]

"Choice probabilities, trials x classes."
function choice_probs(F::AbstractMatrix, lambda, temp, classes)
    U = -(F .+ lambda .* [NSHARED[c] for c in classes]') ./ temp
    U .-= maximum(U; dims = 2)
    P = exp.(U)
    return P ./ sum(P; dims = 2)
end

"Log-likelihood of observed choices (column indices into `classes`)."
function loglik(F, choice_idx, lambda, temp, classes)
    P = choice_probs(F, lambda, temp, classes)
    return sum(log(max(P[i, choice_idx[i]], 1e-12)) for i in eachindex(choice_idx))
end

function main(args = ARGS)
    mode = Symbol(length(args) >= 1 ? args[1] : "velocity")
    disc = Symbol(length(args) >= 2 ? args[2] : "gls")
    OUT = joinpath(ROOT, "output", "model", "$(mode)_$(disc)")
    println("evidence: ", mode, ", discrepancy: ", disc)
    GRB_ENV[] = Gurobi.Env(output_flag = 0)
    mkpath(OUT)
    exp1 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp1.json"), String)))
    exp2 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp2.json"), String)))

    t0 = time()
    S1 = [evidence(r, mode) for r in exp1]
    S2 = [evidence(r, mode) for r in exp2]
    C1 = [cost_table(S, disc) for S in S1]
    C2 = [cost_table(S, disc) for S in S2]
    @printf("cost tables: %d + %d trials x 8 QPs in %.1f s\n", length(C1), length(C2), time() - t0)

    F1 = cost_matrix(C1, CLASSES)
    ch1 = [findfirst(==(r[:choice]), CLASSES) for r in exp1]

    # ---- fit (lambda, temp) by maximum likelihood on Exp 1 human choices
    lambdas = vcat(0.0:0.01:1.0, 1.05:0.05:10.0)
    temps = exp.(range(log(0.01), log(50.0); length = 100))
    best = (ll = -Inf, lambda = NaN, temp = NaN)
    for l in lambdas, T in temps
        ll = loglik(F1, ch1, l, T, CLASSES)
        ll > best.ll && (best = (ll = ll, lambda = l, temp = T))
    end
    chance = length(exp1) * log(1 / 4)
    @printf("best fit: lambda = %.3f, temp = %.4f, loglik = %.1f (chance %.1f)\n",
            best.lambda, best.temp, best.ll, chance)
    # same temperature but no price on groups, to show what lambda buys
    best0 = maximum(T -> (loglik(F1, ch1, 0.0, T, CLASSES), T), temps)
    @printf("lambda = 0 (best temp %.4f): loglik = %.1f\n", best0[2], best0[1])

    # ---- check: the full MIQP agrees with the cost table at the fitted lambda
    agree = count(i -> solve_miqp(S1[i], best.lambda, disc) ==
                       CLASSES[argmin([C1[i][c] + best.lambda * NSHARED[c] for c in CLASSES])],
                  eachindex(S1))
    @printf("MIQP vs cost-table argmin at fitted lambda: %d / %d trials agree\n", agree, length(S1))

    open(joinpath(OUT, "exp1_costs.json"), "w") do f
        JSON3.write(f, [(truth = r[:ground_truth], choice = r[:choice], pid = r[:pid], cost = c)
                        for (r, c) in zip(exp1, C1)])
    end
    open(joinpath(OUT, "exp2_costs.json"), "w") do f
        JSON3.write(f, [(truth = r[:ground_truth], choice = r[:choice], pid = r[:pid], cost = c)
                        for (r, c) in zip(exp2, C2)])
    end
    # ---- predictions: Exp 1 confusion (fit) and Exp 2 P(H) (transfer, no refitting)
    P1 = choice_probs(F1, best.lambda, best.temp, CLASSES)
    truth1 = [r[:ground_truth] for r in exp1]
    conf = [mean(P1[truth1 .== s, k]) for s in CLASSES, k in eachindex(CLASSES)]
    F2 = cost_matrix(C2, ["C", "H"])
    P2 = choice_probs(F2, best.lambda, best.temp, ["C", "H"])[:, 2]
    truth2 = [r[:ground_truth] for r in exp2]
    morphs = sort(unique(truth2))
    pH = [mean(P2[truth2 .== m]) for m in morphs]
    println("model P(choice | truth), rows I,G,C,H:")
    foreach(i -> println("  ", CLASSES[i], "  ", join((@sprintf("%.2f", x) for x in conf[i, :]), "  ")), 1:4)
    println("model Exp 2 P(H) by morph ", morphs, ": ", join((@sprintf("%.2f", x) for x in pH), " "))
    ch2 = [r[:choice] == "H" ? 2 : 1 for r in exp2]
    @printf("Exp 2 transfer loglik: %.1f (chance %.1f)\n",
            loglik(F2, ch2, best.lambda, best.temp, ["C", "H"]), length(exp2) * log(0.5))

    open(joinpath(OUT, "predictions.json"), "w") do f
        JSON3.write(f, (classes = CLASSES, exp1_confusion = [conf[i, :] for i in 1:4],
                        morph = parse.(Float64, morphs), exp2_pH = pH,
                        exp1_trial_probs = [P1[i, :] for i in axes(P1, 1)],
                        exp2_trial_pH = P2))
    end
    open(joinpath(OUT, "fit.json"), "w") do f
        JSON3.write(f, (lambda = best.lambda, temp = best.temp, loglik = best.ll,
                        loglik_chance = chance, loglik_lambda0 = best0[1], temp_lambda0 = best0[2],
                        miqp_agree = agree, n = length(S1)))
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
