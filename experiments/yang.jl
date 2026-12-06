#=
Three dots on a circle (Yang, Bill, Drugowitsch & Gershman 2021): which structure do people
see, and does the two-level grouping model see the same?

Mismatch. Each dot's angular velocity decays toward zero with time constant TAU; what is left
is its innovation e_t = v_{t+1} - (1 - dt/TAU) v_t. With S the innovations' second moment
(normalized to mean diagonal 1),
    c_ij = mean_t (e_ti - e_tj)^2 = S_ii + S_jj - 2 S_ij      (0: move as one; ~2: independent)

Model. Two-level facility location (src/Grouping.jl, two_level) with one price lambda for
groups at either level and second-level mismatch discounted by r. Its optimum has one of four
forms, read out as a structure:
    three supergroups -> I;  one group -> G;  a pair and a loner in separate supergroups -> C,
    in the same supergroup -> H.
With three dots we solve by enumerating all 31 solutions (two_level_solutions).

Read-out. P(structure s) proportional to exp(-F_s / temp), F_s = best cost among solutions of
form s. lambda, r and temp are fit to Exp 1 by maximum likelihood; Exp 2 is predicted.

Analyses (`analyze`):
  1. MILP check: two_level with Gurobi agrees with the enumeration on every Exp 1 trial.
  2. Likelihood surface over (lambda, r).
  3. Price map: the optimal structure over (lambda, r) for each structure's average scene.
  4. Robustness: per trial, how far lambda can move (r fixed) before the percept changes.

Usage: julia --project=. experiments/yang.jl [fit|analyze]     (default: both)
Writes output/model/facility/{fit,predictions}.json and
       output/analysis/yang_{milp,surface,pricemap,robustness}.json.
=#
include(joinpath(@__DIR__, "..", "src", "Grouping.jl"))
using .Grouping, JSON3, LinearAlgebra, Statistics, Printf

const ROOT = Grouping.ROOT
const CLASSES = ["I", "G", "C", "H"]
const TAU = 1.5          # velocity time constant of the stimuli (s)

load(exp) = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "$exp.json"), String)))

"Mismatch matrix of one trial, from the dots' innovations."
function mismatch(trial)
    t = Float64.(trial[:t])
    phi = reduce(vcat, (Float64.(r)' for r in trial[:phi]))
    dt = diff(t)
    v = diff(phi; dims = 1) ./ dt
    e = v[2:end, :] .- (1 .- dt[2:end] ./ TAU) .* v[1:end-1, :]
    S = e' * e / size(e, 1)
    S ./= mean(diag(S))
    return [S[i, i] + S[j, j] - 2S[i, j] for i in 1:3, j in 1:3]
end

structure(n1, n2) = n2 == 3 ? "I" : n2 == 2 ? "C" : n1 == 2 ? "H" : "G"

"All solutions of a trial, each with its structure."
solutions(c) = [(; s..., cls = structure(s.n1, s.n2)) for s in two_level_solutions(c)]

cost(s, l1, l2, r) = s.A + r * s.B + l1 * s.n1 + l2 * s.n2

"Trials x structures: the best cost of each structure at the given prices."
function class_costs(sols, l1, l2, r, classes = CLASSES)
    F = fill(Inf, length(sols), length(classes))
    for (t, ss) in enumerate(sols), s in ss
        k = findfirst(==(s.cls), classes)
        k === nothing || (F[t, k] = min(F[t, k], cost(s, l1, l2, r)))
    end
    return F
end

"The model's percept: the structure of the cheapest solution."
percept(ss, l, r) = ss[argmin([cost(s, l, l, r) for s in ss])].cls

const TEMPS = exp.(range(log(0.005), log(5.0); length = 60))

# ---------------------------------------------------------------- fit and predictions
function fit()
    OUT = joinpath(ROOT, "output", "model", "facility")
    mkpath(OUT)
    exp1, exp2 = load("exp1"), load("exp2")
    s1, s2 = solutions.(mismatch.(exp1)), solutions.(mismatch.(exp2))
    ch1 = [findfirst(==(r[:choice]), CLASSES) for r in exp1]
    RS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0)
    function grid(prices)
        local b = (ll = -Inf,)
        for (l1, l2) in prices, r in RS
            F = class_costs(s1, l1, l2, r)
            for T in TEMPS
                v = loglik(softmax_rows(F, T), ch1)
                v > b.ll && (b = (ll = v, l1 = l1, l2 = l2, r = r, temp = T))
            end
        end
        return b
    end
    G = 0.0:0.025:1.5
    best = grid([(a, a) for a in G])                    # one price per group (the model)
    two = grid([(a, b) for a in G, b in G])             # separate prices per level
    chance = length(exp1) * log(1 / 4)
    @printf("one price: lambda = %.3f, r = %.2f, temp = %.4f, loglik = %.1f (chance %.1f)\n",
            best.l1, best.r, best.temp, best.ll, chance)
    @printf("two prices: lambda1 = %.3f, lambda2 = %.3f, r = %.2f, loglik = %.1f\n", two.l1, two.l2, two.r, two.ll)
    # flat facility location (no second level): can only report I, G or C
    flat = (ll = -Inf,)
    for l in 0.0:0.02:2.0, T in TEMPS
        F = class_costs(s1, l, 0.0, 1e6)
        F[:, 4] .= Inf
        v = loglik(softmax_rows(F, T), ch1)
        v > flat.ll && (flat = (ll = v, l1 = l, temp = T))
    end
    @printf("flat (never says H): lambda = %.2f, loglik = %.1f\n", flat.l1, flat.ll)

    P1 = softmax_rows(class_costs(s1, best.l1, best.l2, best.r), best.temp)
    truth1 = [r[:ground_truth] for r in exp1]
    conf = [mean(P1[truth1 .== s, k]) for s in CLASSES, k in 1:4]
    println("model P(choice | truth), rows I,G,C,H:")
    foreach(i -> println("  ", CLASSES[i], "  ", join((@sprintf("%.2f", x) for x in conf[i, :]), "  ")), 1:4)
    P2 = softmax_rows(class_costs(s2, best.l1, best.l2, best.r, ["C", "H"]), best.temp)[:, 2]
    truth2 = [r[:ground_truth] for r in exp2]
    morphs = sort(unique(truth2))
    pH = [mean(P2[truth2 .== m]) for m in morphs]
    ch2 = [r[:choice] == "H" for r in exp2]
    ll2 = sum(log(max(h ? p : 1 - p, 1e-12)) for (h, p) in zip(ch2, P2))
    println("Exp 2 P(H) by morph ", morphs, ": ", join((@sprintf("%.2f", x) for x in pH), " "))
    @printf("Exp 2 transfer loglik: %.1f (chance %.1f)\n", ll2, length(exp2) * log(0.5))
    open(joinpath(OUT, "fit.json"), "w") do f
        JSON3.write(f, (lambda = best.l1, lambda1 = best.l1, lambda2 = best.l2, r = best.r, temp = best.temp,
                        loglik = best.ll, loglik_chance = chance, flat_loglik = flat.ll,
                        two_price = (lambda1 = two.l1, lambda2 = two.l2, r = two.r, temp = two.temp, loglik = two.ll),
                        flat_lambda = flat.l1, exp2_loglik = ll2, n = length(exp1)))
    end
    open(joinpath(OUT, "predictions.json"), "w") do f
        JSON3.write(f, (classes = CLASSES, exp1_confusion = [conf[i, :] for i in 1:4],
                        morph = parse.(Float64, morphs), exp2_pH = pH,
                        exp1_trial_probs = [P1[i, :] for i in axes(P1, 1)], exp2_trial_pH = P2))
    end
end

# ---------------------------------------------------------------- analyses
function analyze()
    OUTA = joinpath(ROOT, "output", "analysis")
    mkpath(OUTA)
    fitted = JSON3.read(read(joinpath(ROOT, "output", "model", "facility", "fit.json"), String))
    lam, r0 = fitted.lambda, fitted.r
    exp1 = load("exp1")
    cs = mismatch.(exp1)
    sols = solutions.(cs)
    ch = [findfirst(==(r[:choice]), CLASSES) for r in exp1]
    truth = [r[:ground_truth] for r in exp1]

    # 1. the MILP agrees with the enumeration
    agree_obj = agree_cls = 0
    for (c, ss) in zip(cs, sols)
        m = two_level(c, lam, r0)
        agree_obj += isapprox(m.cost, minimum(cost(s, lam, lam, r0) for s in ss); atol = 1e-6)
        agree_cls += structure(m.n1, m.n2) == percept(ss, lam, r0)
    end
    @printf("MILP vs enumeration on %d trials: objective agrees %d, class agrees %d\n",
            length(cs), agree_obj, agree_cls)
    open(joinpath(OUTA, "yang_milp.json"), "w") do f
        JSON3.write(f, (n = length(cs), objective_agree = agree_obj, class_agree = agree_cls))
    end

    # 2. likelihood surface over (lambda, r)
    L, R = collect(0.0:0.025:1.5), collect(0.05:0.05:1.0)
    LL = [maximum(loglik(softmax_rows(class_costs(sols, l, l, r), T), ch) for T in TEMPS) for l in L, r in R]
    @printf("surface: max loglik %.1f\n", maximum(LL))
    open(joinpath(OUTA, "yang_surface.json"), "w") do f
        JSON3.write(f, (lambda = L, r = R, chance = length(exp1) * log(1 / 4),
                        loglik = [LL[b, :] for b in eachindex(L)], fit = fitted))
    end

    # 3. price map for each structure's average scene
    GL, GR = collect(0.0:0.01:1.5), collect(0.02:0.01:1.0)
    maps = Dict{String,Any}()
    for s in CLASSES
        cbar = mean(cs[truth .== s])
        ss = solutions(cbar)
        maps[s] = [[percept(ss, l, r) for r in GR] for l in GL]
        @printf("mean mismatch, %s: c12 %.2f  c13 %.2f  c23 %.2f\n", s, cbar[1, 2], cbar[1, 3], cbar[2, 3])
    end
    open(joinpath(OUTA, "yang_pricemap.json"), "w") do f
        JSON3.write(f, (lambda = GL, r = GR, fit = fitted, classes = CLASSES, maps = maps))
    end

    # 4. robustness: the interval of prices (r fixed) over which the percept stays optimal
    grid = collect(0.0:0.005:3.0)
    k0 = argmin(abs.(grid .- lam))
    rob = map(eachindex(sols)) do t
        best = [percept(sols[t], l, r0) for l in grid]
        lo = findlast(i -> best[i] != best[k0], 1:k0)
        hi = findfirst(i -> best[i] != best[k0], k0:length(grid))
        lo = lo === nothing ? 1 : lo + 1
        hi = hi === nothing ? length(grid) : k0 + hi - 2
        (model = best[k0], lo = grid[lo], hi = grid[hi], width = grid[hi] - grid[lo],
         choice = exp1[t][:choice], conf = exp1[t][:confidence], rt = exp1[t][:rt], pid = exp1[t][:pid],
         truth = truth[t])
    end
    open(joinpath(OUTA, "yang_robustness.json"), "w") do f
        JSON3.write(f, (lambda = lam, r = r0, grid_max = grid[end], trials = rob))
    end
    println("robustness: done")
end

if abspath(PROGRAM_FILE) == (@__FILE__)
    step = isempty(ARGS) ? "all" : ARGS[1]
    step in ("fit", "all") && fit()
    step in ("analyze", "all") && analyze()
end
