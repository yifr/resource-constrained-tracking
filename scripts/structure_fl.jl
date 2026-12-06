#=
Yang et al. (2021) motion structures with two-level facility location (the Boids model,
plus one level of nesting).

Mismatch. From the trial's innovations e_t (scripts/structure_model.jl, `evidence`), with
S their second moment normalized to mean diagonal 1:
    c_ij = mean_t (e_ti - e_tj)^2 = S_ii + S_jj - 2 S_ij
(0 for dots that move identically, about 2 for independent dots).

Model. Every dot is explained through a representative (level 1, a dot), and every level-1
representative through a level-2 representative (one of the level-1 representatives):

    min  sum_i c_{i, rep(i)}  +  r sum_i c_{rep(i), super(rep(i))}  +  lambda (n1 + n2)

n1, n2 = numbers of open representatives at each level: one price lambda per group, at
either level. (Separate prices lambda1, lambda2 fit Exp 1 only 2.7 log-likelihood units
better and predict Exp 2 worse; that fit is reported too.) Level 2 links groups whose motion
is related more loosely (r < 1 makes those links cheaper than putting dots in one group).
As a MILP this is the facility-location program with a second assignment layer; with three
dots every configuration can be listed, so it is solved by enumeration (exact).

Read-out (the structure the configuration describes):
    one supergroup:   a pair + a dot  -> H;   one group, or three single dots -> G
    two supergroups:  C                       three supergroups: I

Choice: softmax over the four classes of -(best cost in class)/temp. Parameters lambda,
r, temp fit by maximum likelihood on Exp 1; Exp 2 (C vs H) predicted without
refitting. Flat facility location is the special case r = infinity (no level-2 links),
which can never report H.

Usage: julia --project=. scripts/structure_fl.jl
Writes output/model/facility/{fit,predictions}.json.
=#

include(joinpath(@__DIR__, "structure_model.jl"))   # evidence(), data paths, CLASSES

const PARTS3 = [[[1, 2, 3]], [[1, 2], [3]], [[2, 3], [1]], [[1, 3], [2]], [[1], [2], [3]]]

"All partitions of 1:n (n <= 3)."
partitions(n) = n == 1 ? [[[1]]] : n == 2 ? [[[1, 2]], [[1], [2]]] : PARTS3

"Every configuration of the two-level model for 3 dots: (A, B, n1, n2, class)."
function configurations(c)
    out = NamedTuple{(:A, :B, :n1, :n2, :cls),Tuple{Float64,Float64,Int,Int,String}}[]
    for P in PARTS3, reps in Iterators.product((g for g in P)...)
        A = sum(c[i, reps[k]] for (k, g) in enumerate(P) for i in g)
        n1 = length(P)
        for Q in partitions(n1), sreps in Iterators.product(([reps[k] for k in q] for q in Q)...)
            B = sum(length(P[k]) * c[reps[k], sreps[s]] for (s, q) in enumerate(Q) for k in q)
            n2 = length(Q)
            cls = n2 == 3 ? "I" : n2 == 2 ? "C" : n1 == 2 ? "H" : "G"
            push!(out, (A = A, B = B, n1 = n1, n2 = n2, cls = cls))
        end
    end
    return out
end

mismatch(S) = [S[i, i] + S[j, j] - 2S[i, j] for i in 1:3, j in 1:3]

"Trials x classes: best cost of each class at the given parameters."
function class_costs(cfgs, l1, l2, r, classes)
    F = fill(Inf, length(cfgs), length(classes))
    for (t, cs) in enumerate(cfgs), x in cs
        k = findfirst(==(x.cls), classes)
        k === nothing && continue
        v = x.A + r * x.B + l1 * x.n1 + l2 * x.n2
        v < F[t, k] && (F[t, k] = v)
    end
    return F
end

function softmax_rows(F, temp)
    U = -F ./ temp
    U .-= maximum(U; dims = 2)
    P = exp.(U)
    return P ./ sum(P; dims = 2)
end

ll(P, ch) = sum(log(max(P[i, ch[i]], 1e-12)) for i in eachindex(ch))

function main_fl()
    OUT = joinpath(ROOT, "output", "model", "facility")
    mkpath(OUT)
    exp1 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp1.json"), String)))
    exp2 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp2.json"), String)))
    cf1 = [configurations(mismatch(evidence(r, :innovation))) for r in exp1]
    cf2 = [configurations(mismatch(evidence(r, :innovation))) for r in exp2]
    ch1 = [findfirst(==(r[:choice]), CLASSES) for r in exp1]
    temps = exp.(range(log(0.005), log(5.0); length = 60))
    RS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0)
    function grid(pairs)
        local b = (ll = -Inf,)       # local: don't capture the outer `best`
        for (l1, l2) in pairs, r in RS
            F = class_costs(cf1, l1, l2, r, CLASSES)
            for T in temps
                v = ll(softmax_rows(F, T), ch1)
                v > b.ll && (b = (ll = v, l1 = l1, l2 = l2, r = r, temp = T))
            end
        end
        return b
    end
    G = 0.0:0.025:1.5
    best = grid([(a, a) for a in G])                       # one price per group
    two = grid([(a, b) for a in G, b in G])                # separate prices per level
    chance = length(exp1) * log(1 / 4)
    @printf("one price: lambda = %.3f, r = %.2f, temp = %.4f, loglik = %.1f (chance %.1f)\n",
            best.l1, best.r, best.temp, best.ll, chance)
    @printf("two prices: lambda1 = %.3f, lambda2 = %.3f, r = %.2f, loglik = %.1f\n", two.l1, two.l2, two.r, two.ll)
    # flat facility location (no level-2 links): classes I, G, C only
    flat = (ll = -Inf,)
    for l1 in 0.0:0.02:2.0, T in temps
        F = class_costs(cf1, l1, 0.0, 1e6, CLASSES)
        F[:, 4] .= Inf
        v = ll(softmax_rows(F, T), ch1)
        v > flat.ll && (flat = (ll = v, l1 = l1, temp = T))
    end
    @printf("flat (never says H): lambda = %.2f, loglik = %.1f\n", flat.l1, flat.ll)

    P1 = softmax_rows(class_costs(cf1, best.l1, best.l2, best.r, CLASSES), best.temp)
    truth1 = [r[:ground_truth] for r in exp1]
    conf = [mean(P1[truth1 .== s, k]) for s in CLASSES, k in 1:4]
    println("model P(choice | truth), rows I,G,C,H:")
    foreach(i -> println("  ", CLASSES[i], "  ", join((@sprintf("%.2f", x) for x in conf[i, :]), "  ")), 1:4)
    P2 = softmax_rows(class_costs(cf2, best.l1, best.l2, best.r, ["C", "H"]), best.temp)[:, 2]
    truth2 = [r[:ground_truth] for r in exp2]
    morphs = sort(unique(truth2))
    pH = [mean(P2[truth2 .== m]) for m in morphs]
    ch2 = [r[:choice] == "H" ? 2 : 1 for r in exp2]
    ll2 = sum(log(max(ch2[i] == 2 ? P2[i] : 1 - P2[i], 1e-12)) for i in eachindex(ch2))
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

abspath(PROGRAM_FILE) == (@__FILE__) && main_fl()
