#=
The model's percept as a scene unfolds, for a selection of Exp 1 trials (for animation).

At each check time t_k (every 0.25 s from 0.5 s), the observer uses all evidence seen so
far (frames 1..t_k), solves the 8 support QPs, and turns costs into choice probabilities
with the (lambda, temp) fitted in output/model/<variant>/fit.json. We store the
probabilities and the source strengths w of every structure's best fit, plus the
participant's reports on both presentations of the scene.

Trials are picked to cover agreements and the characteristic disagreements:
for each true structure, trials where model and participant agree, plus
H -> model G, I -> participant C, and C -> participant H.

Usage:
    julia --project=. scripts/percept_timecourse.jl [innovation gls]
Writes output/model/<variant>/timecourse.json.
=#

include(joinpath(@__DIR__, "structure_model.jl"))
using Random

function pick_trials(exp1, probs; per = 2, rng = MersenneTwister(3))
    model_map = [CLASSES[argmax(p)] for p in probs]
    picks = Tuple{Int,String}[]
    function take!(pred, label, k)
        idx = shuffle(rng, filter(pred, eachindex(exp1)))
        for i in idx[1:min(k, length(idx))]
            push!(picks, (i, label))
        end
    end
    for s in CLASSES
        take!(i -> exp1[i][:ground_truth] == s && exp1[i][:choice] == s && model_map[i] == s, "agree", per)
    end
    take!(i -> exp1[i][:ground_truth] == "H" && model_map[i] == "G" && exp1[i][:choice] == "H",
          "model H->G, person correct", per)
    take!(i -> exp1[i][:ground_truth] == "H" && model_map[i] == "G" && exp1[i][:choice] == "G",
          "both H->G", 1)
    take!(i -> exp1[i][:ground_truth] == "I" && exp1[i][:choice] == "C", "person I->C", per)
    take!(i -> exp1[i][:ground_truth] == "C" && exp1[i][:choice] == "H", "person C->H", per)
    return picks
end

function main_timecourse(args = ARGS)
    mode = Symbol(length(args) >= 1 ? args[1] : "innovation")
    disc = Symbol(length(args) >= 2 ? args[2] : "gls")
    dir = joinpath(ROOT, "output", "model", "$(mode)_$(disc)")
    fit = JSON3.read(read(joinpath(dir, "fit.json"), String))
    pred = JSON3.read(read(joinpath(dir, "predictions.json"), String))
    GRB_ENV[] = Gurobi.Env(output_flag = 0)
    exp1 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp1.json"), String)))
    picks = pick_trials(exp1, pred.exp1_trial_probs)

    out = []
    for (i, label) in picks
        r = exp1[i]
        X = evidence_rows(r, mode)
        t = Float64.(r[:t])
        times = 0.5:0.25:(t[end] - t[1])
        steps = map(times) do tk
            nfr = clamp(searchsortedlast(t .- t[1], tk) - (mode == :innovation ? 2 : 1), 3, size(X, 1))
            Xs = X[1:nfr, :]
            S = Xs' * Xs / nfr
            S ./= mean(diag(S))
            tab = fit_table(S, disc)
            F = reshape([tab[c].cost for c in CLASSES], 1, :)
            p = vec(choice_probs(F, fit.lambda, fit.temp, CLASSES))
            (t = tk, probs = p, map = CLASSES[argmax(p)], w = tab[CLASSES[argmax(p)]].w,
             w_all = Dict(c => tab[c].w for c in CLASSES))
        end
        repeat = [j for j in eachindex(exp1) if exp1[j][:seed] == r[:seed]]
        push!(out, (trial = i, label = label, pid = r[:pid], truth = r[:ground_truth],
                    seed = r[:seed], person_choices = [exp1[j][:choice] for j in repeat],
                    choice = r[:choice], confidence = r[:confidence], permutation = r[:permutation],
                    t = t .- t[1], phi = r[:phi], steps = steps,
                    final_probs = pred.exp1_trial_probs[i]))
        @printf("trial %4d  truth %s  person %s  model %s  [%s]\n", i, r[:ground_truth], r[:choice],
                CLASSES[argmax(pred.exp1_trial_probs[i])], label)
    end
    open(joinpath(dir, "timecourse.json"), "w") do f
        JSON3.write(f, (variant = "$(mode)_$(disc)", lambda = fit.lambda, temp = fit.temp, trials = out))
    end
end

main_timecourse()
