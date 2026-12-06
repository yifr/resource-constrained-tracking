#=
Perceiving groups in a flock: the milestone's facility-location model.

Cost. Over the last WINDOW seconds, the mismatch between birds i and j is

    c_ij = mean over frames of  g_ij^2 / SIG_P^2  +  |v_i - v_j|^2 / SIG_V^2

(position and velocity mismatch, each normalized by the spread expected within a group).
g_ij is the gap distance: the largest single hop on the best bird-to-bird path from i to j
(minimax path). Inside a connected flock it is about one bird spacing however large the
flock is; across a separation it is the width of the gap. (Straight-line distance, --pos
euclid, makes a big flock costly to explain with one representative, so the optimizer cut
contiguous flocks in half: 87% of windows at lambda = 32, vs 3% with gap distance.)

Model. Each bird is represented through one open representative, itself one of the birds;
every open representative costs lambda:

    min   sum_ij c_ij x_ij  +  lambda * sum_j y_j
    s.t.  sum_j x_ij = 1        for every bird i        (every bird is explained)
          x_ij <= y_j                                   (only through an open representative)
          y binary, x >= 0

The assignments x can be continuous: for fixed y each bird takes its cheapest open
representative, so an integral optimum always exists (write-up, section 1c). Gurobi solves
it to optimality (50 binaries).

Splitting is a trade-off, not a rule: m birds whose (gap) mismatch to the
nearest open representative is d^2 each cost about m d^2 to keep; opening one of them as a representative
costs lambda. So a splinter is seen as separate once m d^2 > lambda, i.e. a bigger splinter
is seen at a smaller distance.

Also per window, the hard-cap version D(K) = min sum_ij c_ij x_ij s.t. sum_j y_j <= K, for
K = 1..KMAX. The optimal count at price lambda minimizes D(K) + lambda K, and the price
interval on which K is optimal follows from D (write-up, section 1b).

Read-out. Each bird belongs to its representative's group. For each true splinter c (a final
connected component other than the largest), the model sees it as separate from the first
time after which fewer than half of the pairs (i in c, j not in c) share a group, for the rest
of the trial. Its physical separation time is the last time any bird of c is within R_LINK of
a bird not in c.

Usage:
    julia --project=. scripts/boids_observer.jl [--sig-p 2] [--sig-v 2] [--pos gap|euclid] [--out boids] kind,param,seed ...
        kind = predator (param = crossing offset in flock radii)
             | startle  (param = startle strength)
             | free     (param = steering noise)
Writes output/<out>/<kind>_<param>_s<seed>.json.
=#

include(joinpath(@__DIR__, "boids.jl"))
using JuMP, Gurobi, JSON3, Printf

const ROOT = normpath(joinpath(@__DIR__, ".."))
ENV["GRB_LICENSE_FILE"] = normpath(joinpath(ROOT, "..", "..", "gurobi.lic"))
const GRB_ENV = Ref{Gurobi.Env}()

const WINDOW = 1.0
const STEP = 0.5
const SIG_P = 2.0
const SIG_V = 2.0
const LAMBDAS = [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
const KMAX = 8
const POS = Ref(:gap)      # position mismatch: :gap (hop distance) or :euclid

function grb()
    m = direct_model(Gurobi.Optimizer(GRB_ENV[]))
    set_silent(m)
    return m
end

"""
Gap distance: the largest single hop needed to get from bird i to bird j by hopping
between birds (minimax path). About one bird spacing inside a connected flock, whatever
its size; the width of the gap across a separation.
"""
function gap_distance(p)
    N = size(p, 1)
    G = [sqrt(sum(abs2, p[i, :] .- p[j, :])) for i in 1:N, j in 1:N]
    for k in 1:N, i in 1:N, j in 1:N
        h = max(G[i, k], G[k, j])
        h < G[i, j] && (G[i, j] = h)
    end
    return G
end

"Mismatch c_ij over the WINDOW seconds ending at frame f_end (pos = :gap or :euclid)."
function cost_matrix(P, dt, f_end; sig_p = SIG_P, sig_v = SIG_V, pos = POS[])
    nw = round(Int, WINDOW / dt)
    N = size(P, 2)
    C = zeros(N, N)
    for f in f_end-nw+1:f_end
        p = P[f, :, :]
        v = (P[f, :, :] .- P[f-1, :, :]) ./ dt
        G = pos == :gap ? gap_distance(p) : nothing
        for i in 1:N, j in 1:N
            dp2 = pos == :gap ? G[i, j]^2 : sum(abs2, p[i, :] .- p[j, :])
            C[i, j] += dp2 / sig_p^2 + sum(abs2, v[i, :] .- v[j, :]) / sig_v^2
        end
    end
    return C ./ nw
end

"""
Facility location on C. Give lambda (price per representative) or K (at most K
representatives). Returns the representatives, each bird's representative, and the mismatch.
"""
function facility(C; lambda = nothing, K = nothing)
    N = size(C, 1)
    m = grb()
    @variable(m, y[1:N], Bin)
    @variable(m, x[1:N, 1:N] >= 0)
    @constraint(m, [i in 1:N], sum(x[i, :]) == 1)
    @constraint(m, [i in 1:N, j in 1:N], x[i, j] <= y[j])
    mismatch = @expression(m, sum(C[i, j] * x[i, j] for i in 1:N, j in 1:N))
    if lambda !== nothing
        @objective(m, Min, mismatch + lambda * sum(y))
    else
        @constraint(m, sum(y) <= K)
        @objective(m, Min, mismatch)
    end
    optimize!(m)
    @assert termination_status(m) == MOI.OPTIMAL termination_status(m)
    reps = findall(>(0.5), value.(y))
    assign = [reps[argmin(C[i, reps])] for i in 1:N]     # cheapest open representative
    return (reps = reps, assign = assign, mismatch = sum(C[i, assign[i]] for i in 1:N))
end

"Groups (1-based bird ids), one per representative, and each bird's group index."
function groups_of(sol)
    groups = [findall(==(r), sol.assign) for r in sol.reps]
    lab = [findfirst(==(sol.assign[i]), sol.reps) for i in eachindex(sol.assign)]
    return groups, lab
end

function observe(sim; sig_p = SIG_P, sig_v = SIG_V)
    frames = round(Int, WINDOW / sim.dt)+1:round(Int, STEP / sim.dt):size(sim.P, 1)
    map(frames) do f
        C = cost_matrix(sim.P, sim.dt, f; sig_p, sig_v)
        percepts = map(LAMBDAS) do lam
            sol = facility(C; lambda = lam)
            groups, lab = groups_of(sol)
            (lambda = lam, reps = sol.reps, groups = groups, finest = lab, mismatch = sol.mismatch)
        end
        D = [facility(C; K = k).mismatch for k in 1:KMAX]
        (t = (f - 1) * sim.dt, D = D, percepts = percepts)
    end
end

"Fraction of pairs (i in c, j not in c) that share a perceived group."
function shared_with_rest(lab, inside)
    I, O = findall(inside), findall(.!inside)
    return mean(lab[i] == lab[j] for i in I, j in O)
end

"Per splinter: size, physical separation time, and perceived separation time per lambda."
function splinters(sim, windows)
    big = argmax([count(==(k), sim.label) for k in 1:maximum(sim.label)])
    ts = [w.t for w in windows]
    out = []
    for c in 1:maximum(sim.label)
        c == big && continue
        inside = sim.label .== c
        I, O = findall(inside), findall(.!inside)
        near(f) = any(norm(sim.P[f, i, :] - sim.P[f, j, :]) < R_LINK for i in I for j in O)
        lastnear = findlast(near, 1:size(sim.P, 1))
        physical = lastnear === nothing ? sim.t_event : lastnear * sim.dt
        perceived = map(eachindex(LAMBDAS)) do k
            sh = [shared_with_rest(w.percepts[k].finest, inside) for w in windows]
            i = findfirst(i -> ts[i] > sim.t_event && all(sh[i:end] .< 0.5), eachindex(ts))
            i === nothing ? nothing : ts[i]
        end
        push!(out, (size = count(inside), physical = physical, perceived = perceived))
    end
    return out
end

nan2nothing(x) = x isa AbstractFloat && isnan(x) ? nothing : x

function run_condition(kind, param, seed; outdir, sig_p = SIG_P, sig_v = SIG_V)
    name = "$(kind)_$(param)_s$(seed)"
    file = joinpath(outdir, name * ".json")
    isfile(file) && (println(name, ": already done"); return)
    sim = simulate_boids(kind = Symbol(kind), offset = param, seed = seed)
    t0 = time()
    windows = observe(sim; sig_p, sig_v)
    spl = splinters(sim, windows)
    open(file * ".tmp", "w") do f
        JSON3.write(f, (kind = kind, param = param, seed = seed, attempt = sim.attempt, dt = sim.dt,
                        t_event = sim.t_event, physical_split = nan2nothing(sim.split_time),
                        label = sim.label, sizes = sim.sizes,
                        P = [sim.P[f, :, :] for f in axes(sim.P, 1)],
                        PRED = [isnan(sim.PRED[f, 1]) ? nothing : sim.PRED[f, :] for f in axes(sim.PRED, 1)],
                        lambdas = LAMBDAS, sig_p = sig_p, sig_v = sig_v, kmax = KMAX, pos = POS[],
                        splinters = spl, windows = windows))
    end
    mv(file * ".tmp", file; force = true)
    @printf("%-22s sizes %-22s (%.1f s)\n", name, string(sim.sizes), time() - t0)
    for s in spl
        @printf("    splinter of %2d: physical %5.2f  perceived %s\n", s.size, s.physical,
                join((x === nothing ? "  -  " : @sprintf("%5.2f", x) for x in s.perceived), " "))
    end
end

function main(args = ARGS)
    redirect_stdout(devnull) do
        GRB_ENV[] = Gurobi.Env(output_flag = 0)
    end
    sig_p, sig_v, sub, conds = SIG_P, SIG_V, "boids", String[]
    i = 1
    while i <= length(args)
        if args[i] == "--sig-p"
            sig_p = parse(Float64, args[i+1]); i += 2
        elseif args[i] == "--sig-v"
            sig_v = parse(Float64, args[i+1]); i += 2
        elseif args[i] == "--pos"
            POS[] = Symbol(args[i+1]); i += 2
        elseif args[i] == "--out"
            sub = args[i+1]; i += 2
        else
            push!(conds, args[i]); i += 1
        end
    end
    outdir = joinpath(ROOT, "output", sub)
    mkpath(outdir)
    println("lambdas: ", LAMBDAS, "   sig_p = ", sig_p, "   sig_v = ", sig_v, "   -> ", outdir)
    for a in conds
        k, p, s = split(a, ",")
        run_condition(k, parse(Float64, p), parse(Int, s); outdir, sig_p, sig_v)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
