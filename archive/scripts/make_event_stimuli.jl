#=
Controlled stimuli for the "grouping hurts" experiments. Written in the same JSON
format as src/stimuli.jl (`load_stimulus` reads them), plus an `event` field that
the experiment runner uses for scoring only.

  defector:  a group of 4 and a group of 3. At t_leave one member of the 4-group
             turns away with a velocity difference `dv` (perpendicular to the group's
             heading). event = {kind = "defector", object, t_event, dv}
  newcomer:  the same two groups. At t_event a new object appears next to the
             4-group, moving at velocity difference `dv` from it.
             event = {kind = "newcomer", object, t_event, dv}

Objects jitter around their place in the group (small OU motion), and detections
carry Gaussian noise, are shuffled, and are unlabeled.

Usage:
    julia --project=. scripts/make_event_stimuli.jl
Writes output/events/defector_dv<dv>_s<seed>.json and newcomer_dv<dv>_s<seed>.json.
=#

using JSON3, Random

const FPS = 30
const DUR = 4.0
const T_EVENT = 1.5
const NOISE = 0.03
const JITTER = 0.08        # stationary std of each object's wobble around its slot
const JITTER_TAU = 0.5     # s

square(s) = [[-s, -s], [s, -s], [-s, s], [s, s]] ./ 2
triangle(s) = [[-s / 2, -s * sqrt(3) / 6], [s / 2, -s * sqrt(3) / 6], [0.0, s * sqrt(3) / 3]]

"""
Simulate one trial. `kind` is "defector" or "newcomer". Returns a Dict ready for JSON.
"""
function simulate(kind, dv; seed = 1)
    rng = MersenneTwister(seed)
    T = round(Int, DUR * FPS) + 1
    dt = 1 / FPS
    times = [(t - 1) * dt for t in 1:T]

    # group A (4 objects) moves right along y = -2; group B (3 objects) moves left along y = -7
    cA, vA = [-6.0, -2.0], [2.5, 0.0]
    cB, vB = [6.0, -7.0], [-2.0, 0.0]
    slots = vcat(square(1.0), triangle(1.0))
    group_of = [1, 1, 1, 1, 2, 2, 2]
    N = kind == "newcomer" ? 8 : 7
    kind == "newcomer" && push!(group_of, 3)
    tE = round(Int, T_EVENT * FPS) + 1
    away = [0.0, 1.0]                      # perpendicular to group A's heading

    P = zeros(T, N, 2); V = zeros(T, N, 2)
    jit = zeros(N, 2)
    a = exp(-dt / JITTER_TAU)
    defector = 4                           # top-right member of group A
    newcomer = 8
    pdef = zeros(2)
    for t in 1:T
        jit .= a .* jit .+ sqrt(1 - a^2) * JITTER .* randn(rng, N, 2)
        ctrA = cA .+ vA .* times[t]
        ctrB = cB .+ vB .* times[t]
        for i in 1:7
            c, v = group_of[i] == 1 ? (ctrA, vA) : (ctrB, vB)
            P[t, i, :] = c .+ slots[i] .+ jit[i, :]
            V[t, i, :] = v
        end
        if kind == "defector"
            if t == tE
                pdef = P[t, defector, :]
            elseif t > tE
                pdef = pdef .+ (vA .+ dv .* away) .* dt
                P[t, defector, :] = pdef .+ jit[defector, :]
                V[t, defector, :] = vA .+ dv .* away
            end
        else
            # newcomer: enters just above-right of group A's top-right member
            start = cA .+ vA .* times[tE] .+ [1.1, 1.1] .- (vA .+ dv .* away) .* times[tE]
            P[t, newcomer, :] = start .+ (vA .+ dv .* away) .* times[t] .+ jit[newcomer, :]
            V[t, newcomer, :] = vA .+ dv .* away
        end
    end

    observations = Vector{Vector{Vector{Float64}}}(undef, T)
    obs_source = Vector{Vector{Int}}(undef, T)
    for t in 1:T
        present = [i for i in 1:N if !(kind == "newcomer" && i == newcomer && t < tE)]
        perm = randperm(rng, length(present))
        src = present[perm]
        observations[t] = [P[t, i, :] .+ NOISE .* randn(rng, 2) for i in src]
        obs_source[t] = src
    end
    G = maximum(group_of)
    centers = [[sum(P[t, i, :] for i in 1:N if group_of[i] == g) ./ count(==(g), group_of) for g in 1:G] for t in 1:T]
    return Dict(
        "config" => Dict("width" => 20.0, "height" => 20.0, "fps" => FPS, "duration" => DUR,
                         "observation" => Dict("noise_std" => NOISE, "p_detect" => 1.0),
                         "scenario" => kind),
        "seed" => seed,
        "times" => times,
        "group_of" => group_of,
        "group_sizes" => [count(==(g), group_of) for g in 1:G],
        "positions" => [[P[t, i, :] for i in 1:N] for t in 1:T],
        "velocities" => [[V[t, i, :] for i in 1:N] for t in 1:T],
        "group_centers" => centers,
        "global_flow" => [[0.0, 0.0] for _ in 1:T],
        "observations" => observations,
        "obs_source" => obs_source,
        "event" => Dict("kind" => kind, "object" => kind == "defector" ? defector : newcomer,
                        "t_event" => times[tE], "dv" => dv),
    )
end

function main()
    dir = joinpath(@__DIR__, "..", "output", "events")
    mkpath(dir)
    for kind in ("defector", "newcomer"), dv in (0.5, 1.0, 2.0, 3.0), seed in 1:5
        path = joinpath(dir, "$(kind)_dv$(dv)_s$(seed).json")
        open(io -> JSON3.write(io, simulate(kind, dv; seed)), path, "w")
    end
    println("wrote $(length(readdir(dir))) stimuli to $(normpath(dir))")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
