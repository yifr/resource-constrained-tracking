#=
Real-time flock + perceptual grouping, streamed until you kill it (Ctrl-C).

The flock is simulated at real speed (25 frames/s; free flight by default, see boids.jl).
A background thread repeatedly takes the last WINDOW seconds of motion and solves the
facility-location grouping problem (as in boids_observer.jl, at one price lambda). It can't finish one solve per frame, so every
frame reports the most recent finished percept and how old its evidence is.

Output: one JSON object per line (per frame) on stdout:
    t            simulation time (s)
    pos          [[x, y], ...] bird positions
    physical     each bird's current physical group: connected components of the graph
                 linking birds closer than R_LINK (1-based ids)
    groups       the perceived groups (lists of 1-based bird ids; a partition)
    finest       each bird's perceived group (index into groups; 0 before the first solve)
    percept_age  seconds between now and the end of the evidence window of that percept
    solve_s      wall-clock seconds the last solve took
    predator     [x, y] or null
Diagnostics go to stderr.

Usage (needs >= 2 threads so the solver does not stall the flock):
    julia -t 2 --project=. scripts/boids_stream.jl [--lambda 8] [--noise 8] [--n 50]
          [--startle-every 0] [--predator-every 0] [--seed 1]
    ... | python3 scripts/boids_live.py              live view
    ... > run.jsonl                                  just record the per-frame groupings
=#

include(joinpath(@__DIR__, "boids_observer.jl"))

function parse_args(args)
    o = Dict("lambda" => 8.0, "noise" => 8.0, "n" => 50.0, "startle-every" => 0.0,
             "predator-every" => 0.0, "seed" => 1.0)
    for i in 1:2:length(args)
        o[replace(args[i], "--" => "")] = parse(Float64, args[i+1])
    end
    return o
end

"Per-bird ids of connected components (birds closer than R_LINK are linked)."
physical_groups(pos) = components(pos, R_LINK)

"Facility-location percept of the motion in buf (frames x birds x 2)."
function percept(buf, lambda)
    sol = facility(cost_matrix(buf, DT, size(buf, 1)), lambda = lambda)
    groups, lab = groups_of(sol)
    return groups, lab
end

function stream(o)
    # Gurobi prints its license banner on stdout; keep stdout clean for the JSON stream
    redirect_stdout(devnull) do
        GRB_ENV[] = Gurobi.Env(output_flag = 0)
    end
    Threads.nthreads() < 2 && @warn "run with `julia -t 2` so solving does not pause the flock"
    rng = MersenneTwister(Int(o["seed"]))
    N = Int(o["n"])
    noise = o["noise"]
    pos, vel = init_flock(rng, N; noise)
    nw = round(Int, WINDOW / DT) + 1
    buf = zeros(nw, N, 2)
    for k in 1:nw                      # fill the evidence window before the first solve
        step!(pos, vel, rng; noise)
        for i in 1:N
            buf[k, i, :] = pos[i]
        end
    end
    latest = Ref((groups = Vector{Int}[], finest = zeros(Int, N), t_end = 0.0, solve_s = NaN))
    task = nothing
    pred, pvel, startle_bird, startle_until = nothing, nothing, 0, -1.0
    next_startle = o["startle-every"] > 0 ? o["startle-every"] : Inf
    next_pred = o["predator-every"] > 0 ? o["predator-every"] : Inf
    t = 0.0
    t_wall0 = time()
    println(stderr, "streaming: N = $N, lambda = $(o["lambda"]), noise = $noise, threads = $(Threads.nthreads()). Ctrl-C to stop.")
    while true
        # events
        if t >= next_startle
            cen = mean(pos)
            startle_bird, startle_until = argmax([norm(p - cen) for p in pos]), t + STARTLE_DUR
            next_startle += o["startle-every"]
        end
        if t >= next_pred
            cen, head = mean(pos), normalize(mean(vel))
            radius = maximum(norm(p - cen) for p in pos)
            perp = [-head[2], head[1]]
            approach = radius + 8
            aim = cen .+ head .* (SPEED * approach / PRED_SPEED)
            pvel, pred = perp .* PRED_SPEED, aim .- perp .* approach
            next_pred += o["predator-every"]
        end
        st = t < startle_until ? startle_bird : nothing
        step!(pos, vel, rng; pred, startle = st, startle_gain = 2.5, noise)
        if pred !== nothing
            pred = pred .+ DT .* pvel
            norm(pred - mean(pos)) > 60 && (pred = nothing)
        end
        buf = circshift(buf, (-1, 0, 0))
        for i in 1:N
            buf[end, i, :] = pos[i]
        end
        t += DT
        # solver: start a new solve whenever the previous one has finished
        if task === nothing || istaskdone(task)
            if task !== nothing
                g, fin, t_end, dur = fetch(task)
                latest[] = (groups = g, finest = fin, t_end = t_end, solve_s = dur)
            end
            snap, t_snap = copy(buf), t
            task = Threads.@spawn begin
                t0 = time()
                g, fin = percept(snap, o["lambda"])
                (g, fin, t_snap, time() - t0)
            end
        end
        L = latest[]
        println(JSON3.write((t = round(t, digits = 3),
                             pos = [round.(p, digits = 3) for p in pos],
                             physical = physical_groups(pos),
                             groups = L.groups, finest = L.finest,
                             percept_age = round(t - L.t_end, digits = 3),
                             solve_s = isnan(L.solve_s) ? nothing : round(L.solve_s, digits = 3),
                             predator = pred === nothing ? nothing : round.(pred, digits = 3))))
        flush(stdout)
        # keep real time
        lag = (time() - t_wall0) - t
        lag < 0 && sleep(-lag)
    end
end

try
    stream(parse_args(ARGS))
catch err
    # the viewer was closed (broken pipe) or Ctrl-C: stop quietly
    (err isa Base.IOError || err isa InterruptException) || rethrow()
end
