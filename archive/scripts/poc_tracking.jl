#=
Proof of concept, observation-only version: Kalman filter tracks + grouping MILP.

The model sees ONLY the unlabeled, noisy detections of each frame. Per frame, online:

  1. predict   every track's Kalman filter (constant-velocity model) one step ahead
  2. associate detections to tracks 1:1 (assignment LP, cost = squared Mahalanobis
               distance of the detection from the track's predicted position)
  3. update    each filter with its detection
  4. group     solve the facility-location MILP (see poc_grouping.jl) on the
               filtered positions and velocities

Ground truth (obs_source, group_of, true velocities) is used only for scoring.
Assumes every object is detected in every frame (p_detect = 1), so the number of
tracks is fixed at the number of detections in frame 1.

Usage:
    julia --project=. scripts/poc_tracking.jl output/stimulus_seed1.json [--lambda=12] [--sigp=1.2] [--sigv=0.5] [--q=1.5] [--speed=2]

  --q   process noise of the filter: acceleration spectral density (units^2 / s^3)

Writes <basename>_poc_tracking.mp4 and .gif next to the JSON.
=#

include(joinpath(@__DIR__, "poc_grouping.jl"))

# ---------------------------------------------------------------------------
# Kalman filter, constant-velocity model. State = [x, y, vx, vy].
# ---------------------------------------------------------------------------

mutable struct Track
    x::Vector{Float64}   # state mean
    P::Matrix{Float64}   # state covariance
end

function cv_model(dt, q, r)
    I2 = [1.0 0; 0 1]
    F = [I2 dt*I2; zeros(2, 2) I2]
    Q = q * [dt^3/3*I2 dt^2/2*I2; dt^2/2*I2 dt*I2]   # white-noise acceleration
    H = [I2 zeros(2, 2)]
    R = r^2 * I2
    return (; F, Q, H, R)
end

function predict!(tr::Track, m)
    tr.x = m.F * tr.x
    tr.P = m.F * tr.P * m.F' + m.Q
end

function update!(tr::Track, z, m)
    S = m.H * tr.P * m.H' + m.R
    Kg = tr.P * m.H' / S
    tr.x = tr.x + Kg * (z - m.H * tr.x)
    tr.P = (I - Kg * m.H) * tr.P
end

"Squared Mahalanobis distance of detection z from the track's predicted position."
function gate_cost(tr::Track, z, m)
    S = m.H * tr.P * m.H' + m.R
    d = z - m.H * tr.x
    return d' * (S \ d)
end

"1:1 assignment of detections to tracks as an LP (integral at the optimum). Returns det_of[k]."
function associate(C)
    n = size(C, 1)
    lp = direct_model(Gurobi.Optimizer(GRB_ENV[]))
    set_silent(lp)
    @variable(lp, z[1:n, 1:n] >= 0)
    @constraint(lp, [k in 1:n], sum(z[k, :]) == 1)
    @constraint(lp, [j in 1:n], sum(z[:, j]) == 1)
    @objective(lp, Min, sum(C .* z))
    optimize!(lp)
    zv = value.(z)
    return [argmax(zv[k, :]) for k in 1:n]
end

"""
Run the tracker over all frames. Returns per-frame filtered positions and
velocities (T, N, 2) and, for scoring only, src[t, k] = true object that track k
is currently following.
"""
function run_tracker(s, m; v0_std = 3.0)
    T = length(s.observations)
    N = size(s.observations[1], 1)
    @assert all(size(o, 1) == N for o in s.observations) "needs p_detect = 1"
    P0 = [m.R zeros(2, 2); zeros(2, 2) v0_std^2 * [1.0 0; 0 1]]
    tracks = [Track([s.observations[1][k, 1], s.observations[1][k, 2], 0.0, 0.0], copy(P0)) for k in 1:N]
    pos, vel, src = zeros(T, N, 2), zeros(T, N, 2), zeros(Int, T, N)
    for t in 1:T
        Z = s.observations[t]
        if t == 1
            det_of = collect(1:N)
        else
            foreach(tr -> predict!(tr, m), tracks)
            C = [gate_cost(tracks[k], Z[j, :], m) for k in 1:N, j in 1:N]
            det_of = associate(C)
            for k in 1:N
                update!(tracks[k], Z[det_of[k], :], m)
            end
        end
        for k in 1:N
            pos[t, k, :] = tracks[k].x[1:2]
            vel[t, k, :] = tracks[k].x[3:4]
            src[t, k] = s.obs_source[t][det_of[k]]
        end
    end
    return pos, vel, src
end

function main_tracking(args = ARGS)
    pos_args = filter(a -> !startswith(a, "--"), args)
    json_path = isempty(pos_args) ? "output/stimulus_seed1.json" : pos_args[1]
    opt = Dict("lambda" => 12.0, "sigp" => 1.2, "sigv" => 0.5, "q" => 1.5, "speed" => 2.0, "burn" => 0.5)
    for a in args
        mm = match(r"^--(\w+)=([\d.]+)$", a)
        mm !== nothing && (opt[mm[1]] = parse(Float64, mm[2]))
    end
    lambda, sigp, sigv = opt["lambda"], opt["sigp"], opt["sigv"]

    lic = normpath(joinpath(@__DIR__, "..", "..", "..", "gurobi.lic"))
    haskey(ENV, "GRB_LICENSE_FILE") || (isfile(lic) && (ENV["GRB_LICENSE_FILE"] = lic))
    GRB_ENV[] = Gurobi.Env()

    s = load_stimulus(json_path)
    d = JSON3.read(read(json_path, String))
    noise = Float64(d.config.observation.noise_std)
    Vtrue = load_velocities(json_path)
    T, N = size(s.positions, 1), size(s.positions, 2)
    G = length(s.group_sizes)
    dt = s.times[2] - s.times[1]
    model = cv_model(dt, opt["q"], noise)

    pos, vel, src = run_tracker(s, model)

    # ---- tracker quality (scoring only)
    burn = findfirst(>=(opt["burn"]), s.times)
    switches = sum(src[t, k] != src[t-1, k] for t in 2:T, k in 1:N)
    verr = sqrt(sum(abs2, vel[t, k, c] - Vtrue[t, src[t, k], c] for t in burn:T, k in 1:N, c in 1:2) / ((T - burn + 1) * N))
    perr = sqrt(sum(abs2, pos[t, k, c] - s.positions[t, src[t, k], c] for t in burn:T, k in 1:N, c in 1:2) / ((T - burn + 1) * N))
    println("\ntracker: $N tracks, $T frames, q=$(opt["q"]), obs noise=$noise")
    println("  identity switches:        $switches")
    println("  velocity RMSE per axis:   $(round(verr, digits = 3)) units/s  (after $(opt["burn"]) s burn-in)")
    println("  position RMSE per axis:   $(round(perr, digits = 3)) units")

    # ---- grouping on filtered states
    frames = [t for t in unique(round.(Int, range(1, T; step = opt["speed"]))) if t >= burn]
    costs = Dict(t => cost_matrix(pos[t, :, :], vel[t, :, :]; sigp, sigv) for t in frames)
    truth(t) = [s.group_of[src[t, k]] for k in 1:N]
    println("\nlambda sweep over $(length(frames)) frames after burn-in (sigp=$sigp, sigv=$sigv), truth has $G groups")
    println("  lambda   mean #groups   frames matching truth")
    for lam in (2, 4, 6, 8, 12, 20, 40, 80)
        ng, hit = 0, 0
        for t in frames
            rep, _ = solve_grouping(costs[t]; lambda = lam)
            ng += length(unique(rep)); hit += same_partition(rep, truth(t))
        end
        println("  ", rpad(lam, 8), rpad(round(ng / length(frames), digits = 2), 15),
                round(100 * hit / length(frames), digits = 1), "%")
    end

    # ---- animation
    vframes = unique(round.(Int, range(1, T; step = opt["speed"])))
    sol = Dict(t => solve_grouping(cost_matrix(pos[t, :, :], vel[t, :, :]; sigp, sigv); lambda = lambda)[1] for t in vframes)
    palette = Makie.wong_colors()
    extra = cgrad(:tab20, 20, categorical = true)
    colr(k) = k <= length(palette) ? palette[k] : extra[mod1(k, 20)]
    hw, hh = s.width / 2, s.height / 2
    frame = Observable(vframes[1])
    fig = Figure(size = (1200, 660))
    Label(fig[0, 1:2], @lift("t = $(round(s.times[$frame], digits = 2)) s    lambda = $lambda    " *
        "MILP groups: $(length(unique(sol[$frame])))    matches truth: $(same_partition(sol[$frame], truth($frame)))"),
        fontsize = 18)
    ax_kw = (aspect = DataAspect(), limits = (-hw, hw, -hh, hh),
             xticklabelsvisible = false, yticklabelsvisible = false,
             xticksvisible = false, yticksvisible = false, xgridvisible = false, ygridvisible = false)
    ax1 = Axis(fig[1, 1]; title = "Ground truth ($G groups)", ax_kw...)
    ax2 = Axis(fig[1, 2]; title = "From detections only: Kalman tracks (arrows = velocity) + MILP grouping", ax_kw...)
    scatter!(ax1, @lift(Point2f.(s.positions[$frame, :, 1], s.positions[$frame, :, 2])),
             color = [colr(g) for g in s.group_of], markersize = 16, strokecolor = :black, strokewidth = 0.8)
    pts = @lift Point2f.(pos[$frame, :, 1], pos[$frame, :, 2])
    segs = @lift begin
        r = sol[$frame]
        out = Point2f[]
        for k in 1:N
            push!(out, Point2f(pos[$frame, k, 1], pos[$frame, k, 2]))
            push!(out, Point2f(pos[$frame, r[k], 1], pos[$frame, r[k], 2]))
        end
        out
    end
    linesegments!(ax2, segs, color = (:black, 0.4), linewidth = 1.5)
    vsegs = @lift begin
        out = Point2f[]
        for k in 1:N
            push!(out, Point2f(pos[$frame, k, 1], pos[$frame, k, 2]))
            push!(out, Point2f(pos[$frame, k, 1] + 0.4 * vel[$frame, k, 1], pos[$frame, k, 2] + 0.4 * vel[$frame, k, 2]))
        end
        out
    end
    linesegments!(ax2, vsegs, color = :firebrick, linewidth = 1.5)
    scatter!(ax2, pts, color = @lift([colr(k) for k in canonical(sol[$frame])]), markersize = 16,
             strokecolor = :black, strokewidth = 0.8)
    mp4 = replace(json_path, r"\.json$" => "") * "_poc_tracking.mp4"
    record(fig, mp4, vframes; framerate = s.fps) do t
        frame[] = t
    end
    println("wrote $mp4")
    gif = splitext(mp4)[1] * ".gif"
    gif_filter = "fps=$(min(s.fps, 50)),split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none"
    run(`$(Makie.FFMPEG_jll.ffmpeg()) -loglevel error -y -i $mp4 -filter_complex $gif_filter -loop 0 $gif`)
    println("wrote $gif")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main_tracking()
