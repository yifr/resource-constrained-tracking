#=
Group-level tracker: one Kalman filter per GROUP, not per object.

State kept from frame to frame
  * per group:  a constant-velocity Kalman filter on the group's center
                (state [x, y, vx, vy] + 4x4 covariance)
  * per object: only its offset from its group's center (2 numbers). Members are
                assumed to share the group's velocity (common fate). The offset
                adapts slowly (gain `alpha`) to absorb small wobble.

Each frame, online, from unlabeled detections only:
  1. predict   each group filter one step; object k is predicted at center + offset
  2. associate detections to objects 1:1 (assignment LP). An extra detection
               becomes a new object in its own group, with unknown velocity
  3. update    each group filter with the mean of (detection - offset) over its
               members; adapt offsets; re-center so the filter tracks the centroid
  4. regroup   facility-location MILP (the milestone model) whose candidate
               representatives are the current groups plus one new group around
               each object:

     minimize   sum_kf c_kf x_kf + sum_f open_f y_f
     s.t.       sum_f x_kf = 1,  x_kf <= y_f,  y binary, x in [0, 1]

     open_f   = lambda for a current group, lambda + delta for a new one
     c_kf     = |p_k - p_f|^2 / sigp^2                                   (k already in group f)
              = |p_k - p_f|^2 / sigp^2 + |v_k - v_f|^2 / (sigv^2 + Vk + Vf)   (otherwise)

     p_k is object k's detection, v_k the velocity of k's current group, and V
     the filters' velocity variance, so an object whose velocity is still
     unknown (a newcomer) is judged mostly by position. Inside its own group an
     object has no velocity of its own (common fate), so only the distance term
     can tell the model that it has left.

lambda = 0 never merges anything: it is the one-filter-per-object baseline.

Usage:
    julia --project=. scripts/group_tracker.jl <stimulus.json> [--lambda=8] [--sigp=1.2] [--sigv=0.5] [--delta=1] [--alpha=0.1]
        prints scores and writes <basename>_group_tracker_lam<lambda>.mp4
    julia --project=. scripts/group_tracker.jl --sweep <dir with stimulus JSONs> [--out=output/results/sweep.csv]
        runs every stimulus at every lambda in LAMBDAS and writes one CSV row per run
=#

include(joinpath(@__DIR__, "poc_tracking.jl"))   # Kalman filter, Gurobi env, stimulus loader, plotting
using LinearAlgebra, Statistics, Printf

const LAMBDAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)

Base.@kwdef struct GTParams
    lambda::Float64 = 8.0
    delta::Float64 = 1.0        # extra fee for a brand-new group (keeps group labels stable)
    sigp::Float64 = 1.2         # expected spread of positions within a group
    sigv::Float64 = 0.5         # expected spread of velocities within a group
    alpha::Float64 = 0.1        # offset adaptation gain per frame
    q::Float64 = 1.5            # process noise of the group filters
    v0_std::Float64 = 3.0       # velocity prior std of a newly detected object
    vsplit_std::Float64 = 1.0   # velocity std of a group just split off another one
    burn::Float64 = 0.5         # s of per-object filtering before any grouping
end

mutable struct GState
    groups::Dict{Int,Track}     # group id -> filter on the group center
    gid::Vector{Int}            # object track -> group id
    off::Vector{Vector{Float64}}  # object track -> offset from its group center
    next_id::Int
end

members(st, g) = findall(==(g), st.gid)
velvar(tr::Track) = (tr.P[3, 3] + tr.P[4, 4]) / 2

"Kalman update with the mean of n detections (measurement noise R / n)."
function update_mean!(tr::Track, zbar, n, m)
    S = m.H * tr.P * m.H' + m.R / n
    Kg = tr.P * m.H' / S
    tr.x = tr.x + Kg * (zbar - m.H * tr.x)
    tr.P = (I - Kg * m.H) * tr.P
end

"Move the filter to the centroid of its members so that offsets average to zero."
function recenter!(st, g)
    M = members(st, g)
    isempty(M) && return
    mu = sum(st.off[k] for k in M) / length(M)
    for k in M
        st.off[k] = st.off[k] - mu
    end
    st.groups[g].x[1:2] .+= mu
end

"Assign detections to tracks: every track gets one detection, each detection at most one track."
function assign_rect(C)
    nT, nD = size(C)
    lp = direct_model(Gurobi.Optimizer(GRB_ENV[]))
    set_silent(lp)
    @variable(lp, 0 <= z[1:nT, 1:nD] <= 1)
    @constraint(lp, [k in 1:nT], sum(z[k, :]) == 1)
    @constraint(lp, [j in 1:nD], sum(z[:, j]) <= 1)
    @objective(lp, Min, sum(C .* z))
    optimize!(lp)
    zv = value.(z)
    return [argmax(zv[k, :]) for k in 1:nT]
end

"""
One regrouping step (the facility-location MILP). `Zk[k]` is object k's current
detection. Rewrites st.groups, st.gid and st.off in place.
"""
function regroup!(st::GState, Zk, p::GTParams, m)
    nT = length(st.gid)
    gl = sort(collect(keys(st.groups)))
    # candidate representatives: current groups, then one new group around each object
    fpos = [[st.groups[g].x[1:2] for g in gl]; [Zk[k] for k in 1:nT]]
    fvel = [[st.groups[g].x[3:4] for g in gl]; [st.groups[st.gid[k]].x[3:4] for k in 1:nT]]
    fvar = [[velvar(st.groups[g]) for g in gl]; [velvar(st.groups[st.gid[k]]) for k in 1:nT]]
    fopen = [fill(p.lambda, length(gl)); fill(p.lambda + p.delta, nT)]
    nF = length(fpos)
    c = zeros(nT, nF)
    for k in 1:nT, f in 1:nF
        dpos = sum(abs2, Zk[k] - fpos[f]) / p.sigp^2
        if f <= length(gl) && gl[f] == st.gid[k]
            c[k, f] = dpos                       # inside its own group: no velocity of its own
        else
            g = st.groups[st.gid[k]]
            c[k, f] = dpos + sum(abs2, g.x[3:4] - fvel[f]) / (p.sigv^2 + velvar(g) + fvar[f])
        end
    end
    mdl = direct_model(Gurobi.Optimizer(GRB_ENV[]))
    set_silent(mdl)
    @variable(mdl, 0 <= x[1:nT, 1:nF] <= 1)      # integral at the optimum once y is fixed
    @variable(mdl, y[1:nF], Bin)
    @constraint(mdl, [k in 1:nT], sum(x[k, :]) == 1)
    @constraint(mdl, [k in 1:nT, f in 1:nF], x[k, f] <= y[f])
    @objective(mdl, Min, sum(c .* x) + sum(fopen .* y))
    optimize!(mdl)
    @assert termination_status(mdl) == MOI.OPTIMAL
    xv = value.(x)
    fac = [argmin(f -> (xv[k, f] > 0.5 ? c[k, f] : Inf), 1:nF) for k in 1:nT]

    newgroups = Dict{Int,Track}()
    newgid = similar(st.gid)
    for f in unique(fac)
        M = findall(==(f), fac)
        if f <= length(gl)                                   # an existing group survives
            g = gl[f]
            tr = st.groups[g]
            for k in M
                st.gid[k] == g || (st.off[k] = Zk[k] - tr.x[1:2])
            end
        else                                                 # a new group opens
            g = st.next_id; st.next_id += 1
            ctr = sum(Zk[k] for k in M) / length(M)
            vel = sum(st.groups[st.gid[k]].x[3:4] for k in M) / length(M)
            vv = max(p.vsplit_std^2, maximum(velvar(st.groups[st.gid[k]]) for k in M))
            tr = Track([ctr; vel], Matrix(Diagonal([m.R[1, 1], m.R[2, 2], vv, vv])))
            for k in M
                st.off[k] = Zk[k] - ctr
            end
        end
        newgroups[g] = tr
        newgid[M] .= g
    end
    st.groups = newgroups
    st.gid = newgid
    foreach(g -> recenter!(st, g), keys(st.groups))
    return st
end

"""
Run the group tracker over a stimulus. Returns per-frame records for scoring and
animation: tracks' detections, group ids, group centers, one-step prediction
errors, and src[t][k] = true object followed by track k (scoring only).
"""
function run_group_tracker(s, p::GTParams; noise = 0.03)
    T = length(s.observations)
    dt = s.times[2] - s.times[1]
    m = cv_model(dt, p.q, noise)
    newtrack(z) = Track([z[1], z[2], 0.0, 0.0], Matrix(Diagonal([noise^2, noise^2, p.v0_std^2, p.v0_std^2])))
    Z1 = s.observations[1]
    st = GState(Dict(k => newtrack(Z1[k, :]) for k in 1:size(Z1, 1)), collect(1:size(Z1, 1)),
                [zeros(2) for _ in 1:size(Z1, 1)], size(Z1, 1) + 1)
    src = [copy(s.obs_source[1])]
    rec_z = [[Z1[k, :] for k in 1:size(Z1, 1)]]
    rec_gid = [copy(st.gid)]
    rec_ctr = [Dict(g => tr.x[1:2] for (g, tr) in st.groups)]
    sq_err = Float64[]; err_t = Int[]
    burn = findfirst(>=(p.burn), s.times)
    for t in 2:T
        Z = s.observations[t]
        foreach(tr -> predict!(tr, m), values(st.groups))
        nT = length(st.gid)
        pred = [st.groups[st.gid[k]].x[1:2] + st.off[k] for k in 1:nT]
        C = [sum(abs2, Z[j, :] - pred[k]) for k in 1:nT, j in 1:size(Z, 1)]
        det_of = assign_rect(C)
        srct = [s.obs_source[t][det_of[k]] for k in 1:nT]
        for k in 1:nT                                       # one-step prediction error (scoring only)
            push!(sq_err, sum(abs2, pred[k] - s.positions[t, srct[k], :])); push!(err_t, t)
        end
        Zk = [Z[det_of[k], :] for k in 1:nT]
        for j in setdiff(1:size(Z, 1), det_of)              # births: a new object, alone in a new group
            push!(Zk, Z[j, :]); push!(srct, s.obs_source[t][j]); push!(st.off, zeros(2))
            st.groups[st.next_id] = newtrack(Z[j, :]); push!(st.gid, st.next_id); st.next_id += 1
        end
        for (g, tr) in st.groups
            M = members(st, g)
            any(k -> k <= nT, M) || continue                # a newborn group has no prediction to update
            Mo = filter(<=(nT), M)
            update_mean!(tr, sum(Zk[k] - st.off[k] for k in Mo) / length(Mo), length(Mo), m)
            for k in Mo
                st.off[k] = st.off[k] + p.alpha * (Zk[k] - tr.x[1:2] - st.off[k])
            end
            recenter!(st, g)
        end
        t >= burn && p.lambda > 0 && regroup!(st, Zk, p, m)
        push!(src, srct); push!(rec_z, Zk); push!(rec_gid, copy(st.gid))
        push!(rec_ctr, Dict(g => tr.x[1:2] for (g, tr) in st.groups))
    end
    return (; src, z = rec_z, gid = rec_gid, ctr = rec_ctr, sq_err, err_t, burn)
end

# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

"""
Seconds from the event until the model first holds the event object in a group
with none of its true group-mates (defector), or none of the group it appeared
next to (newcomer), for at least `hold` frames. 0 = noticed at once; Inf = never.
"""
function event_delay(r, s, ev; hold = 5)
    obj = Int(ev.object)
    mates = ev.kind == "defector" ? [i for i in eachindex(s.group_of) if s.group_of[i] == s.group_of[obj] && i != obj] :
                                    [i for i in eachindex(s.group_of) if s.group_of[i] == 1]
    tE = findfirst(>=(ev.t_event - 1e-9), s.times)
    T = length(r.gid)
    apart = falses(T)
    for t in tE:T
        k = findfirst(==(obj), r.src[t])
        k === nothing && continue
        g = r.gid[t][k]
        apart[t] = !any(j -> r.src[t][j] in mates && r.gid[t][j] == g, eachindex(r.gid[t]))
    end
    for t in tE:T-hold+1
        all(apart[t:t+hold-1]) && return s.times[t] - s.times[tE]
    end
    return Inf
end

function score(r, s)
    keep = r.err_t .>= r.burn
    ngroups = [length(unique(g)) for g in r.gid[r.burn:end]]
    nobj = [length(g) for g in r.gid[r.burn:end]]
    return (mean_groups = mean(ngroups), filter_ratio = mean(ngroups ./ nobj),
            pred_rmse = sqrt(mean(r.sq_err[keep]) / 2))
end

# ---------------------------------------------------------------------------
# Animation: ground truth vs the group tracker
# ---------------------------------------------------------------------------

function animate_groups(r, s, path; lambda)
    T = length(r.gid)
    palette = Makie.wong_colors()
    colr(k) = palette[mod1(k, length(palette))]
    # Each frame, a model group takes the color of the true group most of its members
    # belong to; if a larger model group already took that color, it gets an extra color.
    G = maximum(s.group_of)
    function frame_colors(t)
        gt, st = r.gid[t], r.src[t]
        claimed = Set{Int}(); col = Dict{Int,Int}()
        for g in sort(unique(gt), by = g -> (-count(==(g), gt), g))
            tg = [s.group_of[st[k]] for k in eachindex(gt) if gt[k] == g]
            maj = argmax(c -> count(==(c), tg), unique(tg))
            col[g] = maj in claimed ? G + 1 + mod(g, 3) : maj
            push!(claimed, col[g])
        end
        return [colr(col[g]) for g in gt]
    end
    hw, hh = s.width / 2, s.height / 2
    frame = Observable(1)
    fig = Figure(size = (1200, 640))
    Label(fig[0, 1:2], @lift(@sprintf("t = %.2f s     price per group λ = %g     groups held: %d     objects: %d",
          s.times[$frame], lambda, length(unique(r.gid[$frame])), length(r.gid[$frame]))), fontsize = 18)
    ax_kw = (aspect = DataAspect(), limits = (-hw, hw, -hh, hh),
             xticklabelsvisible = false, yticklabelsvisible = false, xticksvisible = false,
             yticksvisible = false, xgridvisible = false, ygridvisible = false)
    ax1 = Axis(fig[1, 1]; title = "Ground truth (color = true group)", ax_kw...)
    ax2 = Axis(fig[1, 2]; title = "Group tracker (color = group; ring = one filter)", ax_kw...)
    truth = @lift begin
        ids = r.src[$frame]
        Point2f.(s.positions[$frame, ids, 1], s.positions[$frame, ids, 2])
    end
    scatter!(ax1, truth, color = @lift([colr(s.group_of[i]) for i in r.src[$frame]]),
             markersize = 14, strokecolor = :black, strokewidth = 0.8)
    pts = @lift Point2f.(first.(r.z[$frame]), last.(r.z[$frame]))
    segs = @lift begin
        out = Point2f[]
        for (k, z) in enumerate(r.z[$frame])
            c = r.ctr[$frame][r.gid[$frame][k]]
            push!(out, Point2f(z...), Point2f(c...))
        end
        out
    end
    linesegments!(ax2, segs, color = (:black, 0.35), linewidth = 1.2)
    scatter!(ax2, pts, color = @lift(frame_colors($frame)),
             markersize = 14, strokecolor = :black, strokewidth = 0.8)
    rings = @lift [Point2f(c...) for c in values(r.ctr[$frame])]
    scatter!(ax2, rings, color = :transparent, markersize = 30, strokecolor = :black, strokewidth = 2)
    record(fig, path, 1:T; framerate = s.fps) do t
        frame[] = t
    end
    return path
end

# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

function parse_opts(args)
    opt = Dict{String,String}()
    for a in args
        mm = match(r"^--(\w+)=(.+)$", a)
        mm !== nothing && (opt[mm[1]] = mm[2])
    end
    return opt
end

function setup_gurobi()
    lic = normpath(joinpath(@__DIR__, "..", "..", "..", "gurobi.lic"))
    haskey(ENV, "GRB_LICENSE_FILE") || (isfile(lic) && (ENV["GRB_LICENSE_FILE"] = lic))
    GRB_ENV[] = Gurobi.Env()
end

params_from(opt; lambda) = GTParams(; lambda,
    sigp = parse(Float64, get(opt, "sigp", "1.2")), sigv = parse(Float64, get(opt, "sigv", "0.5")),
    delta = parse(Float64, get(opt, "delta", "1.0")), alpha = parse(Float64, get(opt, "alpha", "0.1")))

function noise_of(path)
    d = JSON3.read(read(path, String))
    ev = haskey(d, :event) ? d.event : nothing
    return Float64(d.config.observation.noise_std), ev
end

function sweep(dir, out, opt)
    files = sort(filter(f -> endswith(f, ".json"), readdir(dir; join = true)))
    mkpath(dirname(out))
    open(out, "w") do io
        println(io, "stimulus,kind,dv,seed,lambda,mean_groups,filter_ratio,pred_rmse,delay_s")
        for f in files
            s = load_stimulus(f)
            noise, ev = noise_of(f)
            for lam in LAMBDAS
                r = run_group_tracker(s, params_from(opt; lambda = lam); noise)
                sc = score(r, s)
                delay = ev === nothing ? NaN : event_delay(r, s, ev)
                kind, dv = ev === nothing ? ("none", NaN) : (ev.kind, ev.dv)
                seed = JSON3.read(read(f, String)).seed
                @printf(io, "%s,%s,%g,%d,%g,%.3f,%.4f,%.4f,%.4f\n", basename(f), kind, dv, seed, lam,
                        sc.mean_groups, sc.filter_ratio, sc.pred_rmse, delay)
            end
            println("  done ", basename(f))
        end
    end
    println("wrote $out")
end

function main_group(args = ARGS)
    opt = parse_opts(args)
    setup_gurobi()
    pos = filter(a -> !startswith(a, "--"), args)
    if "--sweep" in args
        sweep(pos[1], get(opt, "out", joinpath(@__DIR__, "..", "output", "results", "sweep.csv")), opt)
        return
    end
    path = pos[1]
    lam = parse(Float64, get(opt, "lambda", "8"))
    s = load_stimulus(path)
    noise, ev = noise_of(path)
    r = run_group_tracker(s, params_from(opt; lambda = lam); noise)
    sc = score(r, s)
    @printf("λ = %g: mean groups %.2f, filters per object %.3f, one-step prediction RMSE %.4f per axis\n",
            lam, sc.mean_groups, sc.filter_ratio, sc.pred_rmse)
    ev === nothing || @printf("%s event: delay %.3f s\n", ev.kind, event_delay(r, s, ev))
    mp4 = replace(path, r"\.json$" => "") * "_group_tracker_lam$(lam).mp4"
    animate_groups(r, s, mp4; lambda = lam)
    println("wrote $mp4")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main_group()
