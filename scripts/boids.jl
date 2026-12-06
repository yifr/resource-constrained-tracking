#=
A murmuration-like flock whose splits emerge from the dynamics (nothing is imposed).

Birds (2D) steer by boids rules with TOPOLOGICAL neighbors: each bird aligns with and
moves toward its K_NEIGH nearest birds (starlings interact with ~7 nearest neighbors
regardless of distance; Ballerini et al. 2008, PNAS). Plus: short-range separation, speed
relaxing toward SPEED, steering noise, and a weak pull toward a roost so the flock wheels.
Birds start scattered and the flock self-organizes during an unrecorded burn-in.

Events (at T_EVENT):
  :predator  a predator crosses the flock's path at `offset` (in flock radii) from its
             center; birds within R_FEAR flee. Fleeing spreads through alignment, and the
             flock may tear into pieces, re-merge, or shed stragglers.
  :free      no event: the flock just flies (and wheels around the roost); any split or
             merge comes from its own noisy dynamics. `offset` sets the steering noise.
  :startle   one bird at the edge of the flock is startled and flees from the flock
             center for STARTLE_DUR seconds with strength `offset` x W_STARTLE; it may or
             may not rejoin.

Ground truth comes from the outcome, not the setup:
  label          connected components at the end of the trial of the graph that links birds
                 closer than R_LINK (birds that can reach each other through chains of near
                 birds are one flock)
  split_time     first time after T_EVENT from which no two birds of different final
                 components are within R_LINK (NaN if the flock ends whole)
=#

using Random, LinearAlgebra, Statistics

const K_NEIGH = 7
const R_SEP = 0.7
const W_SEP, W_ALI, W_COH = 4.0, 2.5, 0.6
const W_SPEED, SPEED = 2.0, 3.0
const W_ROOST = 0.04
const NOISE = 5.0
const R_FEAR, W_FEAR = 4.0, 30.0
const PRED_SPEED = 7.0
const STARTLE_DUR, W_STARTLE = 1.5, 12.0
const R_LINK = 2.0
const DT = 0.04
const BURN_IN = 4.0
const T_EVENT = 3.0

function components(pos, r)
    N = length(pos)
    lab = zeros(Int, N)
    k = 0
    for s in 1:N
        lab[s] == 0 || continue
        k += 1
        stack = [s]
        lab[s] = k
        while !isempty(stack)
            i = pop!(stack)
            for j in 1:N
                if lab[j] == 0 && norm(pos[i] - pos[j]) < r
                    lab[j] = k
                    push!(stack, j)
                end
            end
        end
    end
    return lab
end

function step!(pos, vel, rng; pred = nothing, startle = nothing, startle_gain = 1.0, noise = NOISE)
    N = length(pos)
    acc = [zeros(2) for _ in 1:N]
    cen = mean(pos)
    for i in 1:N
        d = [norm(pos[j] - pos[i]) for j in 1:N]
        d[i] = Inf
        nb = partialsortperm(d, 1:K_NEIGH)
        sep = sum(((pos[i] - pos[j]) / max(d[j], 0.05)^2 for j in 1:N if d[j] < R_SEP); init = zeros(2))
        ali = mean(vel[j] for j in nb) - vel[i]
        coh = mean(pos[j] for j in nb) - pos[i]
        s = norm(vel[i])
        acc[i] .+= W_SEP .* sep .+ W_ALI .* ali .+ W_COH .* coh .+ W_ROOST .* (-pos[i]) .+
                   W_SPEED .* (SPEED - s) .* vel[i] ./ s .+ noise .* randn(rng, 2)
        if pred !== nothing
            dp = pos[i] - pred
            dd = norm(dp)
            dd < R_FEAR && (acc[i] .+= W_FEAR .* (1 - dd / R_FEAR) .* dp ./ dd)
        end
        if startle !== nothing && i == startle
            away = pos[i] - cen
            acc[i] .+= startle_gain * W_STARTLE .* away ./ norm(away)
        end
    end
    for i in 1:N
        vel[i] .+= DT .* acc[i]
        pos[i] .+= DT .* vel[i]
    end
end

"""
Simulate one trial. Only trials whose flock is a single connected group (graph with
R_LINK) from the start of recording until the event are accepted; otherwise the same
seed is retried with fresh randomness (up to 50 attempts). So every split is caused by
the event, not left over from the random start.
"""
function simulate_boids(; kind = :predator, offset = 0.0, N = 50, T = 12.0, seed = 1)
    for attempt in 0:49
        r = _simulate(; kind, offset, N, T, rng = MersenneTwister(1000 * seed + attempt))
        r === nothing || return merge(r, (seed = seed, attempt = attempt))
    end
    error("no flock stayed whole until the event for seed $seed")
end

"Scattered birds that self-organize into a flock during the burn-in."
function init_flock(rng, N; noise = NOISE)
    pos = [6 .* sqrt(rand(rng)) .* [cos(a), sin(a)] .+ [0.0, 15.0] for a in 2π .* rand(rng, N)]
    vel = [SPEED .* [1.0, 0.0] .+ 0.8 .* randn(rng, 2) for _ in 1:N]
    for _ in 1:round(Int, BURN_IN / DT)
        step!(pos, vel, rng; noise)
    end
    return pos, vel
end

function _simulate(; kind, offset, N, T, rng)
    noise = kind == :free ? offset : NOISE
    pos, vel = init_flock(rng, N; noise)
    nT = round(Int, T / DT) + 1
    P, V = zeros(nT, N, 2), zeros(nT, N, 2)
    PRED = fill(NaN, nT, 2)
    pred, pvel, startle_bird = nothing, nothing, 0
    for f in 1:nT
        t = (f - 1) * DT
        if kind != :free && f == round(Int, T_EVENT / DT) + 1
            cen, head = mean(pos), normalize(mean(vel))
            radius = maximum(norm(p - cen) for p in pos)
            perp = [-head[2], head[1]]
            if kind == :predator
                # crosses the flock's path from the side. It reaches the flock's path where the
                # flock center will be after the predator's approach, shifted `offset` radii
                # along the heading (offset 0: through the middle; larger: clips the front)
                approach = radius + 8
                aim = cen .+ head .* (SPEED * approach / PRED_SPEED) .+ offset * radius .* head
                pvel = perp .* PRED_SPEED
                pred = aim .- perp .* approach
            else
                startle_bird = argmax([norm(p - cen) for p in pos])
            end
        end
        for i in 1:N
            P[f, i, :] = pos[i]
            V[f, i, :] = vel[i]
        end
        # reject trials whose flock is not one connected group before the event
        if t <= (kind == :free ? 0.0 : T_EVENT) && f % 5 == 1 && maximum(components(pos, R_LINK)) > 1
            return nothing
        end
        pred !== nothing && (PRED[f, :] = pred)
        st = kind == :startle && t >= T_EVENT && t < T_EVENT + STARTLE_DUR ? startle_bird : nothing
        step!(pos, vel, rng; pred = pred, startle = st, startle_gain = offset, noise)
        pred !== nothing && (pred = pred .+ DT .* pvel)
    end
    label = components([P[nT, i, :] for i in 1:N], R_LINK)
    # physical split time: from then on, no near pair spans two final components
    cross(f) = any(label[i] != label[j] && norm(P[f, i, :] - P[f, j, :]) < R_LINK for i in 1:N for j in i+1:N)
    split_time = NaN
    if maximum(label) > 1
        last_cross = findlast(f -> cross(f), 1:nT)
        split_time = last_cross === nothing ? (kind == :free ? 0.0 : T_EVENT) : last_cross * DT
    end
    sizes = sort([count(==(k), label) for k in 1:maximum(label)]; rev = true)
    return (P = P, V = V, PRED = PRED, label = label, sizes = sizes, dt = DT,
            t_event = kind == :free ? 0.0 : T_EVENT,
            split_time = split_time, kind = kind, offset = offset)
end
