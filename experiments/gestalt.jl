#=
Classic Gestalt grouping displays, grouped by facility location (src/Grouping.jl) with the
same price for every display. Each cue enters only through the cost of a hop between two items:

    hop length (in units of the display's smallest spacing)
  + W_FEAT if the two items differ in color or shape                  (similarity)
  + W_REG per region outline the hop crosses; the length is scaled by
    SHRINK when both items share a region                              (common region)
  = 0 if a drawn line joins the two items                              (connectedness)

and c_ij = g_ij^2, where g_ij is the largest-hop distance (minimax path) over these hops.

Usage: julia --project=. experiments/gestalt.jl
Writes output/gestalt/displays.json; draw with python3 figures/gestalt_figures.py.
=#
include(joinpath(@__DIR__, "..", "src", "Grouping.jl"))
using .Grouping, JSON3, LinearAlgebra

const LAMBDA, W_FEAT, W_REG, SHRINK = 1.5, 1.0, 1.0, 0.5

# ---------- displays (items as rows of P) ----------
lattice(nr, nc, dx, dy) = [[i * dx, -j * dy] for j in 0:nr-1 for i in 0:nc-1]

"Eight dots in a row with gaps alternating wide (1.9) and short (1.0), starting wide."
strip(y) = [[x, y] for x in cumsum([0.0; repeat([1.9, 1.0], 4)[1:7]])]

inside(p, (c, ab)) = sum(((p .- c) ./ ab) .^ 2) < 1

function hops(P; feat = nothing, lines = [], regions = [])
    N = length(P)
    D = [norm(P[i] - P[j]) for i in 1:N, j in 1:N]
    D ./= minimum(D[D .> 0])
    H = copy(D)
    if feat !== nothing
        H .+= W_FEAT .* (feat .!= feat')
    end
    if !isempty(regions)
        In = [inside(p, r) for p in P, r in regions]                    # items x regions
        shared = [any(In[i, :] .& In[j, :]) for i in 1:N, j in 1:N]
        crossed = [count(In[i, :] .!= In[j, :]) for i in 1:N, j in 1:N]
        H .= ifelse.(shared, SHRINK .* D, D) .+ W_REG .* crossed
    end
    for (i, j) in lines
        H[i, j] = H[j, i] = 0.0
    end
    H[diagind(H)] .= 0
    return H
end

function group(P; kw...)
    sol = facility(minimax(hops(P; kw...)) .^ 2; lambda = LAMBDA)
    return [findfirst(==(g), sol.reps) for g in sol.group]   # group index per item
end

function main()
    grid = lattice(5, 5, 1.0, 1.0)
    color = [j % 2 for j in 0:4 for i in 0:4]        # rows alternate color
    shape = [i % 2 for j in 0:4 for i in 0:4]        # columns alternate shape
    pairs = [(k, k + 1) for k in 1:2:7]              # the wide gaps
    s2 = strip(-4.4)
    regions = [((s2[i] + s2[j]) / 2, [1.35, 0.55]) for (i, j) in pairs]

    displays = [
        (name = "proximity", P = lattice(5, 5, 1.0, 1.7), kw = (;)),
        (name = "color",     P = grid,          kw = (feat = color,)),
        (name = "shape",     P = grid,          kw = (feat = shape,)),
        (name = "spacing",   P = strip(0.0),    kw = (;)),
        (name = "lines",     P = strip(-2.2),   kw = (lines = pairs,)),
        (name = "regions",   P = s2,            kw = (regions = regions,)),
    ]
    out = map(displays) do d
        g = group(d.P; d.kw...)
        println(rpad(d.name, 10), maximum(g), " groups")
        (name = d.name, P = d.P, group = g, feat = get(d.kw, :feat, nothing),
         lines = get(d.kw, :lines, []), regions = [(c = c, ab = ab) for (c, ab) in get(d.kw, :regions, [])])
    end
    dir = joinpath(Grouping.ROOT, "output", "gestalt")
    mkpath(dir)
    open(joinpath(dir, "displays.json"), "w") do f
        JSON3.write(f, (lambda = LAMBDA, displays = out))
    end
    println("wrote ", joinpath(dir, "displays.json"))
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
