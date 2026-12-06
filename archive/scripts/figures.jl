#=
Figures for the report and slides, from the sweep CSVs written by group_tracker.jl.

    julia --project=. scripts/figures.jl

Reads  output/results/events_sweep.csv and output/results/scenes_sweep.csv
Writes output/figures/{savings_frontier,defector_delay,newcomer_delay}.png

No titles: axis labels and direct labels carry the meaning; takeaways go in captions.

The dashed "prediction" curves use the price-interval argument: an object is put in
a group of its own once its cost of staying, |p_i - centroid|^2 / sigp^2, passes the
price of a new group (lambda + delta). For a member at offset o from the others'
centroid that moves away at speed dv, in a group of n:
    p_i - centroid = (1 - 1/n) * (o + dv * t * e)
First-pass derivation: it ignores the change in the other members' costs.
=#

using CairoMakie, Statistics, Printf

const SIGP, DELTA = 1.2, 1.0
const INK, INK2, GRID = colorant"#1f1f1f", colorant"#6b6b6b", colorant"#e6e6e6"
const RAMP = [colorant"#84b9f3", colorant"#338ced", colorant"#1b64be", colorant"#0e3d7e"]  # ordinal blue, low to high dv
const S1, S2 = colorant"#257de0", colorant"#f47230"

function read_csv(path)
    lines = readlines(path)
    hdr = split(lines[1], ",")
    rows = [Dict(zip(hdr, split(l, ","))) for l in lines[2:end]]
    num(x) = x == "Inf" ? Inf : x == "NaN" ? NaN : parse(Float64, x)
    return [Dict(k => (k in ("stimulus", "kind") ? v : num(v)) for (k, v) in r) for r in rows]
end

"Predicted delay (s): first t >= 0 with (1-1/n)^2 |o + dv t e|^2 / sigp^2 > lambda + delta."
function predicted_delay(lambda, dv; o = (0.5, 0.5), n = 4, absorb_cost = 0.0)
    lambda <= absorb_cost && return 0.0              # never joined the group: noticed at once
    k = (1 - 1 / n)
    r2 = SIGP^2 * (lambda + DELTA) / k^2               # squared distance (before shrink) that triggers the split
    perp2 = o[1]^2
    r2 <= perp2 + o[2]^2 && return 0.0
    return (sqrt(r2 - perp2) - o[2]) / dv
end

base_theme() = Theme(fontsize = 15, textcolor = INK,
    Axis = (xgridcolor = GRID, ygridcolor = GRID, xminorgridvisible = false, leftspinecolor = INK2,
            bottomspinecolor = INK2, xtickcolor = INK2, ytickcolor = INK2, topspinevisible = false,
            rightspinevisible = false, xlabelcolor = INK, ylabelcolor = INK))

function delay_figure(rows, kind, path; ylabel, n, o, absorb_cost, tmax, label_at, label_side = :right)
    R = filter(r -> r["kind"] == kind && r["lambda"] > 0, rows)
    dvs = sort(unique(r["dv"] for r in R))
    lams = sort(unique(r["lambda"] for r in R))
    fig = Figure(size = (720, 460))
    xlo = label_side == :left ? lams[1] / 2.2 : lams[1] / 1.25
    ax = Axis(fig[1, 1]; xscale = log2, xlabel = "price per group, λ (log scale)", ylabel,
              xticks = (lams, [@sprintf("%g", l) for l in lams]),
              limits = ((xlo, lams[end] * 1.25), (-0.05, tmax + 0.2)))
    hlines!(ax, [tmax], color = INK2, linestyle = :dot, linewidth = 1)
    text!(ax, lams[end], tmax; text = "end of trial: never noticed", color = INK2, fontsize = 12,
          align = (:right, :bottom), offset = (0, 3))
    lamfine = exp2.(range(log2(lams[1]), log2(lams[end]), length = 200))
    for (i, dv) in enumerate(dvs)
        c = RAMP[i]
        pred = [min(predicted_delay(l, dv; o, n, absorb_cost), tmax) for l in lamfine]
        lines!(ax, lamfine, pred, color = (c, 0.9), linewidth = 1.5, linestyle = :dash)
        mid, lo, hi = Float64[], Float64[], Float64[]
        for l in lams
            d = [min(r["delay_s"], tmax) for r in R if r["dv"] == dv && r["lambda"] == l]
            push!(mid, median(d)); push!(lo, minimum(d)); push!(hi, maximum(d))
        end
        rangebars!(ax, lams, lo, hi, color = c, whiskerwidth = 6, linewidth = 1.5)
        scatterlines!(ax, lams, mid, color = c, markercolor = c, markersize = 10, linewidth = 2,
                      strokecolor = :white, strokewidth = 2)
        j = findfirst(==(label_at), lams)
        text!(ax, lams[j], mid[j]; text = "Δv = $(dv)", color = INK, fontsize = 13,
              align = label_side == :left ? (:right, :center) : (:left, :center),
              offset = label_side == :left ? (-10, 0) : (10, 0))
    end
    elems = [[LineElement(color = INK2, linewidth = 2), MarkerElement(marker = :circle, color = INK2, markersize = 10)],
             LineElement(color = INK2, linestyle = :dash, linewidth = 1.5)]
    Legend(fig[1, 1], elems, ["simulation (median, range over 5 seeds)", "price-interval prediction"];
           tellwidth = false, tellheight = false, halign = :right, valign = :bottom, margin = (10, 10, 10, 10),
           framevisible = false, labelsize = 12)
    save(path, fig; px_per_unit = 2)
    return path
end

function savings_figure(rows, path)
    R = filter(r -> r["kind"] == "none", rows)
    fig = Figure(size = (720, 460))
    ax = Axis(fig[1, 1]; xlabel = "filters kept per object (1 = one filter per object)",
              ylabel = "one-step prediction error (RMSE per axis)", limits = ((0, 1.05), (0, nothing)))
    for (i, stim) in enumerate(sort(unique(r["stimulus"] for r in R)))
        Rs = sort(filter(r -> r["stimulus"] == stim, R), by = r -> r["lambda"])
        x = [r["filter_ratio"] for r in Rs]; y = [r["pred_rmse"] for r in Rs]
        c = (S1, S2)[i]
        scatterlines!(ax, x, y, color = c, markercolor = c, markersize = 10, linewidth = 2,
                      strokecolor = :white, strokewidth = 2)
        nobj = round(Int, Rs[1]["mean_groups"] / Rs[1]["filter_ratio"])
        text!(ax, x[end], y[end]; text = "scene with $nobj objects", color = c == S1 ? INK : INK, fontsize = 13,
              align = (:left, :center), offset = (10, 0))
        i == 2 || continue
        for r in Rs
            r["lambda"] in (0.0, 1.0, 4.0, 32.0, 64.0) || continue
            text!(ax, r["filter_ratio"], r["pred_rmse"]; text = @sprintf("λ=%g", r["lambda"]),
                  color = INK2, fontsize = 11, align = (:left, :bottom), offset = (6, 4))
        end
    end
    save(path, fig; px_per_unit = 2)
    return path
end

function main()
    root = joinpath(@__DIR__, "..", "output")
    out = joinpath(root, "figures"); mkpath(out)
    set_theme!(base_theme())
    ev = read_csv(joinpath(root, "results", "events_sweep.csv"))
    tmax = 4.0 - 1.5
    println(delay_figure(ev, "defector", joinpath(out, "defector_delay.png");
        ylabel = "time until the leaving object gets its own group (s)", n = 4, o = (0.5, 0.5),
        absorb_cost = 0.0, tmax, label_at = 1.0, label_side = :left))
    # newcomer: when it appears it joins group A only if that is cheaper than keeping its own
    # group, i.e. if lambda exceeds its cost under A: distance to A's centroid, plus the velocity
    # mismatch (A moves at 2.5; the newcomer's velocity is still unknown, prior variance 3^2)
    absorb = sum(abs2, (1.1, 1.1)) / SIGP^2 + 2.5^2 / (0.5^2 + 3.0^2)
    println(delay_figure(ev, "newcomer", joinpath(out, "newcomer_delay.png");
        ylabel = "time until the new object gets its own group (s)", n = 5, o = (1.1, 1.1),
        absorb_cost = absorb, tmax, label_at = 4.0))
    sc = joinpath(root, "results", "scenes_sweep.csv")
    isfile(sc) && println(savings_figure(read_csv(sc), joinpath(out, "savings_frontier.png")))
end

main()
