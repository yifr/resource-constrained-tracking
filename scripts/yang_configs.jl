#=
Dump every configuration (A = mismatch to group representatives, B = group-to-supergroup
mismatch, n1/n2 = number of groups/supergroups, cls = interpretation) for every Exp 1 trial,
so the cost landscape can be drawn in Python (scripts/landscape_figures.py).

Usage: julia --project=. scripts/yang_configs.jl
Writes output/analysis/yang_configs.json.
=#
include(joinpath(@__DIR__, "structure_fl.jl"))

exp1 = copy(JSON3.read(read(joinpath(ROOT, "data", "yang2021", "exp1.json"), String)))
out = map(exp1) do r
    cfg = configurations(mismatch(evidence(r, :innovation)))
    (A = [x.A for x in cfg], B = [x.B for x in cfg], n1 = [x.n1 for x in cfg],
     n2 = [x.n2 for x in cfg], cls = [x.cls for x in cfg])
end
open(joinpath(ROOT, "output", "analysis", "yang_configs.json"), "w") do f
    JSON3.write(f, out)
end
println("wrote ", length(out), " trials")
