module Aggregate

using Statistics

include("StdDev.jl")
include("extractors.jl")
include("composers.jl")
include("hierarchical_sum.jl")

export EXTRACTORS, COMPOSERS, hierarchical_sum
export HierarchicalPlan, HierarchicalBuffers, build_hierarchical_plan, hierarchical_sum_chunk!

end # module Aggregate
