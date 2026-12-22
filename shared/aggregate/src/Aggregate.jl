module Aggregate

using Statistics

include("StdDev.jl")
include("extractors.jl")
include("composers.jl")
include("hierarchical_sum.jl")

export EXTRACTORS, COMPOSERS, hierarchical_sum

end # module Aggregate
