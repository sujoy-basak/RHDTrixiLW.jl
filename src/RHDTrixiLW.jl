module RHDTrixiLW

using TrixiLW

include("equations/equations.jl")
include("equations/relativistic_hydrodynamics_2d.jl")

include("solvers/dgsem_p4est/dg_2d.jl")
include("solvers/dgsem_structured/dg_2d.jl")
include("solvers/dgsem_tree/dg_2d.jl")

include("solvers/adjust.jl")
include("solvers/indicators.jl")

end # module RHDTrixiLW
