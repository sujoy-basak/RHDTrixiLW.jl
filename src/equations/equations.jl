import TrixiLW: boundary_condition_outflow

using TrixiLW.Trixi: AbstractEquations

#Is it a right approach?
function cons2prim_with_log(u, equations)
   return nothing
end

# Supersonic outflow boundary condition.
# Calculate the boundary flux entirely from the internal solution state. Analogous to supersonic inflow
# except all the solution state values are set from the internal solution as everything leaves the domain
@inline function boundary_condition_outflow(U_inner, f_inner, u_inner,
   outer_cache,
   normal_direction::AbstractVector, x, t, dt,
   surface_flux_function, equations::AbstractEquations{2, 4},
   dg, time_discretization , scaling_factor = 1)

   flux = Trixi.flux(u_inner, normal_direction, equations)

   return flux
end
