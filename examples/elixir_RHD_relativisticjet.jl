using TrixiLW
using TrixiLW.Trixi
using RHDTrixiLW

TrixiLW.Enzyme.API.strictAliasing!(false)

#-------------------------------------------------------------------------------
# Physical Parameters and Equation of State
#-------------------------------------------------------------------------------

gamma = 5 / 3

eos = RHDTrixiLW.RC_EOS()
adjust_flux_arg = 0 # 1: Scale the flux arguments; 0: No scaling (preferably with AD)

equations = RHDTrixiLW.RHDEquations2D(eos, adjust_flux_arg)


#-------------------------------------------------------------------------------
# Initial Condition
#-------------------------------------------------------------------------------

function reljet(x_, t, equations::RHDTrixiLW.RHDEquations2D)
    rho = 1.0
    vx  = 0.0
    vy  = 0.0
    p   = 0.0328436

    prim = (rho, vx, vy, p)

    U = prim2cons(prim, equations)

    return U
end

initial_condition = reljet

polydeg = 4

tspan = (0.0, 30.0)


#-------------------------------------------------------------------------------
# Boundary Conditions
#-------------------------------------------------------------------------------

function reljet_bv(x_, t, equations::RHDTrixiLW.RHDEquations2D)

    x = x_[1]
    y = x_[2]

   if abs(x) <= 0.5 && y <= 1.0e-6
      rho = 0.01
      vx  = 0.0
      vy  = 0.9999999
   else
      rho = 1.0
      vx  = 0.0
      vy  = 0.0
   end
   p   = 0.0328436

    prim = (rho, vx, vy, p)

    U = prim2cons(prim, equations)

    return U
end

@inline function boundary_condition_bottom(U_inner, f_inner, u_inner,
                                                      outer_cache,
                                                      normal_direction::AbstractVector, x,
                                                      t, dt,
                                                      surface_flux_function,
                                                      equations::RHDTrixiLW.RHDEquations2D,
                                                      dg, time_discretization,
                                                      scaling_factor = 1)

    # Compute the primitive variables
   rho_in, v_normal_in, v_tangent_in, p_in = cons2prim(u_inner, equations)

   rho_out, v_normal_out, v_tangent_out, p_out = cons2prim(reljet_bv(x, t, equations), equations)

   prim = SVector(rho_out, v_normal_out, v_tangent_out, p_in)
   u_boundary = prim2cons(prim, equations)

   return flux(u_boundary, normal_direction, equations)
end


@inline function boundary_condition_mixedflow(
    U_inner, F_inner, u_inner,
    outer_cache,
    normal_direction::AbstractVector, x, t, dt,
    surface_flux_function,
    equations::RHDTrixiLW.RHDEquations2D,
    dg, time_discretization, scaling_factor = 1
)
    # This would be for the general case where we need to check the magnitude
    # of the local Mach number
    norm_ = Trixi.norm(normal_direction)

    # Normalize the vector without using `normalize` since we need to
    # multiply by the `norm_` later
    normal = normal_direction / norm_

    # Rotate the internal solution state to x direction
    u_local = Trixi.rotate_to_x(u_inner, normal, equations)

    # Compute the primitive variables
    rho_in, v_normal_in, v_tangent_in, p_in = cons2prim(u_local, equations)

    (eig1, eig2, eig3, eig4) = RHDTrixiLW.eigenvalues(
        equations, 1, rho_in, v_normal_in, v_tangent_in, p_in
    )

    # Compute the external state from the initial condition
    u_bdry = cons2prim(reljet_bv(x, t, equations), equations)

    rho_out, v_normal_out, v_tangent_out, p_out = Trixi.rotate_to_x(
        u_bdry, normal, equations
    )

   if eig1 < 0.0 && eig2 >= 0.0 && eig4 > 0.0 # mixed_outflow
      prim = SVector(rho_in, v_normal_in, v_tangent_in, p_out)

   elseif eig1 < 0.0 && eig2 < 0.0 && eig4 < 0.0 # pure inflow
      prim = SVector(rho_out, v_normal_out, v_tangent_out, p_out)

   elseif eig1 < 0.0 && eig2 < 0.0 && eig4 > 0.0 # mixed inflow
      prim = SVector(rho_out, v_normal_out, v_tangent_out, p_in)

   else
      prim = SVector(rho_in, v_normal_in, v_tangent_in, p_in)
   end

    u_boundary = prim2cons(prim, equations)
    u_surface = Trixi.rotate_from_x(u_boundary, normal, equations)

    # Compute the flux using the appropriate mixture of internal/external
    # solution states
    return flux(u_surface, normal_direction, equations)
end

boundary_conditions = Dict(
    :y_neg => boundary_condition_bottom,
    :y_pos => boundary_condition_mixedflow,
    :x_neg => boundary_condition_mixedflow,
    :x_pos => boundary_condition_mixedflow
)


#-------------------------------------------------------------------------------
# Mesh and Mapping
#-------------------------------------------------------------------------------

coordinates_min = (-16.0, 0.0)
coordinates_max = ( 16.0, 34.0)
trees_per_dimension = (1, 1)

# Create P4estMesh (with 8 x 8 trees and 16 x 16 elements (because level = 1))
mesh = P4estMesh(
    trees_per_dimension,
    polydeg = 1,
    coordinates_min = coordinates_min,
    coordinates_max = coordinates_max,
    initial_refinement_level = 8,
    periodicity = (false, false)
)


#-------------------------------------------------------------------------------
# Discretization
#-------------------------------------------------------------------------------

surface_flux = flux_lax_friedrichs

basis = LobattoLegendreBasis(polydeg)

shock_indicator = IndicatorHennemannGassner(
    equations,
    basis,
    alpha_max = 1.0,
    alpha_min = 0.001,
    alpha_smooth = true,
    variable = RHDTrixiLW.density_lorentzfactor_pressure
)

volume_integral = TrixiLW.VolumeIntegralFRShockCapturing(
    shock_indicator;
    volume_flux_fv = surface_flux,
    volume_integralFR = TrixiLW.VolumeIntegralFR(TrixiLW.LWADEnzyme())
)

solver = DGSEM(
    polydeg = polydeg,
    surface_flux = surface_flux,
    volume_integral = volume_integral
)

semi = TrixiLW.SemidiscretizationHyperbolic(
    mesh,
    get_time_discretization(solver),
    equations,
    initial_condition,
    solver,
    boundary_conditions = boundary_conditions
)

lw_update = TrixiLW.semidiscretize(
    semi,
    get_time_discretization(solver),
    tspan
)


#-------------------------------------------------------------------------------
# Callbacks
#-------------------------------------------------------------------------------

summary_callback = SummaryCallback()

analysis_interval = 200

analysis_callback = AnalysisCallback(
    semi,
    interval = analysis_interval
)

alive_callback = AliveCallback(
    analysis_interval = 10
)


#-------------------------------------------------------------------------------
# Output and Solution Saving
#-------------------------------------------------------------------------------

output_dir = "out_Relativisticjet"

if isdir(output_dir)
    rm(output_dir; recursive = true)
end

mkpath(output_dir)

# Save this script itself
this_script = @__FILE__

script_basename = basename(this_script)

destination = joinpath(output_dir, script_basename)

cp(this_script, destination; force = true)


save_solution = SaveSolutionCallback(
    interval = 4000,
    save_initial_solution = true,
    save_final_solution = true,
    solution_variables = RHDTrixiLW.cons2prim,
    output_directory = output_dir
)


#-------------------------------------------------------------------------------
# Adaptive Mesh Refinement (AMR)
#-------------------------------------------------------------------------------

amr_indicator = IndicatorLöhner(
    semi,
    variable = RHDTrixiLW.density_lorentzfactor_pressure
)

amr_controller = ControllerThreeLevel(
    semi,
    amr_indicator,
    base_level = 0,
    med_level = 4, med_threshold = 0.05,
    max_level = 8, max_threshold = 0.1
)

amr_callback = AMRCallback(
    semi,
    amr_controller,
    interval = 1,
    adapt_initial_condition = true,
    adapt_initial_condition_only_refine = true
)


#-------------------------------------------------------------------------------
# Limiter and Time-Stepping Parameters
#-------------------------------------------------------------------------------

stage_limiter! = PositivityPreservingLimiterZhangShu(
    thresholds = (1.0e-13, 1.0e-13),
    variables = (
        RHDTrixiLW.get_rdensity,
        RHDTrixiLW.get_q
    )
)

time_int_tol = 1e-8

tolerances = (;
    abstol = time_int_tol,
    reltol = time_int_tol
)

dt_initial = 1e-6

cfl_number = 0.5


#-------------------------------------------------------------------------------
# Run Simulation
#-------------------------------------------------------------------------------

callbacks = (
    analysis_callback,
    alive_callback,
    save_solution,
    summary_callback,
    amr_callback
)

sol = TrixiLW.solve_lwfr(
    lw_update,
    callbacks,
    dt_initial,
    tolerances,
    time_step_computation = TrixiLW.Adaptive(),
    # time_step_computation = TrixiLW.CFLBased(cfl_number),
    limiters = (; stage_limiter!)
)

summary_callback() # Print the timer summary

return sol