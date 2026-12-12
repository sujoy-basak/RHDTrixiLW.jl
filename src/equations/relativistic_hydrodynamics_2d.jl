import TrixiLW.Trixi: flux, max_abs_speed_naive, cons2prim, prim2cons, cons2entropy, max_abs_speeds, varnames, density_pressure, rotate_to_x, rotate_from_x
using TrixiLW.Trixi: AbstractEquations
import TrixiLW: is_admissible
using TrixiLW
using TrixiLW.Trixi.LinearAlgebra

using TrixiLW.Trixi: @printf

struct ID_EOS
   gamma::Float64
   name::String
end

function ID_EOS(gamma::Float64)
      name = "ID-EOS"
      return ID_EOS(gamma, name)
end

struct TM_EOS
   name::String
end

function TM_EOS()
   name = "TM-EOS"
   return TM_EOS(name)
end

struct RC_EOS
   name::String
end

function RC_EOS()
   name = "RC-EOS"
   return RC_EOS(name)
end

struct IP_EOS
   name::String
end

function IP_EOS()
   name = "IP-EOS"
   return IP_EOS(name)
end

struct RHDEquations2D{EosT} <:
           AbstractEquations{2, 4}
   adjust_flux_arg::Int64
   eos::EosT
    
   function RHDEquations2D(eos, adjust_flux_arg)
      new{typeof(eos)}(adjust_flux_arg, eos)
   end
end

function varnames(::typeof(TrixiLW.cons2cons), ::RHDEquations2D)
   ("D", "m1", "m2", "E")
end
varnames(::typeof(cons2prim), ::RHDEquations2D) = ("rho", "v1", "v2", "p")
varnames(::typeof(cons2prim_with_log), ::RHDEquations2D) = ("ln rho", "v1", "v2", "ln p")

#Check admissibility
@inline @inbounds function get_rdensity(u::AbstractArray, equations::RHDEquations2D)
   return u[1]
end
     
@inline @inbounds function get_q(u::AbstractArray, equations::RHDEquations2D)
   q = u[4] - sqrt(u[1]^2 + u[2]^2 + u[3]^2)
   return q
end

@inline function is_admissible(u, equations::RHDEquations2D)
   D = get_rdensity(u, equations)
   q = get_q(u, equations)
   return D > 0.0 && q > 0.0
end

@inline function is_admissible(u)
   D = u[1]
   q = u[4] - sqrt(u[1]^2 + u[2]^2 + u[3]^2)
   return D > 0.0 && q > 0.0
end

#----------------------------------------------------------------------------------------------
# functions converting pde variables to primitive variables
#----------------------------------------------------------------------------------------------

# With the method from Cai et. al. JCP 2024  ------------------------------------------------------------------------
@inline @inbounds function phi_and_dphi(eos::ID_EOS, x::Float64, u::AbstractArray, c0:: Float64, c1:: Float64, c2:: Float64, c3:: Float64)
   phi = c0 + c1 * x + c2 * x^2 + c3 * x^3 +x^4
   dphi = c1 + 2 * c2 * x + 3 * c3 * x^2 + 4 * x^3
   return phi, dphi
end

@inline @inbounds function xi_and_dxi(eos::ID_EOS, x::Float64, u::AbstractArray)
   γ = eos.gamma
   D = u[1]
   Mx = u[2]
   My = u[3]
   E = u[4]
   abM = sqrt(Mx^2 + My^2)

   gm1 = γ - 1
   Epx = E + x
   root_term = sqrt(Epx^2 - abM^2)

   xi = abM^2 + Epx * (x / gm1 - E) + D * root_term
   dxi = Epx / gm1 + (x / gm1 - E) + D / (2 * root_term) * 2 * Epx
   return xi, dxi
end

@inline @inbounds function cons2prim(u::AbstractArray, eos::ID_EOS)
   γ = eos.gamma
   D = u[1]
   Mx = u[2]
   My = u[3]
   E = u[4]
   abM = sqrt(Mx^2 + My^2)
   q = E - sqrt(D^2 + abM^2)
   if D < 0.0 || q < 0.0
      @show D, q
   end

   # Set parameters
   epsilon1 = 0.01
   epsilon2 = 1e-4

   gm1 = γ - 1

   pcu = 0.5 * ((γ - 2) * E + sqrt((2 - γ)^2 * E^2 - 4 * gm1 * ((abM^2 - E^2) + D * sqrt(E^2 - abM^2))))

   # Initial guess
   if D >= (E^2 - abM^2) / E
      p = 0.0
   else
      p = pcu
   end

   i = 0
   xi, dxi = xi_and_dxi(eos, p, u)
   tol = 1e-20
   max_iter = 30

   while abs(xi) > tol && i < max_iter
      p = p - xi / dxi
      i += 1
      xi, dxi = xi_and_dxi(eos, p, u)
   end

   #velocity
   vx = Mx/(E + p)
   vy = My/(E + p)
   #density
   rho = D * sqrt(1 - vx^2 - vy^2)
   return SVector(rho, vx, vy, p)
end



#--------------------------------------------------------------------------------------------------------------------

@inline @inbounds function cons2prim(u::AbstractArray, eos::TM_EOS)
   D = u[1]
   Mx = u[2]
   My = u[3]
   E = u[4]
   abM = sqrt(Mx^2 + My^2)
   if abs(abM) < 1e-30
      abv = 0.0
      vx = 0.0
      vy = 0.0
   else
      deno=(E^2-abM^2)^2

      em = E^2 + abM^2
      md = abM^2 + D^2
      me = abM^2 * E^2

      c1 = (em*(4*em-md)-14*me)/(2*deno)
      c2 = ((4*em-md)^2-57*me)/(16*deno)
      c3 = - 9*me/(16*deno)
      J = (3*c2-c1^2)/9
      H = (9*c1*c2-27*c3-2*c1^3)/54
      cosarg = H/sqrt(-J^3)

      tt = acos(cosarg + 0.0im)
      costerm = cos(tt/3)
      if imag(costerm) > 1e-10
         @assert false "imaginary part of cos_term is large"
         @show imag(costerm)
      end
      costerm = real(costerm)
      W = 2*sqrt(-J)*costerm-c1/3
      argd = W/(W+1)
   
      argd = argd * (abs(argd) > 1e-15)
      abv = sqrt(argd)

      vx = (Mx/abM)*abv
      vy = (My/abM)*abv
   end

   #density
   ρ = D*sqrt(1-abv^2)

   #pressure
   mv = Mx*vx + My*vy
   emv = E-mv
   emv = emv
   p = emv/3 - ρ^2/(3*emv)

   return SVector(ρ, vx, vy, p)
end

@inline @inbounds function f_and_df_rc(x::Float64, u::AbstractArray) #function of PI
   M=sqrt(u[2]^2+u[3]^2)
   D=u[1]
   E=u[4]
   a = sqrt(x^2 - M^2)
   h = a/D
   dhdx = x/(a*D)
   b = sqrt((3*h + 8)^2 - 96)
   f = h/8 - 1/3 + b / 24
   dfdh = 1/8 + 3*(3*h + 8)/(24*b)
   F = x^2 - x * E - D^2 * h * f
   dFdx = 2 * x - E - D^2 * dhdx * (f + h * dfdh)
   return F, dFdx
end

@inline @inbounds function cons2prim(u::AbstractArray, eos::RC_EOS)
   D=u[1]
   Mx=u[2]
   My=u[3]
   E=u[4]
     
   x = E
   i = 0
   f, fd = f_and_df_rc(x, u)
   reldx = 1.0
   max_iter = 30
   tol = 1.0e-15
   rel_tol = 1.0e-15

   while abs(f) > tol && i < max_iter && reldx > rel_tol
      dx = -f/fd
      reldx = abs(dx/x)
      x += dx
      i += 1
      f, fd =  f_and_df_rc(x, u)
   end
   if abs(f) > tol && reldx > tol
      @assert false "The NR method for conservative to primitive conversion did not converge" 
   end
 
   #velocity
   vx = Mx / x
   vy = My / x
   #pressure
   p = x - E
   #density
   rho = D * sqrt(1 - vx^2 - vy^2)
   return SVector(rho, vx, vy, p)
end

@inline @inbounds function cons2prim(u::AbstractArray, eos::IP_EOS)
   D = u[1]
   Mx = u[2]
   My = u[3]
   abM = sqrt(Mx^2 + My^2)
   E = u[4]
   p = 2/3 * (sqrt(E^2 - 3/4 * (abM^2 + D^2))- 0.5* E)

   #velocity
   vx = Mx/(E + p)
   vy = My/(E + p)
   #density
   rho = D * sqrt(1 - vx^2 - vy^2)
   return SVector(rho,vx,vy,p)
end

@inline function cons2prim(u::AbstractArray, equations::RHDEquations2D)
   eos = equations.eos
   primitives = cons2prim(u, eos)
   return primitives
end

# Convert conservative variables to save solution variables
@inline function cons2prim_with_log(u, equations::RHDEquations2D)
   eos = equations.eos
   rho, v1, v2, p = cons2prim(u, eos)
   ln_rho = log(rho)
   ln_p = log(p)
   return SVector(ln_rho, v1, v2, ln_p)
end

#----------------------------------------------------------------------------------------------
# functions for finding the flux
#----------------------------------------------------------------------------------------------
# Calculate 2D flux for a single point
@inline function flux(u, orientation::Integer, equations::RHDEquations2D{EosT}) where {EosT}
   D, m1, m2, E = u
   eos = equations.eos
   ρ, v1, v2, p = cons2prim(u, eos)
   if orientation == 1
      f1 = D * v1
      f2 = m1 * v1 + p
      f3 = m2 * v1
      f4 = m1
   else
      f1 = D * v2
      f2 = m1 * v2
      f3 = m2 * v2 + p
      f4 = m2
   end
   return SVector(f1, f2, f3, f4)
end

# Calculate 2D flux for a single point in the normal direction
# Note, this directional vector is not normalized
@inline function flux(u, normal_direction::AbstractVector,
                      equations::RHDEquations2D{EosT}) where {EosT}
   D, m1, m2, E = u
   eos = equations.eos
   ρ, v1, v2, p = cons2prim(u, eos)

   v_normal = v1 * normal_direction[1] + v2 * normal_direction[2]
   f1 = D * v_normal
   f2 = m1 * v_normal + p * normal_direction[1]
   f3 = m2 * v_normal + p * normal_direction[2]
   f4 = m1 * normal_direction[1] + m2 * normal_direction[2]
   return SVector(f1, f2, f3, f4)
end

#----------------------------------------------------------------------------------------------
# functions for finding enthalpy, sound speed and polytropic index
#----------------------------------------------------------------------------------------------

@inline @inbounds function get_enthalpy(eos::ID_EOS, prim)
   Theta = prim[4]/prim[1]
   γ = eos.gamma
   h = 1+Theta*γ/(γ-1)
   return h
end

@inline @inbounds function get_enthalpy(eos::TM_EOS, prim)
   Theta = prim[4]/prim[1]
   h = Theta*(5/2) + sqrt(1+(9/4)*Theta^2)
   return h
end

@inline @inbounds function get_enthalpy(eos::RC_EOS, prim)
   Theta = prim[4]/prim[1]
   h = 2*(6*Theta^2+4*Theta+1)/(3*Theta+2)
   return h
end

@inline @inbounds function get_enthalpy(eos::IP_EOS, prim)
   Theta = prim[4]/prim[1]
   h = 2*Theta + sqrt(1+4*Theta^2)
   return h
end

@inline @inbounds function get_sound_speed(eos::ID_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   γ = eos.gamma
   c = sqrt(γ*pbr*(γ-1)/(γ*pbr+γ-1))
   return c
end

@inline @inbounds function get_sound_speed(eos::TM_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   c = sqrt((5*pbr*sqrt(pbr^2+(4/9))+3*pbr^2)/(12*pbr*sqrt(pbr^2+(4/9))+12*pbr^2+2))
   return c
end

@inline @inbounds function get_sound_speed(eos::RC_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   c = sqrt(pbr*(3*pbr+2)*(18*pbr^2+24*pbr+5)/(3*(6*pbr^2+4*pbr+1)*(9*pbr^2+12*pbr+2)))
   return c
end

@inline @inbounds function get_sound_speed(eos::IP_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   c = sqrt((2*p*sqrt(1+4*pbr^2)*ρ)/(4*p^2+4*p*sqrt(1+4*pbr^2)*ρ+ρ^2))
   return c
end

@inline @inbounds function get_polytropic_index(eos::ID_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   γ = eos.gamma
   n = 1/(γ-1)
   return n
end

@inline @inbounds function get_polytropic_index(eos::TM_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   n = 3/2 + (3*pbr)/(2*sqrt(pbr^2+(4/9)))
   return n
end

@inline @inbounds function get_polytropic_index(eos::RC_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   n = 3*(9*pbr^2+12*pbr+2)/(3*pbr+2)^2
   return n
end

@inline @inbounds function get_polytropic_index(eos::IP_EOS, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   pbr = p/ρ
   n = 1 + (4*p*ρ*sqrt(1+4*pbr^2))/(4*p^2+ρ^2)
   return n
end

#----------------------------------------------------------------------------------------------
# functions for calculating maximum wave speed for local Lax-Friedrichs-type dissipation
#----------------------------------------------------------------------------------------------
function eigenvalues(equations::RHDEquations2D, orientation::Integer, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   eos = equations.eos
   c = get_sound_speed(eos, ρ, vx, vy, p)
   v=sqrt(vx^2 + vy^2)
   if orientation == 1
      Qx= 1 - vx^2 - c^2 * (v^2 - vx^2)
      eig1=((1-c^2)*vx - c*sqrt(1-v^2)*sqrt(Qx))/(1-c^2 * v^2)
      eig2=vx
      eig3=vx
      eig4=((1-c^2)*vx + c*sqrt(1-v^2)*sqrt(Qx))/(1-c^2 * v^2)
   else
      Qy= 1 - vy^2 - c^2 * (v^2 - vy^2)
      eig1=((1-c^2)*vy - c*sqrt(1-v^2)*sqrt(Qy))/(1-c^2 * v^2)
      eig2=vy
      eig3=vy
      eig4=((1-c^2)*vy + c*sqrt(1-v^2)*sqrt(Qy))/(1-c^2 * v^2)
   end
   eigs = SVector(eig1, eig2, eig3, eig4)
   return eigs
end

function max_abs_eigenvalue(equations::RHDEquations2D, orientation::Integer, ρ::Float64, vx::Float64, vy::Float64, p::Float64)
   eigs = eigenvalues(equations, orientation, ρ, vx, vy, p)
   abs_eig1 = abs(eigs[1])
   abs_eig2 = abs(eigs[2])
   abs_eig3 = abs(eigs[3])
   abs_eig4 = abs(eigs[4])

   max_abs_eig = max(abs_eig1, abs_eig2, abs_eig3, abs_eig4)

   return max_abs_eig  
end

function max_abs_eigenvalue(equations::RHDEquations2D, normal_direction::AbstractVector, ρ::Float64, vx::Float64, vy::Float64, p::Float64) #SEE
   norm_nd = sqrt(normal_direction[1]^2 + normal_direction[2]^2)
   normal_direction_1 = normal_direction[1]/norm_nd
   normal_direction_2 = normal_direction[2]/norm_nd

   eos = equations.eos
   c = get_sound_speed(eos, ρ, vx, vy, p)
   v=sqrt(vx^2 + vy^2)
   v_normal = vx * normal_direction_1 + vy * normal_direction_2
   Q = 1 - v_normal^2 - c^2 * (v^2 - v_normal^2)

   eig1d = ((1-c^2)*v_normal - c*sqrt(1-v^2)*sqrt(Q))/(1-c^2 * v^2)
   eig1 = abs(eig1d)
   eig2 = abs(v_normal)
   eig3 = abs(v_normal)
   eig4d = ((1-c^2)*v_normal + c*sqrt(1-v^2)*sqrt(Q))/(1-c^2 * v^2)
   eig4 = abs(eig4d)
   eig=max(eig1,eig2,eig3,eig4)
   eig *= norm(normal_direction)
   return eig  
end

@inline function max_abs_speed_naive(u_ll, u_rr, orientation::Integer,
                                         equations::RHDEquations2D)
   rho_ll, v1_ll, v2_ll, p_ll = cons2prim(u_ll, equations.eos)
   rho_rr, v1_rr, v2_rr, p_rr = cons2prim(u_rr, equations.eos)
    
   λ = max(max_abs_eigenvalue(equations,orientation,rho_ll,v1_ll,v2_ll,p_ll),max_abs_eigenvalue(equations,orientation,rho_rr,v1_rr,v2_rr,p_rr))
   λ_max = λ
end

@inline function max_abs_speed_naive(u_ll, u_rr, normal_direction::AbstractVector,
                                         equations::RHDEquations2D)
   rho_ll, v1_ll, v2_ll, p_ll = cons2prim(u_ll, equations.eos)
   rho_rr, v1_rr, v2_rr, p_rr = cons2prim(u_rr, equations.eos)
    
   λ = max(max_abs_eigenvalue(equations,normal_direction,rho_ll,v1_ll,v2_ll,p_ll),max_abs_eigenvalue(equations,normal_direction,rho_rr,v1_rr,v2_rr,p_rr))
   return λ
end
    
@inline function max_abs_speeds(u, equations::RHDEquations2D)
   rho, v1, v2, p = cons2prim(u, equations.eos)
   sx = max_abs_eigenvalue(equations,1,rho,v1,v2,p)
   sy = max_abs_eigenvalue(equations,2,rho,v1,v2,p)
   return sx, sy
end

function eigenvectors(equations::RHDEquations2D, orientation::Integer, prim)
   rho, vx, vy, p = prim
   eos = equations.eos
   c = get_sound_speed(eos, rho, vx, vy, p)
   h = get_enthalpy(eos, prim)
   v2 = vx^2 + vy^2
   G   = 1/sqrt(1-v2)

   a = 1.0/(c^2*h)
   hgr = h*G*rho
   if orientation == 1
      sQx  = sqrt(1 - vx^2 - c^2*vy^2)
      b = vx^2 - 1.0

      # left eigenvectors
      L11 = 0.0
      L21 = 1.0
      L31 = 0.0
      L41 = 0.0

      den = 2*sQx
      L12 = -c*hgr/(den)
      L22 = 0.0
      L32 = -vx*vy/(b)
      L42 = -L12

      L13 = 0.0
      L23 = 0.0
      L33 = 1.0
      L43 = 0.0

      L14 = 0.5
      L24 = -a
      L34 = vy/((1 - vx^2) * G * hgr)
      L44 = 0.5

      #right eigenvectors
      ss = sQx/(c * hgr)
      ss2 = G * sQx * vx
      ss3 = c * G * hgr *(b)

      R11 = a
      R21 = -ss
      R31 = ((c-ss2)*vy)/(ss3)
      R41 = 1.0

      R12 = 1.0
      R22 = 0.0
      R32 = 0.0
      R42 = 0.0

      R13 = 0.0
      R23 = 0.0
      R33 = 1.0
      R43 = 0.0

      R14 = a
      R24 = ss
      R34 = ((c+ss2)*vy)/(ss3)
      R44 = 1.0
   else
      sQy= sqrt(1 - vy^2 - c^2 * (vx^2))
      b = vy^2 - 1.0

      # left eigenvectors
      L11 = 0.0
      L21 = 1.0
      L31 = 0.0
      L41 = 0.0

      L12 = 0.0
      L22 = 0.0
      L32 = 1.0
      L42 = 0.0

      den = 2*sQy
      L13 = -c*hgr/(den)
      L23 = 0.0
      L33 = -vx*vy/(b)
      L43 = -L13

      L14 = 0.5
      L24 = -a
      L34 = vx/((1 - vy^2) * G * hgr)
      L44 = 0.5

      #right eigenvectors
      ss = sQy/(c * hgr)
      ss2 = G * sQy * vy
      ss3 = c * G * hgr *(b)

      R11 = a
      R21 = ((c-ss2)*vx)/(ss3)
      R31 = -ss
      R41 = 1.0

      R12 = 1.0
      R22 = 0.0
      R32 = 0.0
      R42 = 0.0

      R13 = 0.0
      R23 = 1.0
      R33 = 0.0
      R43 = 0.0

      R14 = a
      R24 = ((c+ss2)*vx)/(ss3)
      R34 = ss
      R44 = 1.0
   end
   L = SMatrix{4, 4}(L11, L12, L13, L14, 
                     L21, L22, L23, L24, 
                     L31, L32, L33, L34, 
                     L41, L42, L43, L44)
   R = SMatrix{4, 4}(R11, R12, R13, R14, 
                     R21, R22, R23, R24, 
                     R31, R32, R33, R34,
                     R41, R42, R43, R44)
   return R, L
end
    
#----------------------------------------------------------------------------------------------
# function for converting primitive variables to laboratory variables
#----------------------------------------------------------------------------------------------
@inline function prim2cons(prim, equations::RHDEquations2D)
   eos = equations.eos
   ρ, vx, vy, p = prim
   v = sqrt(vx^2 + vy^2)
   h = get_enthalpy(eos, prim)
   D = ρ/sqrt(1-v^2)
   m1 = (ρ/(1-v^2))*vx*h
   m2 = (ρ/(1-v^2))*vy*h
   E = (ρ/(1-v^2))*h-p
   return SVector(D, m1, m2, E)
end

@inline function cons2entropy(u, equations::RHDEquations2D)
   return SVector(1.0, 1.0, 1.0, 1.0)
end

#----------------------------------------------------------------------------------------------
# functions for converting primitive variables to indicator variables
#----------------------------------------------------------------------------------------------
@inline function density_lorentzfactor_pressure(u, equations::RHDEquations2D)
   rho, v1, v2, p = cons2prim(u, equations.eos)
   rho_lf_p = u[1] * p
   return rho_lf_p
end

@inline function density_pressure(u, equations::RHDEquations2D)
   rho, v1, v2, p = cons2prim(u, equations.eos)
   rho_p = rho*p
   return rho_p
end

@inline function rdensity(u, equations::RHDEquations2D)
   return u[1]
end


# Called inside `FluxRotated` in `numerical_fluxes.jl` so the direction
# has been normalized prior to this rotation of the state vector
@inline function rotate_to_x(u, normal_vector, equations::RHDEquations2D)
    # cos and sin of the angle between the x-axis and the normalized normal_vector are
    # the normalized vector's x and y coordinates respectively (see unit circle).
    c = normal_vector[1]
    s = normal_vector[2]

    # Apply the 2D rotation matrix with normal and tangent directions of the form
    # [ 1    0    0   0;
    #   0   n_1  n_2  0;
    #   0   t_1  t_2  0;
    #   0    0    0   1 ]
    # where t_1 = -n_2 and t_2 = n_1

    return SVector(u[1],
                   c * u[2] + s * u[3],
                   -s * u[2] + c * u[3],
                   u[4])
end

# Called inside `FluxRotated` in `numerical_fluxes.jl` so the direction
# has been normalized prior to this back-rotation of the state vector
@inline function rotate_from_x(u, normal_vector,
                               equations::RHDEquations2D)
    # cos and sin of the angle between the x-axis and the normalized normal_vector are
    # the normalized vector's x and y coordinates respectively (see unit circle).
    c = normal_vector[1]
    s = normal_vector[2]

    # Apply the 2D back-rotation matrix with normal and tangent directions of the form
    # [ 1    0    0   0;
    #   0   n_1  t_1  0;
    #   0   n_2  t_2  0;
    #   0    0    0   1 ]
    # where t_1 = -n_2 and t_2 = n_1

    return SVector(u[1],
                   c * u[2] - s * u[3],
                   s * u[2] + c * u[3],
                   u[4])
end