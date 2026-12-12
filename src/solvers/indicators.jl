using TrixiLW.Trixi: DGSEM, get_node_coords, norm, @threaded, @muladd, AbstractIndicator,
                     AbstractSemidiscretization, AbstractMesh
using TrixiLW.StaticArrays


# By default, Julia/LLVM does not use fused multiply-add operations (FMAs).
# Since these FMAs can increase the performance of many numerical algorithms,
# we need to opt-in explicitly.
# See https://ranocha.de/blog/Optimizing_EC_Trixi for further details.
@muladd begin

struct SquareIndicator{RealT <: Real, Indicator}
    x_interval::SVector{2, RealT}
    y_interval::SVector{2, RealT}
    indicator::Indicator
end

function SquareIndicator(x_interval, y_interval, indicator)
    @assert length(x_interval) == 2
    @assert length(y_interval) == 2
    x_interval = SVector(x_interval...)
    y_interval = SVector(y_interval...)
    return SquareIndicator(x_interval, y_interval, indicator)
end

function (square_indicator::SquareIndicator)(u::AbstractArray, mesh, equations, dg::DGSEM, cache;
                                             kwargs...)
    @unpack x_interval, y_interval, indicator = square_indicator
    @unpack node_coordinates = cache.elements
    alpha = indicator(u , mesh, equations, dg, cache)
    resize!(alpha, nelements(dg, cache))

    @threaded for element in eachelement(dg, cache)
        for j in eachnode(dg), i in eachnode(dg)
            x = get_node_coords(node_coordinates, equations, dg, i, j, element)
            if x[1] < x_interval[1] || x[1] > x_interval[2]
                alpha[element] = 0.0
            elseif x[2] < y_interval[1] || x[2] > y_interval[2]
                alpha[element] = 0.0
            end
        end
    end
    return alpha
end

end # @muladd