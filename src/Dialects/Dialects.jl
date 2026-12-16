module Dialects

using ..MLIR: MLIR_VERSION, IR
using ..MLIR.IR: NamedAttribute

operandsegmentsizes(segments) = NamedAttribute("operand_segment_sizes", Int32.(segments))
resultsegmentsizes(segments) = NamedAttribute("result_segment_sizes", Int32.(segments))

# load the dialects module of the MLIR major version in use and import its dialects
let version = string(MLIR_VERSION.major)
    includes = map(readdir(joinpath(@__DIR__, version); join=true)) do path
        :(include($path))
    end

    mod = @eval module $(Symbol(:v, version))
        import ..Dialects
        $(includes...)
    end

    dialects = filter(names(mod; all=true)) do name
        name ∉ [nameof(mod), :eval, :include] && !startswith(string(name), '#')
    end

    # `using .vXX: dialect1, dialect2, ...` (generated modules don't export their dialects)
    @eval $(Expr(
        :using,
        Expr(:(:), Expr(:., :., nameof(mod)), map(name -> Expr(:., name), dialects)...),
    ))
end

end # module Dialects
