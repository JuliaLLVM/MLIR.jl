module API

using ..MLIR: MLIR_VERSION

include("Types.jl")
using .Types

# load the API module of the MLIR major version in use and import its bindings
let version = string(MLIR_VERSION.major)
    mod = @eval module $(Symbol(:v, version))
        using ...MLIR: MLIR_VERSION, mlir_c
        using ..API.Types
        include(joinpath(@__DIR__, $version, "libMLIR_h.jl"))
    end

    bindings = filter(names(mod; all=true)) do name
        name ∉ [nameof(mod), :eval, :include] && !startswith(string(name), '#')
    end

    # `using .vXX: binding1, binding2, ...` (generated modules don't export their bindings)
    @eval $(Expr(
        :using,
        Expr(:(:), Expr(:., :., nameof(mod)), map(name -> Expr(:., name), bindings)...),
    ))
end

function print_callback(str::API.MlirStringRef, userdata)
    data = unsafe_wrap(Array, Base.convert(Ptr{Cchar}, str.data), str.length; own=false)
    write(userdata isa Base.RefValue ? userdata[] : userdata, data)
    return Cvoid()
end

end # module API
