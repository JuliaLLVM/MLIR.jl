module API

using ..MLIR: MLIR, MLIRException, MLIR_VERSION_MIN, MLIR_VERSION_MAX, Library,
              route_library, rewrite_bindings, builtin_symbols, builtin_functions,
              builtin_returns

include("Types.jl")

# the names that the built-in bindings define
const builtin_ops = Set{Symbol}()
using .Types

# generate versioned API modules
for dir in string.(MLIR.API_VERSIONS)
    @eval module $(Symbol(:v, dir))
        using CEnum: CEnum, @cenum
        using ..API.Types
        # the functions call the library they are passed (see `rewrite_bindings`)
        include(ex -> $rewrite_bindings(ex, $builtin_symbols, $builtin_functions,
                                        Returns(false), $(get!(Dict, builtin_returns, dir))),
                joinpath(@__DIR__, $dir, "libMLIR_h.jl"))
    end
end

# generate version-less API functions
begin
    local version_mods = [getglobal(API, Symbol(:v, v)) for v in MLIR.API_VERSIONS]
    local ops = builtin_ops
    union!(ops, mapreduce(∪, version_mods) do mod
        filter(names(mod; all=true)) do name
            name ∉ [nameof(mod), :eval, :include] && !startswith(string(name), '#')
        end
    end)

    for op in ops
        container_mods = filter(version_mods) do mod
            op in names(mod; all=true)
        end
        container_mods = map(container_mods) do mod
            mod, VersionNumber(string(nameof(mod)))
        end

        # functions that call the library take it as their first argument
        is_function = op in builtin_functions

        # what the function returns, according to the newest bindings that have it. the
        # bindings of other libraries are expected to agree, which keeps calls of the
        # function inferrable when they use those.
        rettype = Any
        for (mod, version) in reverse(container_mods)
            returns = get(builtin_returns, string(version.major), Dict{Symbol,Any}())
            if haskey(returns, op)
                rettype = Core.eval(mod, returns[op])
                break
            end
        end

        @eval function $op(args...; kwargs...)
            return $op(route_library(args...), args...; kwargs...)
        end

        @eval function $op(lib::Library, args...; kwargs...)
            api = lib.api
            if api !== nothing
                return call_bindings(api, $(QuoteNode(op)), lib, args...; kwargs...)::$rettype
            end
            version = lib.version
            $(
                map(container_mods) do (mod, version)
                    call = is_function ? :($mod.$op(lib, args...; kwargs...)) :
                                         :($mod.$op(args...; kwargs...))
                    :(
                        if @v_str($(version.major)) <=
                            version <
                            @v_str($(version.major + 1))
                            return $call
                        end
                    )
                end...
            )

            throw(
                MLIRException(
                    string(
                        $op,
                        " is not implemented for MLIR $(version.major). You can find it in MLIR ",
                        $(join(
                            map(container_mods) do (_, version)
                                "$(version.major)"
                            end,
                            ", ",
                            ", and ",
                        )),
                        ".",
                    ),
                ),
            )
        end
    end
end

# call the function `name` of bindings included with `MLIR.@bindings`
function call_bindings(api::Module, name::Symbol, lib::Library, args...; kwargs...)
    isdefined(api, name) || throw(
        MLIRException("$name is not available in the bindings of MLIR library :$(lib.name)")
    )
    f = getglobal(api, name)
    if name in getglobal(api, :__mlir_functions)::Set{Symbol}
        return f(lib, args...; kwargs...)
    else
        return f(args...; kwargs...)
    end
end

"""
    API.call(name, args...)

Call the C API function `name`, also if MLIR.jl's bindings don't define it but those of
the library do (see [`MLIR.@bindings`](@ref)).
"""
function call(name::Symbol, args...)
    lib = route_library(args...)
    if lib.api !== nothing
        return call_bindings(lib.api, name, lib, args...)
    end
    name in builtin_ops || throw(MLIRException(
        "$name is not available in MLIR library :$(lib.name) (MLIR $(lib.version))"))
    return getglobal(API, name)(lib, args...)
end

# functions that MLIR.jl uses which are not part of upstream's C API, but which some
# libraries have (e.g., Reactant's), so they can only be called with bindings of those
for op in (:mlirOperationParse, :mlirIsFunctionOpInterface,
           :mlirGetFunctionTypeFromOperation, :mlirDenseElementsAttrGetInt16SplatValue,
           :mlirDenseElementsAttrGetUInt16SplatValue)
    isdefined(API, op) && continue
    @eval $op(args...) = call($(QuoteNode(op)), args...)
end

function print_callback(str::API.MlirStringRef, userdata)
    data = unsafe_wrap(Array, Base.convert(Ptr{Cchar}, str.data), str.length; own=false)
    write(userdata isa Base.RefValue ? userdata[] : userdata, data)
    return Cvoid()
end

end # module API
