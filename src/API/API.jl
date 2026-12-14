module API

using ..MLIR: MLIR, Session, mlir_version, DEFAULT_SESSION

include("Types.jl")
using .Types

const VERSIONS = sort!([parse(Int, dir) for dir in readdir(@__DIR__) if isdir(joinpath(@__DIR__, dir))])

# generate versioned API modules
for version in VERSIONS
    #! format: off
    @eval module $(Symbol(:v, version))
        using ...MLIR: Session, ccall_lib
        using ..API.Types
        include(joinpath($(@__DIR__), $(string(version)), "libMLIR_h.jl"))
    end
    #! format: on
end

# generate version-less API
let
    function_versions = Dict{Symbol,Vector{Int}}()
    other_versions = Dict{Symbol,Vector{Int}}()
    for version in VERSIONS
        mod = getfield(API, Symbol(:v, version))
        for name in names(mod; all=true)
            (name in (nameof(mod), :eval, :include) || startswith(string(name), '#')) && continue
            value = getfield(mod, name)
            dict = value isa Function ? function_versions : other_versions
            push!(get!(dict, name, Int[]), version)
        end
    end

    for (name, versions) in function_versions
        Base.isdefined(API, name) && error("API.$name is already defined")

        # dispatch to the appropiate module based on the major version of MLIR; calling a function that is not available
        # in the session's version throws a `MethodError`
        @eval function $name end
        for version in versions
            @eval @inline function $name(session::Session{P,$version}, args...) where {P}
                return $(Symbol(:v, version)).$name(session, args...)
            end
        end
    end

    # types, constants and enums are version-specific (e.g. `API.v21.MlirWalkResult`): alias them from the default
    # session's version if available there, or from the latest version that has them otherwise
    default_version = Int(mlir_version(DEFAULT_SESSION).major)
    for (name, versions) in other_versions
        Base.isdefined(API, name) && continue
        version = default_version in versions ? default_version : maximum(versions)
        @eval const $name = $(Symbol(:v, version)).$name
    end
end

function __init__()
    # hint the MLIR versions where a function is available when it is called with an unsupported `Session`
    Base.Experimental.register_error_hint(MethodError) do io, exc, argtypes, _
        exc.f isa Function || return nothing
        parentmodule(exc.f) === API || return nothing
        isempty(argtypes) && return nothing
        (argtypes[1] <: Session && isconcretetype(argtypes[1])) || return nothing
        # computed on demand to avoid storing a name-to-versions table in the precompile cache
        name = nameof(exc.f)
        versions = [version for version in VERSIONS if isdefined(getfield(API, Symbol(:v, version)), name)]
        isempty(versions) && return nothing
        print(
            io,
            "\nAPI.",
            nameof(exc.f),
            " is not available in MLIR ",
            mlir_version(argtypes[1]).major,
            "; it is available in MLIR ",
            join(versions, ", ", " and "),
        )
        return nothing
    end
end

function print_callback(str::MlirStringRef, userdata)
    data = unsafe_wrap(Array, Base.convert(Ptr{Cchar}, str.data), str.length; own=false)
    write(userdata isa Base.RefValue ? userdata[] : userdata, data)
    return Cvoid()
end

end # module API
