module API

using ..MLIR: MLIR_VERSION, MLIRException, MLIR_VERSION_MIN, MLIR_VERSION_MAX

include("Types.jl")
using .Types

# generate versioned API modules
for dir in Base.Filesystem.readdir(joinpath(@__DIR__))
    isdir(joinpath(@__DIR__, dir)) || continue
    @eval module $(Symbol(:v, dir))
        using ...MLIR: MLIR_VERSION, mlir_c
        using ..API.Types
        include(joinpath(@__DIR__, $dir, "libMLIR_h.jl"))
    end
end

# generate version-less API functions
begin
    local ops = mapreduce(∪, [v14, v15, v16, v17, v18, v19, v20, v21, v22, v23]) do mod
        filter(names(mod; all=true)) do name
            name ∉ [nameof(mod), :eval, :include] && !startswith(string(name), '#')
        end
    end

    for op in ops
        container_mods = filter([v14, v15, v16, v17, v18, v19, v20, v21, v22, v23]) do mod
            op in names(mod; all=true)
        end
        container_mods = map(container_mods) do mod
            mod, VersionNumber(string(nameof(mod)))
        end

        @eval function $op(args...; kwargs...)
            version = MLIR_VERSION[]
            if !($MLIR_VERSION_MIN <= version < $(VersionNumber(MLIR_VERSION_MAX.major + 1)))
                error("Unsupported MLIR version $version")
            end

            $(
                map(container_mods) do (mod, version)
                    :(
                        if @v_str($(version.major)) <=
                            version <
                            @v_str($(version.major + 1))
                            return $mod.$op(args...; kwargs...)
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

function print_callback(str::API.MlirStringRef, userdata)
    data = unsafe_wrap(Array, Base.convert(Ptr{Cchar}, str.data), str.length; own=false)
    write(userdata isa Base.RefValue ? userdata[] : userdata, data)
    return Cvoid()
end

end # module API
