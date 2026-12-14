module MLIR

using Preferences
using ScopedValues
using Libdl
import CEnum

# the version of MLIR_jll's library, which is registered as `:jll` when MLIR_jll is loaded
# (see `ext/MLIRMLIR_jllExt.jl`)
const MLIR_VERSION = ScopedValue(
    VersionNumber(@load_preference("MLIR_VERSION", Base.libllvm_version_string))
)

# the versions of MLIR that MLIR.jl has bindings for: of the C API (`src/API/N`), and of
# the dialects (`src/Dialects/N`), which can be older. libraries of newer versions need
# bindings of their own for the C API, and use the newest dialect bindings.
version_dirs(dir) = sort!(map(d -> parse(Int, d),
                              filter(d -> all(isdigit, d) && isdir(joinpath(dir, d)),
                                     readdir(dir))))
const API_VERSIONS = version_dirs(joinpath(@__DIR__, "API"))
const DIALECT_VERSIONS = version_dirs(joinpath(@__DIR__, "Dialects"))
const MLIR_VERSION_MIN = VersionNumber(first(API_VERSIONS))
const MLIR_VERSION_MAX = VersionNumber(last(API_VERSIONS))
const DIALECTS_VERSION_MAX = VersionNumber(last(DIALECT_VERSIONS))

struct MLIRException <: Exception
    msg::String
end

Base.showerror(io::IO, err::MLIRException) = print(io, err.msg)

include("library.jl")
include("API/API.jl")
include("IR/IR.jl")
include("Dialects/Dialects.jl")

end # module MLIR
