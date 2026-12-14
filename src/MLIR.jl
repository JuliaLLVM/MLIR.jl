module MLIR

using Preferences
using ScopedValues
using MLIR_jll: MLIR_jll
using Libdl
import CEnum

# the version of MLIR_jll's library, the default library (see `library.jl`)
const MLIR_VERSION = ScopedValue(
    VersionNumber(@load_preference("MLIR_VERSION", Base.libllvm_version_string))
)

const MLIR_VERSION_MIN = v"14"
const MLIR_VERSION_MAX = v"23"

struct MLIRException <: Exception
    msg::String
end

Base.showerror(io::IO, err::MLIRException) = print(io, err.msg)

include("library.jl")
include("API/API.jl")
include("IR/IR.jl")
include("Dialects/Dialects.jl")

end # module MLIR
