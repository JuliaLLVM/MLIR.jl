module MLIR

using Preferences
using Libdl: Libdl
using MLIR_jll: MLIR_jll

include("Session.jl")

struct MLIRException <: Exception
    msg::String
end

Base.showerror(io::IO, err::MLIRException) = print(io, err.msg)

include("API/API.jl")
include("IR/IR.jl")
include("Dialects/Dialects.jl")

end # module MLIR
