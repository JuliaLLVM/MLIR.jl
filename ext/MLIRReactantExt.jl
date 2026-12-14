module MLIRReactantExt

# Reactant's MLIR library (libReactantExtra), registered as `:reactant`. It is built from a
# development snapshot of LLVM, with dialects that upstream doesn't have (StableHLO,
# Shardy, Enzyme, ...), so it is called with the bindings Reactant generated from its
# headers.

using MLIR
using Reactant: Reactant, Reactant_jll

module Bindings
    using MLIR
    using Reactant: Reactant
    MLIR.@bindings joinpath(pkgdir(Reactant), "src", "mlir", "libMLIR_h.jl")
end

function __init__()
    MLIR.register_library!(:reactant, Reactant_jll.libReactantExtra_path; api=Bindings)
end

# objects of Reactant's MLIR.jl, for use with this one. both call the same library, so
# they can be used with each other's handles.
MLIR.IR.Context(ctx::Reactant.MLIR.IR.Context) =
    MLIR.IR.Context(MLIR.API.MlirContext(ctx.ref.ptr), MLIR.Library(:reactant))
MLIR.IR.Module(mod::Reactant.MLIR.IR.Module) =
    MLIR.IR.Module(MLIR.API.MlirModule(mod.ref.ptr), MLIR.Library(:reactant))
MLIR.IR.Operation(op::Reactant.MLIR.IR.Operation) =
    MLIR.IR.Operation(MLIR.API.MlirOperation(op.ref.ptr), MLIR.Library(:reactant))

end
