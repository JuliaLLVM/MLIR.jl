# `MLIR_VERSION` comes from the sibling `API` module, because the root module of a generated binding can have any name.
module IR

using ..API: MLIR_VERSION
using ..API

mark_donate(x) = (mark_dispose(x); x)

# Keys of the context, block and module stacks in task-local storage. They are unique to this binding, so that several
# bindings (e.g. MLIR.jl and a binding of another libMLIR) can be used in the same task without mixing their objects.
const CONTEXT_STACK_KEY = Symbol("mlir_context_stack#", join(fullname(@__MODULE__), '.'))
const BLOCK_STACK_KEY = Symbol("mlir_block#", join(fullname(@__MODULE__), '.'))
const MODULE_STACK_KEY = Symbol("mlir_module#", join(fullname(@__MODULE__), '.'))

# fix for `@checked` on MLIR.API types
for AT in [
    :MlirDialect,
    :MlirDialectHandle,
    :MlirDialectRegistry,
    :MlirContext,
    :MlirLocation,
    :MlirType,
    :MlirTypeID,
    :MlirTypeIDAllocator,
    :MlirModule,
    :MlirOperation,
    :MlirOpOperand,
    :MlirBlock,
    :MlirRegion,
    :MlirValue,
    # :MlirLogicalResult,
    :MlirAffineExpr,
    :MlirAffineMap,
    # :MlirAttribute,
    # :MlirNamedAttribute,
    :MlirIntegerSet,
    :MlirIdentifier,
    :MlirSymbolTable,
    :MlirExecutionEngine,
    :MlirPassManager,
    :MlirOpPassManager,
]
    @eval refcheck(T::Core.Type, ref::API.$AT) = refcheck(T, ref.ptr)
end

# WARN do not export `Type` nor `Module` as they are already defined in Core
# also, use `Core.Type` and `Core.Module` inside this module to avoid clash with
# MLIR `Type` and `Module`
export Attribute,
    Block,
    Context,
    Dialect,
    Diagnostic,
    DiagnosticHandler,
    Location,
    Operation,
    Region,
    Value
export activate, deactivate, dispose, enable_multithreading!
export context, current_context, has_context, @with_context
export severity,
    nnotes, note, attach_diagnostic_handler!, detach_diagnostic_handler!, emit_error
export block, current_block, has_block, @with_block
export current_module, has_module, @with_module
export type, settype!, location, typeid, dialect
export nattrs, getattr, setattr!, rmattr!
export nregions, region
export nresults, result, noperands, operand, setoperand!
export nsuccessors, successor
export @affinemap

include("debug.jl")

include("Utils.jl")

include("LogicalResult.jl")
include("Context.jl")
include("Dialect.jl")
include("Location.jl")
include("DiagnosticHandler.jl")
include("Type.jl")
include("TypeID.jl")
include("Operation.jl")
include("Module.jl")
include("Block.jl")
include("Region.jl")
include("Value.jl")
include("OpOperand.jl")
include("Identifier.jl")
include("SymbolTable.jl")
include("AffineExpr.jl")
include("AffineMap.jl")
include("Attribute.jl")
include("IntegerSet.jl")

include("ExecutionEngine.jl")
include("Pass.jl")

end # module IR
