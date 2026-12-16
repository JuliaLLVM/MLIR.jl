using MLIR
using Test

using LLVM: LLVM

function registerAllUpstreamDialects!(ctx)
    registry = MLIR.API.mlirDialectRegistryCreate()
    MLIR.API.mlirRegisterAllDialects(registry)
    MLIR.API.mlirContextAppendDialectRegistry(ctx, registry)
    MLIR.API.mlirDialectRegistryDestroy(registry)

    return nothing
end

function lowerModuleToLLVM(ctx, mod)
    pm = MLIR.API.mlirPassManagerCreate(ctx)
    opm = MLIR.API.mlirPassManagerGetNestedUnder(pm, "func.func")
    if LLVM.version() >= v"17"
        MLIR.API.mlirPassManagerAddOwnedPass(
            pm, MLIR.API.mlirCreateConversionConvertFuncToLLVMPass()
        )
    else
        MLIR.API.mlirPassManagerAddOwnedPass(
            pm, MLIR.API.mlirCreateConversionConvertFuncToLLVM()
        )
    end

    if LLVM.version() >= v"16"
        MLIR.API.mlirOpPassManagerAddOwnedPass(
            opm, MLIR.API.mlirCreateConversionArithToLLVMConversionPass()
        )
    else
        MLIR.API.mlirOpPassManagerAddOwnedPass(
            opm, MLIR.API.mlirCreateConversionConvertArithmeticToLLVM()
        )
    end
    status = if LLVM.version() >= v"17"
        op = MLIR.API.mlirModuleGetOperation(mod)
        MLIR.API.mlirPassManagerRunOnOp(pm, op)
    else
        MLIR.API.mlirPassManagerRun(pm, mod)
    end
    # undefined symbol: mlirLogicalResultIsFailure
    if status.value == 0
        error("Unexpected failure running pass failure")
    end
    return MLIR.API.mlirPassManagerDestroy(pm)
end

ctx = MLIR.IR.Context()
registerAllUpstreamDialects!(ctx)

ir = """
    module {
        func.func @add(%arg0 : i32) -> i32 attributes { llvm.emit_c_interface } {
            %res = arith.addi %arg0, %arg0 : i32
            return %res : i32
        }
    }
    """
mod = MLIR.API.mlirModuleCreateParse(ctx, ir)
lowerModuleToLLVM(ctx, mod)

MLIR.API.mlirRegisterAllLLVMTranslations(ctx)

# TODO add C-API for translateModuleToLLVMIR

jit = if LLVM.version() >= v"16"
    MLIR.API.mlirExecutionEngineCreate(mod, 2, 0, C_NULL, false) #= enableObjectDump =#
else
    MLIR.API.mlirExecutionEngineCreate(mod, 2, 0, C_NULL) #=sharedLibPaths=#
end

if jit == C_NULL
    error("Execution engine creation failed")
end

addr = MLIR.API.mlirExecutionEngineLookup(jit, "add")

if addr == C_NULL
    error("Lookup failed")
end

@test ccall(addr, Cint, (Cint,), 42) == 84

MLIR.API.mlirExecutionEngineDestroy(jit)
MLIR.API.mlirModuleDestroy(mod)
MLIR.API.mlirContextDestroy(ctx)
