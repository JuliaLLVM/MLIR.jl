using MLIR
using Test

const SESSION = MLIR.default_session()

function registerAllUpstreamDialects!(ctx)
    if MLIR.mlir_version(SESSION) >= v"15"
        registry = MLIR.API.mlirDialectRegistryCreate(SESSION)
        MLIR.API.mlirRegisterAllDialects(SESSION, registry)
        MLIR.API.mlirContextAppendDialectRegistry(SESSION, ctx, registry)
        MLIR.API.mlirDialectRegistryDestroy(SESSION, registry)
    else
        MLIR.API.mlirRegisterAllDialects(SESSION, ctx)
    end

    return nothing
end

function lowerModuleToLLVM(ctx, mod)
    pm = MLIR.API.mlirPassManagerCreate(SESSION, ctx)
    if MLIR.mlir_version(SESSION) >= v"15"
        op = "func.func"
    else
        op = "builtin.func"
    end
    opm = MLIR.API.mlirPassManagerGetNestedUnder(SESSION, pm, op)
    if MLIR.mlir_version(SESSION) >= v"17"
        MLIR.API.mlirPassManagerAddOwnedPass(
            SESSION, pm, MLIR.API.mlirCreateConversionConvertFuncToLLVMPass(SESSION)
        )
    elseif MLIR.mlir_version(SESSION) >= v"15"
        MLIR.API.mlirPassManagerAddOwnedPass(
            SESSION, pm, MLIR.API.mlirCreateConversionConvertFuncToLLVM(SESSION)
        )
    else
        MLIR.API.mlirPassManagerAddOwnedPass(
            SESSION, pm, MLIR.API.mlirCreateConversionConvertStandardToLLVM(SESSION)
        )
    end

    if MLIR.mlir_version(SESSION) >= v"16"
        MLIR.API.mlirOpPassManagerAddOwnedPass(
            SESSION, opm, MLIR.API.mlirCreateConversionArithToLLVMConversionPass(SESSION)
        )
    else
        MLIR.API.mlirOpPassManagerAddOwnedPass(
            SESSION, opm, MLIR.API.mlirCreateConversionConvertArithmeticToLLVM(SESSION)
        )
    end
    status = if MLIR.mlir_version(SESSION) >= v"17"
        op = MLIR.API.mlirModuleGetOperation(SESSION, mod)
        MLIR.API.mlirPassManagerRunOnOp(SESSION, pm, op)
    else
        MLIR.API.mlirPassManagerRun(SESSION, pm, mod)
    end
    # undefined symbol: mlirLogicalResultIsFailure
    if status.value == 0
        error("Unexpected failure running pass failure")
    end
    return MLIR.API.mlirPassManagerDestroy(SESSION, pm)
end

ctx = MLIR.IR.Context()
registerAllUpstreamDialects!(ctx)

if MLIR.mlir_version(SESSION) >= v"15"
    ir = """
        module {
            func.func @add(%arg0 : i32) -> i32 attributes { llvm.emit_c_interface } {
                %res = arith.addi %arg0, %arg0 : i32
                return %res : i32
            }
        }
        """
else
    ir = """
        module {
            func @add(%arg0 : i32) -> i32 attributes { llvm.emit_c_interface } {
                %res = arith.addi %arg0, %arg0 : i32
                return %res : i32
            }
        }
        """
end
mod = MLIR.API.mlirModuleCreateParse(SESSION, ctx, ir)
lowerModuleToLLVM(ctx, mod)

MLIR.API.mlirRegisterAllLLVMTranslations(SESSION, ctx)

# TODO add C-API for translateModuleToLLVMIR

jit = if MLIR.mlir_version(SESSION) >= v"16"
    MLIR.API.mlirExecutionEngineCreate(SESSION, mod, 2, 0, C_NULL, false) #= enableObjectDump =#
else
    MLIR.API.mlirExecutionEngineCreate(SESSION, mod, 2, 0, C_NULL) #=sharedLibPaths=#
end

if jit == C_NULL
    error("Execution engine creation failed")
end

addr = MLIR.API.mlirExecutionEngineLookup(SESSION, jit, "add")

if addr == C_NULL
    error("Lookup failed")
end

@test ccall(addr, Cint, (Cint,), 42) == 84

MLIR.API.mlirExecutionEngineDestroy(SESSION, jit)
MLIR.API.mlirModuleDestroy(SESSION, mod)
MLIR.API.mlirContextDestroy(SESSION, ctx)
