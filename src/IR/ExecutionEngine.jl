@checked struct ExecutionEngine
    ref::API.MlirExecutionEngine
end

"""
    ExecutionEngine(op, optLevel, sharedlibs = [], enableObjectDump = false; pic = false)

Creates an ExecutionEngine for the provided ModuleOp.
The ModuleOp is expected to be "translatable" to LLVM IR (only contains operations in dialects that implement the `LLVMTranslationDialectInterface`).
The module ownership stays with the client and can be destroyed as soon as the call returns.
`optLevel` is the optimization level to be used for transformation and code generation.
LLVM passes at `optLevel` are run before code generation.
The number and array of paths corresponding to shared libraries that will be loaded are specified via `numPaths` and `sharedLibPaths` respectively.
`pic` is whether to generate position-independent code, which makes it possible to save it and to load it as a shared object in another process. It requires MLIR 22 or later.
TODO(#2246): figure out other options.
"""
function ExecutionEngine(
    mod::Module,
    optLevel::Int,
    sharedlibs::Vector{String}=String[],
    enableObjectDump::Bool=false;
    pic::Bool=false,
)
    engine = if MLIR_VERSION >= v"22"
        API.mlirExecutionEngineCreate(
            mod, optLevel, length(sharedlibs), sharedlibs, enableObjectDump, pic
        )
    else
        pic && throw(
            ArgumentError("position-independent code (`pic`) requires MLIR 22 or later"),
        )
        API.mlirExecutionEngineCreate(
            mod, optLevel, length(sharedlibs), sharedlibs, enableObjectDump
        )
    end
    return ExecutionEngine(mark_alloc(engine))
end

dispose(engine::ExecutionEngine) = API.mlirExecutionEngineDestroy(engine)

Base.cconvert(::Core.Type{API.MlirExecutionEngine}, engine::ExecutionEngine) = engine
function Base.unsafe_convert(::Core.Type{API.MlirExecutionEngine}, engine::ExecutionEngine)
    return mark_use(engine).ref
end

# TODO(#2246) mlirExecutionEngineInvokePacked

"""
    lookup(jit, name)

Lookup a native function in the execution engine by name, returns nullptr if the name can't be looked-up.
"""
function lookup(jit::ExecutionEngine, name::String; packed::Bool=false)
    fn = if packed
        API.mlirExecutionEngineLookupPacked(jit, name)
    else
        API.mlirExecutionEngineLookup(jit, name)
    end
    return fn == C_NULL ? nothing : fn
end

# TODO(#2246) mlirExecutionEngineRegisterSymbol

"""
    write(fileName, jit)

Dump as an object in `fileName`.
"""
function Base.write(filename::String, jit::ExecutionEngine)
    return API.mlirExecutionEngineDumpToObjectFile(jit, filename)
end
