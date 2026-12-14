@checked struct ExecutionEngine
    ref::API.MlirExecutionEngine
end

"""
    ExecutionEngine(op, optLevel, sharedlibs = [])

Creates an ExecutionEngine for the provided ModuleOp.
The ModuleOp is expected to be "translatable" to LLVM IR (only contains operations in dialects that implement the `LLVMTranslationDialectInterface`).
The module ownership stays with the client and can be destroyed as soon as the call returns.
`optLevel` is the optimization level to be used for transformation and code generation.
LLVM passes at `optLevel` are run before code generation.
The number and array of paths corresponding to shared libraries that will be loaded are specified via `numPaths` and `sharedLibPaths` respectively.
TODO(#2246): figure out other options.
"""
function ExecutionEngine(
    mod::Module,
    optLevel::Int,
    sharedlibs::Vector{String}=String[],
    enableObjectDump::Bool=false;
    session::Session=default_session(),
)
    ref = if mlir_version(session) >= v"16"
        API.mlirExecutionEngineCreate(
            session, mod, optLevel, length(sharedlibs), sharedlibs, enableObjectDump
        )
    else
        API.mlirExecutionEngineCreate(session, mod, optLevel, length(sharedlibs), sharedlibs)
    end
    return ExecutionEngine(mark_alloc(ref))
end

function dispose(engine::ExecutionEngine; session::Session=default_session())
    return API.mlirExecutionEngineDestroy(session, engine)
end

Base.cconvert(::Core.Type{API.MlirExecutionEngine}, engine::ExecutionEngine) = engine
function Base.unsafe_convert(::Core.Type{API.MlirExecutionEngine}, engine::ExecutionEngine)
    return mark_use(engine).ref
end

# TODO(#2246) mlirExecutionEngineInvokePacked

"""
    lookup(jit, name)

Lookup a native function in the execution engine by name, returns nullptr if the name can't be looked-up.
"""
function lookup(jit::ExecutionEngine, name::String; session::Session=default_session(), packed::Bool=false)
    fn = if packed
        API.mlirExecutionEngineLookupPacked(session, jit, name)
    else
        API.mlirExecutionEngineLookup(session, jit, name)
    end
    return fn == C_NULL ? nothing : fn
end

# TODO(#2246) mlirExecutionEngineRegisterSymbol

"""
    write(fileName, jit)

Dump as an object in `fileName`.
"""
function Base.write(filename::String, jit::ExecutionEngine; session::Session=default_session())
    return API.mlirExecutionEngineDumpToObjectFile(session, jit, filename)
end
