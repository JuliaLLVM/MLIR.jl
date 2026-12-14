@checked struct Module
    ref::API.MlirModule
end

"""
    Module(location=Location())

Creates a new, empty module and transfers ownership to the caller.
"""
Module(; session::Session=default_session()) = Module(Location(; session); session)
function Module(loc::Location; session::Session=default_session())
    return Module(mark_alloc(API.mlirModuleCreateEmpty(session, loc)))
end

function Module(op::Operation; session::Session=default_session())
    return Module(API.mlirModuleFromOperation(session, mark_donate(op)))
end

"""
    dispose(module)

Disposes the given module and releases its resources.
After calling this function, the module must not be used anymore.
"""
function dispose(mod_::Module; session::Session=default_session())
    return mark_dispose(mod_ -> API.mlirModuleDestroy(session, mod_), mod_)
end

Base.cconvert(::Core.Type{API.MlirModule}, module_::Module) = module_
Base.unsafe_convert(::Core.Type{API.MlirModule}, module_::Module) = mark_use(module_).ref

"""
    parse(::Type{Module}, module; context=current_context())

Parses a module from the string and transfers ownership to the caller.
"""
function Base.parse(
    ::Core.Type{Module}, module_; session::Session=default_session(), context::Context=current_context()
)
    return Module(API.mlirModuleCreateParse(session, context, module_))
end

macro mlir_str(code)
    quote
        ctx = Context()
        parse(Module, $code)
    end
end

"""
    context(module)

Gets the context that a module was created with.
"""
function context(module_::Module; session::Session=default_session())
    return Context(API.mlirModuleGetContext(session, module_))
end

"""
    body(module)

Gets the body of the module, i.e. the only block it contains.
"""
body(module_::Module; session::Session=default_session()) = Block(API.mlirModuleGetBody(session, module_))

"""
    Operation(module)

Views the module as a generic operation.
"""
function Operation(module_::Module; session::Session=default_session())
    return Operation(API.mlirModuleGetOperation(session, module_))
end

function Base.copy(mod::Module; session::Session=default_session())
    return Module(copy(Operation(mod; session); session); session)
end

function Base.show(io::IO, module_::Module; session::Session=default_session())
    return show(io, Operation(module_; session); session)
end

function verifyall(mod_::Module; session::Session=default_session(), debug=false)
    return verifyall(Operation(mod_; session); session, debug)
end

# to simplify the API, we maintain a stack of contexts in task local storage
# and pass them implicitly to MLIR API's that require them.
function activate(blk::Module)
    stack = get!(task_local_storage(), :mlir_module) do
        return Module[]
    end::Vector{Module}
    Base.push!(stack, blk)
    return nothing
end

function deactivate(blk::Module)
    current_module() == blk || error("Deactivating wrong block")
    return Base.pop!(task_local_storage(:mlir_module)::Vector{Module})
end

function has_module()
    return haskey(task_local_storage(), :mlir_module) &&
           !Base.isempty(task_local_storage(:mlir_module)::Vector{Module})
end

function current_module(; throw_error::Core.Bool=true)
    if !has_module()
        throw_error && error("No MLIR module is active")
        return nothing
    end
    return last(task_local_storage(:mlir_module)::Vector{Module})
end

macro with_module(_mod, body)
    quote
        _mod = $(esc(_mod))
        $activate(_mod)
        try
            $(esc(body))
        finally
            $deactivate(_mod)
        end
    end
end
