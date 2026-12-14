@checked struct Context
    ref::API.MlirContext
end

"""
    Context(registry=DialectRegistry(); threading=false, session=default_session())

Creates an MLIR context using the _libMLIR-C_ of the given [`Session`](@ref MLIR.Session).
"""
function Context(registry=nothing; threading::Bool=false, session::Session=default_session())
    registry = isnothing(registry) ? DialectRegistry(; session) : registry
    ref = if mlir_version(session) >= v"17"
        API.mlirContextCreateWithRegistry(session, registry, threading)
    else
        ref = API.mlirContextCreate(session)
        API.mlirContextAppendDialectRegistry(session, ref, registry)
        API.mlirContextEnableMultithreading(session, ref, threading)
        ref
    end
    return Context(mark_alloc(ref))
end

"""
    dispose(ctx::Context; session=default_session())

Disposes the given context and releases its resources.
After calling this function, the context must not be used anymore.
"""
function dispose(ctx::Context; session::Session=default_session())
    # deactivate(ctx)
    return mark_dispose(ctx -> API.mlirContextDestroy(session, ctx), ctx)
end

Base.cconvert(::Core.Type{API.MlirContext}, c::Context) = c
Base.unsafe_convert(::Core.Type{API.MlirContext}, c::Context) = mark_use(c).ref

function Base.:(==)(a::Context, b::Context; session::Session=default_session())
    return API.mlirContextEqual(session, a, b)
end

function enable_multithreading!(
    enable::Bool=true; context::Context=current_context(), session::Session=default_session()
)
    API.mlirContextEnableMultithreading(session, context, enable)
    return context
end

# Global state

# to simplify the API, we maintain a stack of contexts in task local storage
# and pass them implicitly to MLIR API's that require them.
function activate(ctx::Context)
    stack = get!(task_local_storage(), :mlir_context_stack) do
        return Context[]
    end::Vector{Context}
    Base.push!(stack, ctx)
    return nothing
end

function deactivate(ctx::Context)
    # compare handles directly, without calling into libMLIR
    current_context() === ctx || error("Deactivating wrong context")
    return Base.pop!(task_local_storage(:mlir_context_stack)::Vector{Context})
end

function has_context()
    return haskey(task_local_storage(), :mlir_context_stack) &&
           !Base.isempty(task_local_storage(:mlir_context_stack)::Vector{Context})
end

function current_context(; throw_error::Core.Bool=true)
    if !has_context()
        throw_error && error("No MLIR context is active")
        return nothing
    end
    return last(task_local_storage(:mlir_context_stack)::Vector{Context})
end

macro with_context(ctx, body)
    quote
        ctx = $(esc(ctx))
        $activate(ctx)
        try
            $(esc(body))
        finally
            $deactivate(ctx)
        end
    end
end
