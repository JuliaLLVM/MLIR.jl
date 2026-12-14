@checked struct Context
    ref::API.MlirContext
    # the library that created the context, which API calls with it use
    library::Library
end

# the libraries of the contexts created by MLIR.jl, to find the library of a context that
# the C API returns (e.g., the context of an operation)
const context_libraries = MLIR.Snapshot{Ptr{Cvoid},Library}()

function Context(ref::API.MlirContext)
    # with one library, there is nothing to look up
    lib = MLIR.only_library[]
    lib === nothing || return Context(ref, lib)
    return Context(ref, lookup_context_library(ref))
end

function lookup_context_library(ref::API.MlirContext)
    lib = get(context_libraries[], ref.ptr, nothing)
    return lib === nothing ? MLIR.library() : lib
end

MLIR.argument_library(ctx::Context) = ctx.library

"""
    Context(registry=nothing; threading = false, library = MLIR.library())

Creates an MLIR context using `library` (see [`MLIR.Library`](@ref)), with the dialects
of `registry`, or none.
"""
function Context(registry=nothing; threading::Bool=false, library::Library=MLIR.library())
    MLIR.library!(library) do
        registry = something(registry, DialectRegistry())
        ref = if library.version >= v"17"
            mark_alloc(API.mlirContextCreateWithRegistry(registry, threading))
        else
            ref = mark_alloc(API.mlirContextCreate())
            API.mlirContextAppendDialectRegistry(ref, registry)
            API.mlirContextEnableMultithreading(ref, threading)
            ref
        end
        MLIR.update!(context_libraries) do dict
            dict[ref.ptr] = library
        end
        MLIR.context_created!(library)
        return Context(ref, library)
    end
end

"""
    dispose(ctx::Context)

Disposes the given context and releases its resources.
After calling this function, the context must not be used anymore.
"""
function dispose(ctx::Context)
    # deactivate(ctx)
    created = MLIR.update!(context_libraries) do dict
        pop!(dict, ctx.ref.ptr, nothing) !== nothing
    end
    ret = mark_dispose(API.mlirContextDestroy, ctx)
    created && MLIR.context_destroyed!(ctx.library)
    return ret
end

Base.cconvert(::Core.Type{API.MlirContext}, c::Context) = c
Base.unsafe_convert(::Core.Type{API.MlirContext}, c::Context) = mark_use(c).ref

Base.:(==)(a::Context, b::Context) = API.mlirContextEqual(a, b)

function enable_multithreading!(enable::Bool=true; context::Context=current_context())
    API.mlirContextEnableMultithreading(context, enable)
    return context
end

# Global state

# to simplify the API, we maintain a stack of contexts in task local storage
# and pass them implicitly to MLIR API's that require them.
function activate(ctx::Context)
    stack = get!(task_local_storage(), :MLIR_jl_context_stack) do
        return Context[]
    end::Vector{Context}
    Base.push!(stack, ctx)
    MLIR.push_library!(ctx.library)
    return nothing
end

function deactivate(ctx::Context)
    current_context() == ctx || error("Deactivating wrong context")
    MLIR.pop_library!(ctx.library)
    return Base.pop!(task_local_storage(:MLIR_jl_context_stack)::Vector{Context})
end

function has_context()
    return haskey(task_local_storage(), :MLIR_jl_context_stack) &&
           !Base.isempty(task_local_storage(:MLIR_jl_context_stack)::Vector{Context})
end

function current_context(; throw_error::Core.Bool=true)
    if !has_context()
        throw_error && error("No MLIR context is active")
        return nothing
    end
    return last(task_local_storage(:MLIR_jl_context_stack)::Vector{Context})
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
