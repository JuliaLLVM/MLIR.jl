@checked struct Dialect
    ref::API.MlirDialect
end

Base.cconvert(::Core.Type{API.MlirDialect}, dialect::Dialect) = dialect
Base.unsafe_convert(::Core.Type{API.MlirDialect}, dialect::Dialect) = dialect.ref

function Base.:(==)(a::Dialect, b::Dialect; session::Session=default_session())
    return API.mlirDialectEqual(session, a, b)
end

function context(dialect::Dialect; session::Session=default_session())
    return Context(API.mlirDialectGetContext(session, dialect))
end
function namespace(dialect::Dialect; session::Session=default_session())
    return String(API.mlirDialectGetNamespace(session, dialect))
end

function Base.show(io::IO, dialect::Dialect; session::Session=default_session())
    return print(io, "Dialect(\"", namespace(dialect; session), "\")")
end

function allow_unregistered_dialects(; session::Session=default_session(), context::Context=current_context())
    return API.mlirContextGetAllowUnregisteredDialects(session, context)
end
function allow_unregistered_dialects!(
    allow::Bool=true; session::Session=default_session(), context::Context=current_context()
)
    return API.mlirContextSetAllowUnregisteredDialects(session, context, allow)
end

function num_registered_dialects(; session::Session=default_session(), context::Context=current_context())
    return API.mlirContextGetNumRegisteredDialects(session, context)
end
function num_loaded_dialects(; session::Session=default_session(), context::Context=current_context())
    return API.mlirContextGetNumLoadedDialects(session, context)
end

function load_all_available_dialects(; session::Session=default_session(), context::Context=current_context())
    return API.mlirContextLoadAllAvailableDialects(session, context)
end

function get_or_load_dialect!(name::String; session::Session=default_session(), context::Context=current_context())
    dialect = API.mlirContextGetOrLoadDialect(session, context, name)
    mlirIsNull(dialect) && error("could not load dialect $name")
    return Dialect(dialect)
end

@checked struct DialectHandle
    ref::API.MlirDialectHandle
end

function DialectHandle(s::Symbol; session::Session=default_session())
    s = Symbol("mlirGetDialectHandle__", s, "__")
    return DialectHandle(getproperty(API, s)(session))
end

Base.cconvert(::Core.Type{API.MlirDialectHandle}, handle::DialectHandle) = handle
Base.unsafe_convert(::Core.Type{API.MlirDialectHandle}, handle::DialectHandle) = handle.ref

function namespace(handle::DialectHandle; session::Session=default_session())
    return String(API.mlirDialectHandleGetNamespace(session, handle))
end

function get_or_load_dialect!(
    handle::DialectHandle; session::Session=default_session(), context::Context=current_context()
)
    dialect = API.mlirDialectHandleLoadDialect(session, handle, context)
    mlirIsNull(dialect) && error("could not load dialect from handle $handle")
    return Dialect(dialect)
end

function register_dialect!(
    handle::DialectHandle; session::Session=default_session(), context::Context=current_context()
)
    return API.mlirDialectHandleRegisterDialect(session, handle, context)
end
function load_dialect!(handle::DialectHandle; session::Session=default_session(), context::Context=current_context())
    return Dialect(API.mlirDialectHandleLoadDialect(session, handle, context))
end

@checked struct DialectRegistry
    ref::API.MlirDialectRegistry
end

function DialectRegistry(; session::Session=default_session())
    return DialectRegistry(mark_alloc(API.mlirDialectRegistryCreate(session)))
end

function dispose(registry::DialectRegistry; session::Session=default_session())
    return API.mlirDialectRegistryDestroy(session, registry.ref)
end

Base.cconvert(::Core.Type{API.MlirDialectRegistry}, registry::DialectRegistry) = registry
function Base.unsafe_convert(
    ::Core.Type{API.MlirDialectRegistry}, registry::DialectRegistry
)
    return mark_use(registry).ref
end

function Base.push!(registry::DialectRegistry, handle::DialectHandle; session::Session=default_session())
    return API.mlirDialectHandleInsertDialect(session, handle, registry)
end

# TODO(#2245) is `append!` the right name?
function Base.append!(registry::DialectRegistry; session::Session=default_session(), context::Context)
    return API.mlirContextAppendDialectRegistry(session, context, registry)
end
