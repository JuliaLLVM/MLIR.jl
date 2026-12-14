@checked struct Location
    ref::API.MlirLocation
end

function Location(; session::Session=default_session(), context::Context=current_context())
    return Location(API.mlirLocationUnknownGet(session, context))
end

function Location(
    filename, line, column; session::Session=default_session(), context::Context=current_context()
)
    return Location(API.mlirLocationFileLineColGet(session, context, filename, line, column))
end

function Location(
    callee::Location, caller::Location; session::Session=default_session(), context::Context=current_context()
)
    return Location(API.mlirLocationCallSiteGet(session, callee, caller))
end

function Location(
    name::String, location::Location; session::Session=default_session(), context::Context=current_context()
)
    return Location(API.mlirLocationNameGet(session, context, name, location))
end

Base.cconvert(::Core.Type{API.MlirLocation}, location::Location) = location
Base.unsafe_convert(::Core.Type{API.MlirLocation}, location::Location) = location.ref

function Base.:(==)(a::Location, b::Location; session::Session=default_session())
    return API.mlirLocationEqual(session, a, b)
end
function context(location::Location; session::Session=default_session())
    return Context(API.mlirLocationGetContext(session, location))
end

function Base.show(io::IO, location::Location; session::Session=default_session())
    c_print_callback = @cfunction(API.print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    print(io, "Location(#= ")
    API.mlirLocationPrint(session, location, c_print_callback, ref)
    return print(io, " =#)")
end

# TODO(#2245): rename to merge?
function fuse(
    locations::Vector{Location}, metadata; session::Session=default_session(), context::Context=current_context()
)
    return Location(
        API.mlirLocationFusedGet(session, context, length(locations), locations, metadata)
    )
end
