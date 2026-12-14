@checked struct Identifier
    ref::API.MlirIdentifier
end

"""
    Identifier(context, str)

Gets an identifier with the given string value.
"""
function Identifier(str::String; session::Session=default_session(), context::Context=current_context())
    return Identifier(API.mlirIdentifierGet(session, context, str))
end

Base.cconvert(::Core.Type{API.MlirIdentifier}, id::Identifier) = id
Base.unsafe_convert(::Core.Type{API.MlirIdentifier}, id::Identifier) = id.ref

"""
    ==(ident, other)

Checks whether two identifiers are the same.
"""
function Base.:(==)(a::Identifier, b::Identifier; session::Session=default_session())
    return API.mlirIdentifierEqual(session, a, b)
end

"""
    context(ident)

Returns the context associated with this identifier
"""
function context(id::Identifier; session::Session=default_session())
    return Context(API.mlirIdentifierGetContext(session, id.identifier))
end

"""
    String(ident)

Gets the string value of the identifier.
"""
function Base.String(id::Identifier; session::Session=default_session())
    return String(API.mlirIdentifierStr(session, id.identifier))
end
