@checked struct TypeID
    ref::API.MlirTypeID
end

TypeID(type::Type; session::Session=default_session()) = TypeID(API.mlirTypeGetTypeID(session, type))

# mlirTypeIDCreate

Base.cconvert(::Core.Type{API.MlirTypeID}, typeid::TypeID) = typeid
Base.unsafe_convert(::Core.Type{API.MlirTypeID}, typeid::TypeID) = typeid.ref

"""
    ==(typeID1, typeID2)

Checks if two type ids are equal.
TypeIDs are uniqued pointers in MLIR, so this compares the raw pointers and needs no `Session`.
"""
Base.:(==)(a::TypeID, b::TypeID) = a.ref.ptr == b.ref.ptr

"""
    hash(typeID, h)

Returns the hash value of the type id, consistent with `==` (pointer identity).
"""
Base.hash(typeid::TypeID, h::UInt) = hash(typeid.ref.ptr, h)

@checked struct TypeIDAllocator
    ref::API.MlirTypeIDAllocator
end

function TypeIDAllocator(; session::Session=default_session())
    return TypeIDAllocator(mark_alloc(API.mlirTypeIDAllocatorCreate(session)))
end

function dispose(alloc::TypeIDAllocator; session::Session=default_session())
    return mark_dispose(API.mlirTypeIDAllocatorDestroy(session, alloc))
end

Base.cconvert(::Core.Type{API.MlirTypeIDAllocator}, alloc::TypeIDAllocator) = alloc
function Base.unsafe_convert(::Core.Type{API.MlirTypeIDAllocator}, alloc::TypeIDAllocator)
    return mark_use(alloc).ref
end

function TypeID(alloc::TypeIDAllocator; session::Session=default_session())
    return TypeID(mark_alloc(API.mlirTypeIDAllocatorAllocateTypeID(session, alloc)))
end
