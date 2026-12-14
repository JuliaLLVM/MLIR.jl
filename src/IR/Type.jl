@checked struct Type
    ref::API.MlirType
end

Base.cconvert(::Core.Type{API.MlirType}, type::Type) = type
Base.unsafe_convert(::Core.Type{API.MlirType}, type::Type) = type.ref

"""
    Base.parse(type; context=current_context())

Parses a type. The type is owned by the context.
"""
function Base.parse(
    ::Core.Type{Type}, s; context::Context=current_context(), session::Session=default_session()
)
    return Type(API.mlirTypeParseGet(session, context, s))
end

"""
    ==(t1, t2)

Checks if two types are equal.
"""
Base.:(==)(a::Type, b::Type; session::Session=default_session()) = API.mlirTypeEqual(session, a, b)

"""
    context(type)

Gets the context that a type was created with.
"""
context(type::Type; session::Session=default_session()) = Context(API.mlirTypeGetContext(session, type))

"""
    typeid(type)

Gets the type ID of the type.
"""
typeid(type::Type; session::Session=default_session()) = TypeID(API.mlirTypeGetTypeID(session, type))

# None type
"""
    Type(::Core.Type{Nothing}; context=current_context())

Creates a None type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Nothing}; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirNoneTypeGet(session, context))

"""
    mlirTypeIsANone(type)

Checks whether the given type is a None type.
"""
isnone(type::Type; session::Session=default_session()) = API.mlirTypeIsANone(session, type)

# Index type
"""
    IndexType(; context=current_context())

Creates an index type in the given context. The type is owned by the context.
"""
IndexType(; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirIndexTypeGet(session, context))

"""
    isindex(type)

Checks whether the given type is an index type.
"""
isindex(type::Type; session::Session=default_session()) = API.mlirTypeIsAIndex(session, type)

"""
    Type(T::Core.Type{Bool}; context=current_context()

Creates a 1-bit signless integer type in the context. The type is owned by the context.
"""
function Type(::Core.Type{Bool}; context::Context=current_context(), session::Session=default_session())
    return Type(API.mlirIntegerTypeGet(session, context, 1))
end

# Integer types
"""
    Type(T::Core.Type{<:Integer}; context=current_context()

Creates a signless integer type of the given bitwidth in the context. The type is owned by the context.
"""
function Type(T::Core.Type{<:Integer}; context::Context=current_context(), session::Session=default_session())
    return Type(API.mlirIntegerTypeGet(session, context, sizeof(T) * 8))
end

"""
    Type(T::Core.Type{<:Signed}; context=current_context()

Creates a signed integer type of the given bitwidth in the context. The type is owned by the context.
"""
function Type(T::Core.Type{<:Signed}; context::Context=current_context(), session::Session=default_session())
    return Type(API.mlirIntegerTypeGet(session, context, sizeof(T) * 8))
end

"""
    Type(T::Core.Type{<:Unsigned}; context=current_context()

Creates an unsigned integer type of the given bitwidth in the context. The type is owned by the context.
"""
function Type(T::Core.Type{<:Unsigned}; context::Context=current_context(), session::Session=default_session())
    return Type(API.mlirIntegerTypeUnsignedGet(session, context, sizeof(T) * 8))
end

"""
    isinteger(type)

Checks whether the given type is an integer type.
"""
isinteger(type::Type; session::Session=default_session()) = API.mlirTypeIsAInteger(session, type)

"""
    issigned(type)

Checks whether the given integer type is signed.
"""
issigned(type::Type; session::Session=default_session()) = API.mlirIntegerTypeIsSigned(session, type)

"""
    issignless(type)

Checks whether the given integer type is signless.
"""
issignless(type::Type; session::Session=default_session()) = API.mlirIntegerTypeIsSignless(session, type)

"""
    isunsigned(type)

Checks whether the given integer type is unsigned.
"""
isunsigned(type::Type; session::Session=default_session()) = API.mlirIntegerTypeIsUnsigned(session, type)

"""
    bitwidth(type)

Returns the bitwidth of an integer type.
"""
function bitwidth(type::Type; session::Session=default_session())
    @assert isinteger(type; session) "expected an integer type"
    return API.mlirIntegerTypeGetWidth(session, type)
end

# Floating point types
"""
    Float8E5M2(; context=current_context())

Creates an f8E5M2 type in the given context. The type is owned by the context.
"""
Float8E5M2(; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirFloat8E5M2TypeGet(session, context))

"""
    Float8E4M3FN(; context=current_context())

Creates an f8E4M3FN type in the given context. The type is owned by the context.
"""
Float8E4M3FN(; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirFloat8E4M3FNTypeGet(session, context))

"""
BFloat16Type(; context=current_context())

Creates a bf16 type in the given context. The type is owned by the context.
"""
BFloat16Type(; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirBF16TypeGet(session, context))

"""
    Type(::Core.Type{Float16}; context=current_context())

Creates an f16 type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Float16}; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirF16TypeGet(session, context))

if isdefined(Core, :BFloat16)
    """
        Type(::Core.Type{Core.BFloat16}; context=current_context())

    Creates an bf16 type in the given context. The type is owned by the context.
    """
    function Type(::Core.Type{Core.BFloat16}; context::Context=current_context(), session::Session=default_session())
        return BFloat16Type(; context, session)
    end
end

"""
    Type(Core.Type{Float32}; context=current_context())

Creates an f32 type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Float32}; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirF32TypeGet(session, context))

"""
    Type(Core.Type{Float64}; context=current_context())

Creates a f64 type in the given context. The type is owned by the context.
"""
Type(::Core.Type{Float64}; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirF64TypeGet(session, context))

"""
    isf8e5m2(type)

Checks whether the given type is an f8E5M2 type.
"""
isf8e5m2(type::Type; session::Session=default_session()) = API.mlirTypeIsAFloat8E5M2(session, type)

"""
    isf8e4m3fn(type)

Checks whether the given type is an f8E4M3FN type.
"""
isf8e4m3fn(type::Type; session::Session=default_session()) = API.mlirTypeIsAFloat8E4M3FN(session, type)

"""
    isf8e4m3b11fnuz(type)

Checks whether the given type is an f8E4M3B11FNUZ type.
"""
isf8e4m3b11fnuz(type::Type; session::Session=default_session()) = API.mlirTypeIsAFloat8E4M3B11FNUZ(session, type)

"""
    isf8e5m2fnuz(type)

Checks whether the given type is an f8E5M2FNUZ type.
"""
isf8e5m2fnuz(type::Type; session::Session=default_session()) = API.mlirTypeIsAFloat8E5M2FNUZ(session, type)

"""
    isf8e4m3fnuz(type)

Checks whether the given type is an f8E4M3FNUZ type.
"""
isf8e4m3fnuz(type::Type; session::Session=default_session()) = API.mlirTypeIsAFloat8E4M3FNUZ(session, type)

"""
    isbf16(type)

Checks whether the given type is a bf16 type.
"""
isbf16(type::Type; session::Session=default_session()) = API.mlirTypeIsABF16(session, type)

"""
    isf16(type)

Checks whether the given type is an f16 type.
"""
isf16(type::Type; session::Session=default_session()) = API.mlirTypeIsAF16(session, type)

"""
    isf32(type)

Checks whether the given type is an f32 type.
"""
isf32(type::Type; session::Session=default_session()) = API.mlirTypeIsAF32(session, type)

"""
    isf64(type)

Checks whether the given type is an f64 type.
"""
isf64(type::Type; session::Session=default_session()) = API.mlirTypeIsAF64(session, type)

"""
    istf32(type)

Checks whether the given type is an tf32 type.
"""
istf32(type::Type; session::Session=default_session()) = API.mlirTypeIsATF32(session, type)

# Complex types
"""
    Type(Complex{T}) where {T}

Creates a complex type with the given element type in the same context as the element type. The type is owned by the context.
"""
Type(::Core.Type{Complex{T}}; session::Session=default_session()) where {T} =
    Type(API.mlirComplexTypeGet(session, Type(T; session)))

"""
    iscomplex(type)

Checks whether the given type is a Complex type.
"""
iscomplex(type::Type; session::Session=default_session()) = API.mlirTypeIsAComplex(session, type)

# Shaped types
"""
    isshaped(type)

Checks whether the given type is a Shaped type.
"""
isshaped(type::Type; session::Session=default_session()) = API.mlirTypeIsAShaped(session, type)

"""
    hasrank(type)

Checks whether the given shaped type is ranked.
"""
hasrank(type::Type; session::Session=default_session()) = API.mlirShapedTypeHasRank(session, type)

"""
    ndims(type)

Returns the rank of the given ranked shaped type.
"""
function Base.ndims(type::Type; session::Session=default_session())
    @assert isshaped(type; session) && hasrank(type; session) "expected a ranked shaped type"
    return API.mlirShapedTypeGetRank(session, type)
end

"""
    hasstaticshape(type)

Checks whether the given shaped type has a static shape.
"""
hasstaticshape(type::Type; session::Session=default_session()) = API.mlirShapedTypeHasStaticShape(session, type)

"""
    isdyndim(type, i)

Checks wither the `i`-th dimension of the given shaped type is dynamic.
"""
isdyndim(type::Type, i::Int; session::Session=default_session()) = API.mlirShapedTypeIsDynamicDim(session, type, i - 1)

"""
    size(type, i)

Returns the `i`-th dimension of the given ranked shaped type.
"""
function Base.size(type::Type, i::Int; session::Session=default_session())
    @assert isshaped(type; session) "expected a shaped type"
    return API.mlirShapedTypeGetDimSize(session, type, i - 1)
end

Base.size(type::Type; session::Session=default_session()) =
    Tuple(size(type, i; session) for i in 1:ndims(type; session))

"""
    isdynsize(size)

Checks whether the given value is used as a placeholder for dynamic sizes in shaped types.
"""
isdynsize(size; session::Session=default_session()) = API.mlirShapedTypeIsDynamicSize(session, size)

"""
    dynsize()

Returns the value indicating a dynamic size in a shaped type. Prefer [`isdynsize`](@ref) to direct comparisons with this value.
"""
dynsize(; session::Session=default_session()) = API.mlirShapedTypeGetDynamicSize(session)

"""
    mlirShapedTypeIsDynamicStrideOrOffset(val)

Checks whether the given value is used as a placeholder for dynamic strides and offsets in shaped types.
"""
isdynstrideoroffset(val; session::Session=default_session()) = API.mlirShapedTypeIsDynamicStrideOrOffset(session, val)

"""
    mlirShapedTypeGetDynamicStrideOrOffset()

Returns the value indicating a dynamic stride or offset in a shaped type. Prefer [`isdynstrideoroffset`](@ref) to direct comparisons with this value.
"""
dynstrideoroffset(; session::Session=default_session()) = API.mlirShapedTypeGetDynamicStrideOrOffset(session)

# Vector type
"""
    VectorType(rank, shape, elementType; location=Location(), check=false)

Creates a vector type of the shape identified by its rank and dimensions, with the given element type in the same context as the element type.
The type is owned by the context. If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function VectorType(
    rank,
    shape,
    elem_type;
    session::Session=default_session(),
    location::Location=Location(; session),
    check::Bool=false,
)
    return Type(
        if check
            API.mlirVectorTypeGetChecked(session, location, rank, shape, elem_type)
        else
            API.mlirVectorTypeGet(session, rank, shape, elem_type)
        end,
    )
end

"""
    isvector(type)

Checks whether the given type is a Vector type.
"""
isvector(type::Type; session::Session=default_session()) = API.mlirTypeIsAVector(session, type)

# Tensor type
"""
    TensorType(shape, elementType, encoding=Attribute(); location=Location(), check=false)

Creates a tensor type of a fixed rank with the given shape, element type, and optional encoding in the same context as the element type.
The type is owned by the context. Tensor types without any specific encoding field should assign [`MLIR.API.mlirAttributeGetNull`](@ref) to this parameter.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
Base.@nospecializeinfer function TensorType(
    shape::Vector{Int},
    @nospecialize(elem_type::Type),
    encoding=nothing;
    session::Session=default_session(),
    location::Location=Location(; session),
    check::Bool=false,
)
    encoding = isnothing(encoding) ? Attribute(; session) : encoding
    rank = length(shape)
    return Type(
        if check
            API.mlirRankedTensorTypeGetChecked(session, location, rank, shape, elem_type, encoding)
        else
            API.mlirRankedTensorTypeGet(session, rank, shape, elem_type, encoding)
        end,
    )
end

"""
    TensorType(elementType)

Creates an unranked tensor type with the given element type in the same context as the element type. The type is owned by the context.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function TensorType(
    elem_type::Type; session::Session=default_session(), location::Location=Location(; session), check::Bool=false
)
    return Type(
        if check
            API.mlirUnrankedTensorTypeGetChecked(session, location, elem_type)
        else
            API.mlirUnrankedTensorTypeGet(session, elem_type)
        end,
    )
end

# TODO(#2245) maybe add these helper methods?
# Type(a::AbstractArray{T}) where {T} = Type(Type(T), size(a))
# Type(::Core.Type{<:AbstractArray{T,N}}, dims) where {T,N} =
#     Type(API.mlirRankedTensorTypeGetChecked(session,
#         Location(),
#         N, collect(dims),
#         Type(T),
#         Attribute(),
#     ))
# Type(element_type::Type, dims) =
#     Type(API.mlirRankedTensorTypeGetChecked(session,
#         Location(),
#         length(dims), collect(dims),
#         element_type,
#         Attribute(),
#     ))

"""
    istensor(type)

Checks whether the given type is a Tensor type.
"""
istensor(type::Type; session::Session=default_session()) = API.mlirTypeIsATensor(session, type)

"""
    isrankedtensor(type)

Checks whether the given type is a ranked tensor type.
"""
isrankedtensor(type::Type; session::Session=default_session()) = API.mlirTypeIsARankedTensor(session, type)

"""
    isunrankedtensor(type)

Checks whether the given type is an unranked tensor type.
"""
isunrankedtensor(type::Type; session::Session=default_session()) = API.mlirTypeIsAUnrankedTensor(session, type)

"""
    encoding(type)

Gets the 'encoding' attribute from the ranked tensor type, returning a `nothing` if none.
"""
function encoding(type::Type; session::Session=default_session())
    @assert isrankedtensor(type; session) "expected a ranked tensor type"
    attr = API.mlirRankedTensorTypeGetEncoding(session, type)
    return mlirIsNull(attr) ? nothing : Attribute(attr)
end

# Memref type
"""
    MemRefType(elementType, rank, shape, layout, memorySpace; location=Location(), check=false)

Creates a MemRef type with the given rank and shape, a potentially empty list of affine layout maps, the given memory space and element type, in the same context as element type.
The type is owned by the context. If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function MemRefType(
    elem_type::Type,
    shape,
    layout,
    memspace;
    session::Session=default_session(),
    location::Location=Location(; session),
    check::Bool=false,
)
    if check
        Type(API.mlirMemRefTypeGetChecked(session, location, elem_type, length(shape), shape, layout, memspace))
    else
        Type(API.mlirMemRefTypeGet(session, elem_type, length(shape), shape, layout, memspace))
    end
end

"""
    MemRefType(elementType, rank, shape, memorySpace; location=Location(), check=false)

Creates a MemRef type with the given rank, shape, memory space and element type in the same context as the element type.
The type has no affine maps, i.e. represents a default row-major contiguous memref. The type is owned by the context.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function MemRefType(
    elem_type::Type,
    shape,
    memspace;
    session::Session=default_session(),
    location::Location=Location(; session),
    check::Bool=false,
)
    if check
        Type(API.mlirMemRefTypeContiguousGetChecked(session, location, elem_type, length(shape), shape, memspace))
    else
        Type(API.mlirMemRefTypeContiguousGet(session, elem_type, length(shape), shape, memspace))
    end
end

"""
    MemRefType(elementType, memorySpace)

Creates an Unranked MemRef type with the given element type and in the given memory space. The type is owned by the context of element type.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function MemRefType(
    elem_type::Type,
    memspace;
    session::Session=default_session(),
    location::Location=Location(; session),
    check::Bool=false,
)
    if check
        Type(API.mlirUnrankedMemRefTypeGetChecked(session, location, elem_type, memspace))
    else
        Type(API.mlirUnrankedMemRefTypeGet(session, elem_type, memspace))
    end
end

function MemRefType(T::Core.Type, args...; session::Session=default_session(), kwargs...)
    return MemRefType(Type(T; session), args...; session, kwargs...)
end

"""
    ismemref(type)

Checks whether the given type is a MemRef type.
"""
ismemref(type::Type; session::Session=default_session()) = API.mlirTypeIsAMemRef(session, type)

"""
    mlirTypeIsAUnrankedMemRef(type)

Checks whether the given type is an UnrankedMemRef type.
"""
isunrankedmemref(type::Type; session::Session=default_session()) = API.mlirTypeIsAUnrankedMemRef(session, type)

"""
    layout(type)

Returns the layout of the given MemRef type.
"""
function layout(type::Type; session::Session=default_session())
    @assert ismemref(type; session) "expected a MemRef type"
    return Attribute(API.mlirMemRefTypeGetLayout(session, type))
end

"""
    affinemap(type)

Returns the affine map of the given MemRef type.
"""
function affinemap(type::Type; session::Session=default_session())
    @assert ismemref(type; session) "expected a MemRef type"
    return AffineMap(API.mlirMemRefTypeGetAffineMap(session, type))
end

"""
    mlirMemRefTypeGetMemorySpace(type)

Returns the memory space of the given MemRef type.
"""
function memspace(type::Type; session::Session=default_session())
    @assert ismemref(type; session) "expected a MemRef type"
    if isunrankedmemref(type; session)
        Attribute(API.mlirUnrankedMemrefGetMemorySpace(session, type))
    else
        Attribute(API.mlirMemRefTypeGetMemorySpace(session, type))
    end
end

# Tuple type
"""
    Type(elements; context=current_context())
    Type(::Core.Type{<:Tuple{T...}}; context=current_context())

Creates a tuple type that consists of the given list of elemental types. The type is owned by the context.
"""
Type(elements::Vector{Type}; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirTupleTypeGet(session, context, length(elements), elements))
function Type(
    @nospecialize(elements::NTuple{N,Type}); context::Context=current_context(), session::Session=default_session()
) where {N}
    return Type(collect(elements); context, session)
end
function Type(T::Core.Type{<:Tuple}; context::Context=current_context(), session::Session=default_session())
    return Type(map(t -> Type(t; session), T.parameters); context, session)
end

"""
    istuple(type)

Checks whether the given type is a tuple type.
"""
istuple(type::Type; session::Session=default_session()) = API.mlirTypeIsATuple(session, type)

# Function type
"""
    isfunction(type)

Checks whether the given type is a function type.
"""
isfunction(type::Type; session::Session=default_session()) = API.mlirTypeIsAFunction(session, type)

"""
    FunctionType(inputs, results; context=current_context())

Creates a function type, mapping a list of input types to result types.
"""
function FunctionType(inputs, results; context::Context=current_context(), session::Session=default_session())
    return Type(
        API.mlirFunctionTypeGet(session, context, length(inputs), inputs, length(results), results)
    )
end

# TODO(#2245) maybe add this helper method?
# Type(ft::Pair) = Type(API.mlirFunctionTypeGet(session, context(),
#     length(ft.first), [Type(t) for t in ft.first],
#     length(ft.second), [Type(t) for t in ft.second]))

"""
    ninputs(type)

Returns the number of input types.
"""
function ninputs(type::Type; session::Session=default_session())
    @assert isfunction(type; session) "cannot get the number of inputs on type $(type), expected a function type"
    return API.mlirFunctionTypeGetNumInputs(session, type)
end

"""
    nresults(type)

Returns the number of result types.
"""
function nresults(type::Type; session::Session=default_session())
    @assert isfunction(type; session) "cannot get the number of results on type $(type), expected a function type"
    return API.mlirFunctionTypeGetNumResults(session, type)
end

"""
    input(type, i)

Returns the `i`-th input type.
"""
function input(type::Type, i; session::Session=default_session())
    @assert isfunction(type; session) "cannot get input on type $(type), expected a function type"
    return Type(API.mlirFunctionTypeGetInput(session, type, i - 1))
end

"""
    result(type, i)

Returns the `i`-th result type.
"""
function result(type::Type, i=1; session::Session=default_session())
    @assert isfunction(type; session) "cannot get result on type $(type), expected a function type"
    return Type(API.mlirFunctionTypeGetResult(session, type, i - 1))
end

# Opaque type
"""
    OpaqueType(dialectNamespace, typeData; context=current_context())

Creates an opaque type in the given context associated with the dialect identified by its namespace. The type contains opaque byte data of the specified length (data need not be null-terminated).
"""
OpaqueType(namespace, data; context::Context=current_context(), session::Session=default_session()) =
    Type(API.mlirOpaqueTypeGet(session, context, namespace, data))

"""
    isopaque(type)

Checks whether the given type is an opaque type.
"""
isopaque(type::Type; session::Session=default_session()) = API.mlirTypeIsAOpaque(session, type)

"""
    mlirOpaqueTypeGetDialectNamespace(type)

Returns the namespace of the dialect with which the given opaque type is associated. The namespace string is owned by the context.
"""
namespace(type::Type; session::Session=default_session()) = String(API.mlirOpaqueTypeGetDialectNamespace(session, type))

"""
    mlirOpaqueTypeGetData(type)

Returns the raw data as a string reference. The data remains live as long as the context in which the type lives.
"""
data(type::Type; session::Session=default_session()) = String(API.mlirOpaqueTypeGetData(session, type))

function Base.eltype(type::Type; session::Session=default_session())
    if isshaped(type; session)
        Type(API.mlirShapedTypeGetElementType(session, type))
    elseif iscomplex(type; session)
        Type(API.mlirComplexTypeGetElementType(session, type))
    else
        type
    end
end

function Base.length(type::Type; session::Session=default_session())
    if istuple(type; session)
        API.mlirTupleTypeGetNumTypes(session, type)
    else
        nothing
    end
end

function Base.getindex(type::Type, i; session::Session=default_session())
    if istuple(type; session)
        Type(API.mlirTupleTypeGetType(session, type, i - 1))
    else
        nothing
    end
end

function julia_type(type::Type; session::Session=default_session())
    if isinteger(type; session)
        width = bitwidth(type; session)
        if issignless(type; session) || issigned(type; session)
            if width == 1
                return Bool
            elseif width == 8
                return Int8
            elseif width == 16
                return Int16
            elseif width == 32
                return Int32
            elseif width == 64
                return Int64
            elseif width == 128
                return Int128
            else
                throw("could not convert signed $width-bit integer type to julia")
            end
        else
            if width == 8
                return UInt8
            elseif width == 16
                return UInt16
            elseif width == 32
                return UInt32
            elseif width == 64
                return UInt64
            elseif width == 128
                return UInt128
            else
                throw("could not convert unsigned $width-bit integer type to julia")
            end
        end
    elseif isbf16(type; session)
        Core.BFloat16
    elseif isf16(type; session)
        Float16
    elseif isf32(type; session)
        Float32
    elseif isf64(type; session)
        Float64
    elseif isnone(type; session)
        Nothing
    elseif iscomplex(type; session)
        Complex{julia_type(eltype(type; session); session)}
    elseif isshaped(type; session)
        if !hasrank(type; session)
            throw("don't know yet how to convert unranked tensor type to julia")
        end
        T = julia_type(eltype(type; session); session)
        N = ndims(type; session)
        AbstractArray{T,N}
    elseif istuple(type; session)
        Tuple{[julia_type(getindex(type, i; session); session) for i in 1:length(type; session)]...}
    else
        throw("could not convert type $type to julia")
    end
end

"""
    print(io, type)

Print `type` in MLIR's textual form, e.g. `memref<1024xi32>`. Unlike [`show`](@ref),
this emits just the type, which is what you want when interpolating it into MLIR
source text.
"""
function Base.print(io::IO, type::Type; session::Session=default_session())
    c_print_callback = @cfunction(print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    API.mlirTypePrint(session, type, c_print_callback, ref)
    return nothing
end

function Base.show(io::IO, type::Type; session::Session=default_session())
    print(io, "Type(#= ")
    print(io, type; session)
    return print(io, " =#)")
end
