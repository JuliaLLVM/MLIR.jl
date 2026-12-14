# ref is allowed to be null
struct Attribute
    ref::API.MlirAttribute
end

"""
    Attribute()

Returns an empty attribute.
"""
Attribute(; session::Session=default_session()) = Attribute(API.mlirAttributeGetNull(session))

Attribute(attr::Attribute; session::Session=default_session()) = attr

Base.cconvert(::Core.Type{API.MlirAttribute}, attr::Attribute) = attr
Base.unsafe_convert(::Core.Type{API.MlirAttribute}, attr::Attribute) = attr.ref

"""
    parse(::Core.Type{Attribute}, str; context=current_context())

Parses an attribute. The attribute is owned by the context.
"""
function Base.parse(
    ::Core.Type{Attribute}, str; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(API.mlirAttributeParseGet(session, context, str))
end

"""
    ==(a1, a2)

Checks if two attributes are equal.
"""
function Base.:(==)(a::Attribute, b::Attribute; session::Session=default_session())
    return API.mlirAttributeEqual(session, a, b)
end

"""
    context(attribute)

Gets the context that an attribute was created with.
"""
function context(attr::Attribute; session::Session=default_session())
    return Context(API.mlirAttributeGetContext(session, attr))
end

"""
    type(attribute)

Gets the type of this attribute.
"""
type(attr::Attribute; session::Session=default_session()) = Type(API.mlirAttributeGetType(session, attr))

"""
    typeid(attribute)

Gets the type id of the attribute.
"""
typeid(attr::Attribute; session::Session=default_session()) = TypeID(API.mlirAttributeGetTypeID(session, attr))

"""
    isaffinemap(attr)

Checks whether the given attribute is an affine map attribute.
"""
isaffinemap(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAAffineMap(session, attr)

"""
    Attribute(affineMap)

Creates an affine map attribute wrapping the given map. The attribute belongs to the same context as the affine map.
"""
Attribute(map::AffineMap; session::Session=default_session()) = Attribute(API.mlirAffineMapAttrGet(session, map))

"""
    AffineMap(attr)

Returns the affine map wrapped in the given affine map attribute.
"""
function AffineMap(attr::Attribute; session::Session=default_session())
    return AffineMap(API.mlirAffineMapAttrGetValue(session, attr))
end

"""
    isarray(attr)

Checks whether the given attribute is an array attribute.
"""
isarray(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAArray(session, attr)

"""
    Attribute(elements; context=current_context())

Creates an array element containing the given list of elements in the given context.
"""
function Attribute(
    attrs::Vector{Attribute}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(API.mlirArrayAttrGet(session, context, length(attrs), attrs))
end

"""
    isdict(attr)

Checks whether the given attribute is a dictionary attribute.
"""
isdict(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsADictionary(session, attr)

"""
    Attribute(elements; context=current_context())

Creates a dictionary attribute containing the given list of elements in the provided context.
"""
function Attribute(attrs::Dict; session::Session=default_session(), context::Context=current_context())
    attrs = [NamedAttribute(k, Attribute(v; session); context, session) for (k, v) in attrs]
    return Attribute(API.mlirDictionaryAttrGet(session, context, length(attrs), attrs))
end

"""
    isfloat(attr)

Checks whether the given attribute is a floating point attribute.
"""
isfloat(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAFloat(session, attr)

"""
    Attribute(float; context=current_context(), location=Location(), check=false)

Creates a floating point attribute in the given context with the given double value and double-precision FP semantics.
If `check=true`, emits appropriate diagnostics on illegal arguments.
"""
function Attribute(
    f::T;
    session::Session=default_session(),
    context::Context=current_context(),
    location::Location=Location(; session),
    check::Bool=false,
) where {T<:AbstractFloat}
    if check
        Attribute(API.mlirFloatAttrDoubleGetChecked(session, location, Type(T; session), Float64(f)))
    else
        Attribute(API.mlirFloatAttrDoubleGet(session, context, Type(T; session), Float64(f)))
    end
end

"""
    Float64(attr)

Returns the value stored in the given floating point attribute, interpreting the value as double.
"""
function Base.Float64(attr::Attribute; session::Session=default_session())
    @assert isfloat(attr; session) "attribute $(attr) is not a floating point attribute"
    return API.mlirFloatAttrGetValueDouble(session, attr)
end

"""
    Attribute(complex; context=current_context(), location=Location(), check=false)

Creates a complex attribute in the given context with the given complex value and double-precision FP semantics.
"""
function Attribute(
    c::T;
    session::Session=default_session(),
    context::Context=current_context(),
    location::Location=Location(; session),
    check::Bool=false,
) where {T<:Complex}
    if check
        Attribute(
            API.mlirComplexAttrDoubleGetChecked(session,
                location, Type(T; session), Float64(real(c)), Float64(imag(c))
            ),
        )
    else
        Attribute(
            API.mlirComplexAttrDoubleGet(session, context, Type(T; session), Float64(real(c)), Float64(imag(c))),
        )
    end
end

"""
    isinteger(attr)

Checks whether the given attribute is an integer attribute.
"""
isinteger(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAInteger(session, attr)

"""
    Attribute(int)

Creates an integer attribute of the given type with the given integer value.
"""
function Attribute(i::T, type=nothing; session::Session=default_session()) where {T<:Integer}
    type = isnothing(type) ? Type(T; session) : type
    return Attribute(API.mlirIntegerAttrGet(session, type, Int64(i)))
end

"""
    Int64(attr)

Returns the value stored in the given integer attribute, assuming the value is of signed type and fits into a signed 64-bit integer.
"""
function Base.Int64(attr::Attribute; session::Session=default_session())
    @assert isinteger(attr; session) "attribute $(attr) is not an integer attribute"
    return API.mlirIntegerAttrGetValueInt(session, attr)
end

# TODO(#2244) mlirIntegerAttrGetValueSInt

"""
    UInt64(attr)

Returns the value stored in the given integer attribute, assuming the value is of unsigned type and fits into an unsigned 64-bit integer.
"""
function Base.UInt64(attr::Attribute; session::Session=default_session())
    @assert isinteger(attr; session) "attribute $(attr) is not an integer attribute"
    return API.mlirIntegerAttrGetValueUInt(session, attr)
end

"""
    isbool(attr)

Checks whether the given attribute is a bool attribute.
"""
isbool(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsABool(session, attr)

"""
    Attribute(value; context=current_context())

Creates a bool attribute in the given context with the given value.
"""
function Attribute(b::Bool; session::Session=default_session(), context::Context=current_context())
    return Attribute(API.mlirBoolAttrGet(session, context, b))
end

"""
    Bool(attr)

Returns the value stored in the given bool attribute.
"""
function Base.Bool(attr::Attribute; session::Session=default_session())
    @assert isbool(attr; session) "attribute $(attr) is not a boolean attribute"
    return API.mlirBoolAttrGetValue(session, attr)
end

"""
    isintegerset(attr)

Checks whether the given attribute is an integer set attribute.
"""
isintegerset(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAIntegerSet(session, attr)

"""
    isopaque(attr)

Checks whether the given attribute is an opaque attribute.
"""
isopaque(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAOpaque(session, attr)

"""
    OpaqueAttribute(dialectNamespace, dataLength, data, type; context=current_context())

Creates an opaque attribute in the given context associated with the dialect identified by its namespace.
The attribute contains opaque byte data of the specified length (data need not be null-terminated).
"""
function OpaqueAttribute(namespace, data, type; session::Session=default_session(), context::Context=context)
    return Attribute(API.mlirOpaqueAttrGet(session, context, namespace, length(data), data, type))
end

"""
    mlirOpaqueAttrGetDialectNamespace(attr)

Returns the namespace of the dialect with which the given opaque attribute is associated. The namespace string is owned by the context.
"""
function namespace(attr::Attribute; session::Session=default_session())
    @assert isopaque(attr; session) "attribute $(attr) is not an opaque attribute"
    return String(API.mlirOpaqueAttrGetDialectNamespace(session, attr))
end

"""
    data(attr)

Returns the raw data as a string reference. The data remains live as long as the context in which the attribute lives.
"""
function data(attr::Attribute; session::Session=default_session())
    @assert isopaque(attr; session) "attribute $(attr) is not an opaque attribute"
    return String(API.mlirOpaqueAttrGetData(session, attr)) # TODO(#2244) return as Base.CodeUnits{Int8,String}? or as a Vector{Int8}? or Pointer?
end

"""
    isstring(attr)

Checks whether the given attribute is a string attribute.
"""
isstring(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAString(session, attr)

"""
    Attribute(str; context=current_context())

Creates a string attribute in the given context containing the given string.
"""
function Attribute(str::AbstractString; session::Session=default_session(), context::Context=current_context())
    return Attribute(API.mlirStringAttrGet(session, context, str))
end

"""
    Attribute(type, str)

Creates a string attribute in the given context containing the given string. Additionally, the attribute has the given type.
"""
function Attribute(type::Type, str::AbstractString; session::Session=default_session())
    return Attribute(API.mlirStringAttrTypedGet(session, type, str))
end

"""
    String(attr)

Returns the attribute values as a string reference. The data remains live as long as the context in which the attribute lives.
"""
function Base.String(attr::Attribute; session::Session=default_session())
    @assert isstring(attr; session) "attribute $(attr) is not a string attribute"
    return String(API.mlirStringAttrGetValue(session, attr))
end

"""
    issymbolref(attr)

Checks whether the given attribute is a symbol reference attribute.
"""
issymbolref(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsASymbolRef(session, attr)

"""
    SymbolRefAttribute(symbol, references; context=current_context())

Creates a symbol reference attribute in the given context referencing a symbol identified by the given string inside a list of nested references.
Each of the references in the list must not be nested.
"""
function SymbolRefAttribute(
    symbol::String,
    references::Vector{Attribute};
    session::Session=default_session(),
    context::Context=current_context(),
)
    return Attribute(
        API.mlirSymbolRefAttrGet(session, context, symbol, length(references), references)
    )
end

"""
    rootref(attr)

Returns the string reference to the root referenced symbol. The data remains live as long as the context in which the attribute lives.
"""
function rootref(attr::Attribute; session::Session=default_session())
    @assert issymbolref(attr; session) "attribute $(attr) is not a symbol reference attribute"
    return String(API.mlirSymbolRefAttrGetRootReference(session, attr))
end

"""
    leafref(attr)

Returns the string reference to the leaf referenced symbol. The data remains live as long as the context in which the attribute lives.
"""
function leafref(attr::Attribute; session::Session=default_session())
    @assert issymbolref(attr; session) "attribute $(attr) is not a symbol reference attribute"
    return String(API.mlirSymbolRefAttrGetLeafReference(session, attr))
end

"""
    nnestedrefs(attr)

Returns the number of references nested in the given symbol reference attribute.
"""
function nnestedrefs(attr::Attribute; session::Session=default_session())
    @assert issymbolref(attr; session) "attribute $(attr) is not a symbol reference attribute"
    return API.mlirSymbolRefAttrGetNumNestedReferences(session, attr)
end

"""
    isflatsymbolref(attr)

Checks whether the given attribute is a flat symbol reference attribute.
"""
isflatsymbolref(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAFlatSymbolRef(session, attr)

"""
    FlatSymbolRefAttribute(ctx, symbol)

Creates a flat symbol reference attribute in the given context referencing a symbol identified by the given string.
"""
function FlatSymbolRefAttribute(
    symbol::String; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(API.mlirFlatSymbolRefAttrGet(session, context, symbol))
end

"""
    flatsymbol(attr)

Returns the referenced symbol as a string reference. The data remains live as long as the context in which the attribute lives.
"""
function flatsymbol(attr::Attribute; session::Session=default_session())
    @assert isflatsymbolref(attr; session) "attribute $(attr) is not a flat symbol reference attribute"
    return String(API.mlirFlatSymbolRefAttrGetValue(session, attr))
end

"""
    istype(attr)

Checks whether the given attribute is a type attribute.
"""
istype(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAType(session, attr)

"""
    Attribute(type)

Creates a type attribute wrapping the given type in the same context as the type.
"""
Attribute(type::Type; session::Session=default_session()) = Attribute(API.mlirTypeAttrGet(session, type))

"""
    Type(attr)

Returns the type stored in the given type attribute.
"""
Type(attr::Attribute; session::Session=default_session()) = Type(API.mlirTypeAttrGetValue(session, attr))

"""
    isunit(attr)

Checks whether the given attribute is a unit attribute.
"""
isunit(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAUnit(session, attr)

"""
    UnitAttribute(; context=current_context())

Creates a unit attribute in the given context.
"""
function UnitAttribute(; session::Session=default_session(), context::Context=current_context())
    return Attribute(API.mlirUnitAttrGet(session, context))
end

"""
    iselements(attr)

Checks whether the given attribute is an elements attribute.
"""
iselements(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsAElements(session, attr)

# TODO(#2244) mlirElementsAttrGetValue
# TODO(#2244) mlirElementsAttrIsValidIndex

"""
    isdenseelements(attr)

Checks whether the given attribute is a dense elements attribute.
"""
isdenseelements(attr::Attribute; session::Session=default_session()) = API.mlirAttributeIsADenseElements(session, attr)
function isdenseintelements(attr::Attribute; session::Session=default_session())
    return API.mlirAttributeIsADenseIntElements(session, attr)
end
function isdensefloatelements(attr::Attribute; session::Session=default_session())
    return API.mlirAttributeIsADenseFPElements(session, attr)
end

"""
    DenseElementsAttribute(shapedType, elements)

Creates a dense elements attribute with the given Shaped type and elements in the same context as the type.
"""
function DenseElementsAttribute(shaped_type::Type, elements::AbstractArray; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return Attribute(API.mlirDenseElementsAttrGet(session, shaped_type, length(elements), elements))
end

# TODO(#2244) mlirDenseElementsAttrRawBufferGet

"""
    fill(attr, shapedType)

Creates a dense elements attribute with the given Shaped type containing a single replicated element (splat).
"""
function Base.fill(attr::Attribute, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return Attribute(API.mlirDenseElementsAttrSplatGet(session, shaped_type, attr))
end

function Base.fill(value::Bool, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrBoolSplatGet(session, shaped_type, value)
end

function Base.fill(value::UInt8, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrUInt8SplatGet(session, shaped_type, value)
end

function Base.fill(value::Int8, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrInt8SplatGet(session, shaped_type, value)
end

function Base.fill(value::UInt32, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrUInt32SplatGet(session, shaped_type, value)
end

function Base.fill(value::Int32, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrInt32SplatGet(session, shaped_type, value)
end

function Base.fill(value::UInt64, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrUInt64SplatGet(session, shaped_type, value)
end

function Base.fill(value::Int64, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrInt64SplatGet(session, shaped_type, value)
end

function Base.fill(value::Float32, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrFloatSplatGet(session, shaped_type, value)
end

function Base.fill(value::Float64, shaped_type::Type; session::Session=default_session())
    @assert isshaped(shaped_type; session) "type $(shaped_type) is not a shaped type"
    return API.mlirDenseElementsAttrDoubleSplatGet(session, shaped_type, value)
end

function Base.fill(::Core.Type{Attribute}, value, shape::Vector{Int}; session::Session=default_session())
    shaped_type = TensorType(shape, Type(typeof(value); session); session)
    return Base.fill(value, shaped_type; session)
end

to_row_major(x) = permutedims(x, ndims(x):-1:1)
to_row_major(x::AbstractVector) = x
to_row_major(x::AbstractArray{T,0}) where {T} = x

"""
    DenseElementsAttribute(array::AbstractArray)

Creates a dense elements attribute with the given shaped type from elements of a specific type. Expects the element type of the shaped type to match the data element type.
"""
function DenseElementsAttribute(values::AbstractArray{Bool}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Bool; session); session)
    return Attribute(
        API.mlirDenseElementsAttrBoolGet(session,
            shaped_type, length(values), AbstractArray{Cint}(to_row_major(values))
        ),
    )
end

function DenseElementsAttribute(values::AbstractArray{UInt8}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(UInt8; session); session)
    return Attribute(
        API.mlirDenseElementsAttrUInt8Get(session, shaped_type, length(values), to_row_major(values))
    )
end

function DenseElementsAttribute(values::AbstractArray{Int8}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Int8; session); session)
    return Attribute(
        API.mlirDenseElementsAttrInt8Get(session, shaped_type, length(values), to_row_major(values))
    )
end

function DenseElementsAttribute(values::AbstractArray{UInt16}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(UInt16; session); session)
    return Attribute(
        API.mlirDenseElementsAttrUInt16Get(session, shaped_type, length(values), to_row_major(values)),
    )
end

function DenseElementsAttribute(values::AbstractArray{Int16}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Int16; session); session)
    return Attribute(
        API.mlirDenseElementsAttrInt16Get(session, shaped_type, length(values), to_row_major(values))
    )
end

function DenseElementsAttribute(values::AbstractArray{UInt32}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(UInt32; session); session)
    return Attribute(
        API.mlirDenseElementsAttrUInt32Get(session, shaped_type, length(values), to_row_major(values)),
    )
end

function DenseElementsAttribute(values::AbstractArray{Int32}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Int32; session); session)
    return Attribute(
        API.mlirDenseElementsAttrInt32Get(session, shaped_type, length(values), to_row_major(values))
    )
end

function DenseElementsAttribute(values::AbstractArray{UInt64}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(UInt64; session); session)
    return Attribute(
        API.mlirDenseElementsAttrUInt64Get(session, shaped_type, length(values), to_row_major(values)),
    )
end

function DenseElementsAttribute(values::AbstractArray{Int64}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Int64; session); session)
    return Attribute(
        API.mlirDenseElementsAttrInt64Get(session, shaped_type, length(values), to_row_major(values))
    )
end

function DenseElementsAttribute(values::AbstractArray{Float32}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Float32; session); session)
    return Attribute(
        API.mlirDenseElementsAttrFloatGet(session, shaped_type, length(values), to_row_major(values))
    )
end

function DenseElementsAttribute(values::AbstractArray{Float64}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Float64; session); session)
    return Attribute(
        API.mlirDenseElementsAttrDoubleGet(session, shaped_type, length(values), to_row_major(values)),
    )
end

if isdefined(Core, :BFloat16)
    function DenseElementsAttribute(values::AbstractArray{Core.BFloat16}; session::Session=default_session())
        shaped_type = TensorType(collect(Int, size(values)), Type(Core.BFloat16; session); session)
        return Attribute(
            API.mlirDenseElementsAttrBFloat16Get(session, shaped_type, length(values), to_row_major(values)),
        )
    end
end

function DenseElementsAttribute(values::AbstractArray{Float16}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(Float16; session); session)
    return Attribute(
        API.mlirDenseElementsAttrFloat16Get(session, shaped_type, length(values), to_row_major(values)),
    )
end

function DenseElementsAttribute(values::AbstractArray; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), Type(eltype(values); session); session)
    return Attribute(
        API.mlirDenseElementsAttrRawBufferGet(session,
            shaped_type, length(values) * Base.elsize(values), to_row_major(values)
        ),
    )
end

"""
    DenseElementsAttribute(array::AbstractArray{String})

Creates a dense elements attribute with the given shaped type from string elements.
"""
function DenseElementsAttribute(values::AbstractArray{String}; session::Session=default_session())
    # Builtin dialect doesn't have string type. If we want to support this,
    # we need to add this in our dialect.
    throw(MethodError(DenseElementsAttribute, (values,)))
    # shaped_type = TensorType(collect(Int, size(values)), Type(String; session); session)
    # return Attribute(
    #     API.mlirDenseElementsAttrStringGet(session,
    #         shaped_type, length(values), to_row_major(values)
    #     ),
    # )
end

function DenseIndexElementsAttribute(values::AbstractArray{Int64}; session::Session=default_session())
    shaped_type = TensorType(collect(Int, size(values)), IndexType(; session); session)
    values = Attribute.(to_row_major(values), (IndexType(; session),); session)
    return Attribute(API.mlirDenseElementsAttrGet(session, shaped_type, length(values), values))
end

"""
    Base.reshape(attr, shapedType)

Creates a dense elements attribute that has the same data as the given dense elements attribute and a different shaped type. The new type must have the same total number of elements.
"""
function Base.reshape(attr::Attribute, shape::Vector{Int}; session::Session=default_session())
    @assert isdenseelements(attr; session) "attribute $(attr) is not a dense elements attribute"
    @assert length(attr; session) == prod(shape) "new shape $(shape) has a different number of elements than the original attribute"
    element_type = eltype(type(attr; session); session)
    shaped_type = TensorType(shape, element_type; session)
    return Attribute(API.mlirDenseElementsAttrReshapeGet(session, attr, shaped_type))
end

"""
    issplat(attr)

Checks whether the given dense elements attribute contains a single replicated value (splat).
"""
function issplat(attr::Attribute; session::Session=default_session())
    @assert isdenseelements(attr; session) "attribute $(attr) is not a dense elements attribute"
    return API.mlirDenseElementsAttrIsSplat(session, attr) # TODO(#2244) Base.allequal?
end

# TODO(#2244) mlirDenseElementsAttrGetRawData

"""
    issparseelements(attr)

Checks whether the given attribute is a sparse elements attribute.
"""
function issparseelements(attr::Attribute; session::Session=default_session())
    return API.mlirAttributeIsASparseElements(session, attr)
end

# TODO(#2244) mlirSparseElementsAttribute
# TODO(#2244) mlirSparseElementsAttrGetIndices
# TODO(#2244) mlirSparseElementsAttrGetValues

"""
      isdensearray(attr, ::Core.Type{T})

  Checks whether the given attribute is a dense array attribute.
  """
function isdensearray end

function isdensearray(attr::Attribute, ::Core.Type{Bool}; session::Session=default_session())
    return API.mlirAttributeIsADenseBoolArray(session, attr)
end
function isdensearray(attr::Attribute, ::Core.Type{Int8}; session::Session=default_session())
    return API.mlirAttributeIsADenseI8Array(session, attr)
end
function isdensearray(attr::Attribute, ::Core.Type{Int16}; session::Session=default_session())
    return API.mlirAttributeIsADenseI16Array(session, attr)
end
function isdensearray(attr::Attribute, ::Core.Type{Int32}; session::Session=default_session())
    return API.mlirAttributeIsADenseI32Array(session, attr)
end
function isdensearray(attr::Attribute, ::Core.Type{Int64}; session::Session=default_session())
    return API.mlirAttributeIsADenseI64Array(session, attr)
end

function isdensearray(attr::Attribute, ::Core.Type{Float32}; session::Session=default_session())
    return API.mlirAttributeIsADenseF32Array(session, attr)
end

function isdensearray(attr::Attribute, ::Core.Type{Float64}; session::Session=default_session())
    return API.mlirAttributeIsADenseF64Array(session, attr)
end

"""
      DenseArrayAttribute(array; context=current_context())

  Create a dense array attribute with the given elements.
  """
function DenseArrayAttribute end

function DenseArrayAttribute(
    values::AbstractArray{Bool}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(
        API.mlirDenseBoolArrayGet(session, context, length(values), AbstractArray{Cint}(to_row_major(values))),
    )
end

function DenseArrayAttribute(
    values::AbstractArray{Int8}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(API.mlirDenseI8ArrayGet(session, context, length(values), to_row_major(values)))
end

# function DenseArrayAttribute(values::AbstractArray{UInt8}; context::Context=current_context())
#     return Attribute(API.mlirDenseI8ArrayGet(session, context, length(values), to_row_major(values)))
# end

function DenseArrayAttribute(
    values::AbstractArray{Int16}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(
        API.mlirDenseI16ArrayGet(session, context, length(values), to_row_major(values))
    )
end

function DenseArrayAttribute(
    values::AbstractArray{Int32}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(
        API.mlirDenseI32ArrayGet(session, context, length(values), to_row_major(values))
    )
end

function DenseArrayAttribute(
    values::AbstractArray{Int64}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(
        API.mlirDenseI64ArrayGet(session, context, length(values), to_row_major(values))
    )
end

function DenseArrayAttribute(
    values::AbstractArray{Float32}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(
        API.mlirDenseF32ArrayGet(session, context, length(values), to_row_major(values))
    )
end

function DenseArrayAttribute(
    values::AbstractArray{Float64}; session::Session=default_session(), context::Context=current_context()
)
    return Attribute(
        API.mlirDenseF64ArrayGet(session, context, length(values), to_row_major(values))
    )
end

Attribute(values::AbstractArray; session::Session=default_session()) = DenseArrayAttribute(values; session)

function Base.length(attr::Attribute; session::Session=default_session())
    if isarray(attr; session)
        API.mlirArrayAttrGetNumElements(session, attr)
    elseif isdict(attr; session)
        API.mlirDictionaryAttrGetNumElements(session, attr)
    elseif iselements(attr; session)
        API.mlirElementsAttrGetNumElements(session, attr)
    else
        _isdensearray = any(
            T -> isdensearray(attr, T; session), [Bool, Int8, Int16, Int32, Int64, Float32, Float64]
        )
        if _isdensearray
            API.mlirDenseArrayGetNumElements(session, attr)
        end
    end
end

function Base.getindex(attr::Attribute, i; session::Session=default_session())
    if isarray(attr; session)
        Attribute(API.mlirArrayAttrGetElement(session, attr, i))
    elseif isdict(attr; session)
        if i isa String
            Attribute(API.mlirDictionaryAttrGetElementByName(session, attr, i))
        else
            NamedAttribute(API.mlirDictionaryAttrGetElement(session, attr, i))
        end
    elseif isdenseelements(attr; session)
        elem_type = julia_type(eltype(type(attr; session); session); session)
        if elem_type isa Bool
            API.mlirDenseElementsAttrGetBoolValue(session, attr, i)
        elseif elem_type isa Int8
            API.mlirDenseElementsAttrGetInt8Value(session, attr, i)
        elseif elem_type isa UInt8
            API.mlirDenseElementsAttrGetUInt8Value(session, attr, i)
        elseif elem_type isa Int16
            API.mlirDenseElementsAttrGetInt16Value(session, attr, i)
        elseif elem_type isa UInt16
            API.mlirDenseElementsAttrGetUInt16Value(session, attr, i)
        elseif elem_type isa Int32
            API.mlirDenseElementsAttrGetInt32Value(session, attr, i)
        elseif elem_type isa UInt32
            API.mlirDenseElementsAttrGetUInt32Value(session, attr, i)
        elseif elem_type isa Int64
            API.mlirDenseElementsAttrGetInt64Value(session, attr, i)
        elseif elem_type isa UInt64
            API.mlirDenseElementsAttrGetUInt64Value(session, attr, i)
        elseif elem_type isa Float32
            API.mlirDenseElementsAttrGetFloatValue(session, attr, i)
        elseif elem_type isa Float64
            API.mlirDenseElementsAttrGetDoubleValue(session, attr, i)
        elseif elem_type isa String # TODO(#2244) does this case work?
            String(API.mlirDenseElementsAttrGetStringValue(session, attr, i))
        else
            throw("unsupported element type $(elem_type)")
        end
    else
        if isdensearray(attr, Bool; session)
            API.mlirDenseBoolArrayGetElement(session, attr, i)
        elseif isdensearray(attr, Int8; session)
            API.mlirDenseI8ArrayGetElement(session, attr, i)
        elseif isdensearray(attr, Int16; session)
            API.mlirDenseI16ArrayGetElement(session, attr, i)
        elseif isdensearray(attr, Int32; session)
            API.mlirDenseI32ArrayGetElement(session, attr, i)
        elseif isdensearray(attr, Int64; session)
            API.mlirDenseI64ArrayGetElement(session, attr, i)
        elseif isdensearray(attr, Float32; session)
            API.mlirDenseF32ArrayGetElement(session, attr, i)
        elseif isdensearray(attr, Float64; session)
            API.mlirDenseF64ArrayGetElement(session, attr, i)
        end
    end
end

function Base.iterate(attr::Attribute, state=1; session::Session=default_session())
    if state > length(attr; session)
        nothing
    else
        (getindex(attr, state; session), state + 1)
    end
end

function Base.getindex(attr::Attribute; session::Session=default_session())
    @assert isdenseelements(attr; session) "attribute $(attr) is not a dense elements attribute"
    @assert issplat(attr; session) "attribute $(attr) is not splatted (more than one different elements)"
    elem_type = julia_type(eltype(type(attr; session); session); session)
    if elem_type isa Bool
        API.mlirDenseElementsAttrGetBoolSplatValue(session, attr)
    elseif elem_type isa Int8
        API.mlirDenseElementsAttrGetInt8SplatValue(session, attr)
    elseif elem_type isa UInt8
        API.mlirDenseElementsAttrGetUInt8SplatValue(session, attr)
    elseif elem_type isa Int16
        API.mlirDenseElementsAttrGetInt16SplatValue(session, attr)
    elseif elem_type isa UInt16
        API.mlirDenseElementsAttrGetUInt16SplatValue(session, attr)
    elseif elem_type isa Int32
        API.mlirDenseElementsAttrGetInt32SplatValue(session, attr)
    elseif elem_type isa UInt32
        API.mlirDenseElementsAttrGetUInt32SplatValue(session, attr)
    elseif elem_type isa Int64
        API.mlirDenseElementsAttrGetInt64SplatValue(session, attr)
    elseif elem_type isa UInt64
        API.mlirDenseElementsAttrGetUInt64SplatValue(session, attr)
    elseif elem_type isa Float32
        API.mlirDenseElementsAttrGetFloatSplatValue(session, attr)
    elseif elem_type isa Float64
        API.mlirDenseElementsAttrGetDoubleSplatValue(session, attr)
    elseif elem_type isa String # TODO(#2244) does this case work?
        String(API.mlirDenseElementsAttrGetStringSplatValue(session, attr))
    else
        throw("unsupported element type $(elem_type)")
    end
end

"""
    print(io, attribute)

Print `attribute` in MLIR's textual form, e.g. `#aie<bd_dim_layout_array[]>`.
Unlike [`show`](@ref), this emits just the attribute, which is what you want when
interpolating it into MLIR source text.
"""
function Base.print(io::IO, attribute::Attribute; session::Session=default_session())
    c_print_callback = @cfunction(API.print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    API.mlirAttributePrint(session, attribute, c_print_callback, ref)
    return nothing
end

function Base.show(io::IO, attribute::Attribute; session::Session=default_session())
    print(io, "Attribute(#= ")
    print(io, attribute; session)
    return print(io, " =#)")
end

"""
    NamedAttribute(name, attr)

Associates an attribute with the name. Takes ownership of neither.
"""
struct NamedAttribute
    ref::API.MlirNamedAttribute
end

function NamedAttribute(name, attribute; session::Session=default_session(), kwargs...)
    attr = Attribute(attribute; session, kwargs...)
    return NamedAttribute(name, attr; session, kwargs...)
end

function NamedAttribute(name, attr::Attribute; session::Session=default_session(), context=context(attr; session))
    nameid = Identifier(name; context, session)
    return NamedAttribute(nameid, attr; context, session)
end

function NamedAttribute(
    name::Identifier, attr::Attribute; session::Session=default_session(), context=context(attr; session)
)
    @assert !mlirIsNull(attr.ref)
    return NamedAttribute(API.mlirNamedAttributeGet(session, name, attr))
end

Base.cconvert(::Core.Type{API.MlirAttribute}, attr::NamedAttribute) = attr
Base.unsafe_convert(::Core.Type{API.MlirAttribute}, attr::NamedAttribute) = attr.ref
