@checked struct Value
    ref::API.MlirValue
end

Base.cconvert(::Core.Type{API.MlirValue}, value::Value) = value
Base.unsafe_convert(::Core.Type{API.MlirValue}, value::Value) = value.ref

Base.size(value::Value; session::Session=default_session()) = Base.size(type(value; session); session)
Base.ndims(value::Value; session::Session=default_session()) = Base.ndims(type(value; session); session)

"""
    ==(value1, value2)

Returns 1 if two values are equal, 0 otherwise.
"""
Base.:(==)(a::Value, b::Value; session::Session=default_session()) = API.mlirValueEqual(session, a, b)

"""
    is_block_arg(value)

Returns 1 if the value is a block argument, 0 otherwise.
"""
is_block_arg(value::Value; session::Session=default_session()) = API.mlirValueIsABlockArgument(session, value)

"""
    is_op_res(value)

Returns 1 if the value is an operation result, 0 otherwise.
"""
is_op_res(value::Value; session::Session=default_session()) = API.mlirValueIsAOpResult(session, value)

"""
    block_owner(value)

Returns the block in which this value is defined as an argument. Asserts if the value is not a block argument.
"""
function block_owner(value::Value; session::Session=default_session())
    @assert is_block_arg(value; session) "could not get owner, value is not a block argument"
    return Block(API.mlirBlockArgumentGetOwner(session, value))
end

"""
    op_owner(value)

Returns an operation that produced this value as its result. Asserts if the value is not an op result.
"""
function op_owner(value::Value; session::Session=default_session())
    @assert is_op_res(value; session) "could not get owner, value is not an op result"
    return Operation(API.mlirOpResultGetOwner(session, value))
end

function owner(value::Value; session::Session=default_session())
    if is_block_arg(value; session)
        raw_block = API.mlirBlockArgumentGetOwner(session, value)
        mlirIsNull(raw_block) && return nothing
        return Block(raw_block)
    elseif is_op_res(value; session)
        raw_op = API.mlirOpResultGetOwner(session, value)
        mlirIsNull(raw_op) && return nothing
        return Operation(raw_op)
    else
        error("Value is neither a block argument nor an op result")
    end
end

"""
    block_arg_num(value)

Returns the position of the value in the argument list of its block.
"""
function block_arg_num(value::Value; session::Session=default_session())
    @assert is_block_arg(value; session) "could not get arg number, value is not a block argument"
    return API.mlirBlockArgumentGetArgNumber(session, value)
end

"""
    op_res_num(value)

Returns the position of the value in the list of results of the operation that produced it.
"""
function op_res_num(value::Value; session::Session=default_session())
    @assert is_op_res(value; session) "could not get result number, value is not an op result"
    return API.mlirOpResultGetResultNumber(session, value)
end

function position(value::Value; session::Session=default_session())
    if is_block_arg(value; session)
        return block_arg_num(value; session)
    elseif is_op_res(value; session)
        return op_res_num(value; session)
    else
        error("Value is neither a block argument nor an op result")
    end
end

"""
    type(value)

Returns the type of the value.
"""
type(value::Value; session::Session=default_session()) = Type(API.mlirValueGetType(session, value))

"""
    settype!(value, type)

Sets the type of the block argument to the given type.
"""
function settype!(value, type; session::Session=default_session())
    @assert is_block_arg(value; session) "could not set type, value is not a block argument"
    API.mlirBlockArgumentSetType(session, value, type)
    return value
end

function Base.show(io::IO, value::Value; session::Session=default_session())
    c_print_callback = @cfunction(API.print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    GC.@preserve value ref begin
        API.mlirValuePrint(session, value, c_print_callback, ref)
    end
end
