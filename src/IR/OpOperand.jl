@checked struct OpOperand
    ref::API.MlirOpOperand
end

Base.cconvert(::Core.Type{API.MlirOpOperand}, op::OpOperand) = op
Base.unsafe_convert(::Core.Type{API.MlirOpOperand}, op::OpOperand) = op.ref

"""
    first_use(value)

Returns an `OpOperand` representing the first use of the value, or a `nothing` if there are no uses.
"""
function first_use(value::Value; session::Session=default_session())
    operand = API.mlirValueGetFirstUse(session, value)
    mlirIsNull(operand) && return nothing
    return OpOperand(operand)
end

"""
    owner(opOperand)

Returns the owner operation of an op operand.
"""
owner(op::OpOperand; session::Session=default_session()) = Operation(API.mlirOpOperandGetOwner(session, op))

"""
    operandindex(opOperand)

Returns the operand number of an op operand.
"""
operandindex(op::OpOperand; session::Session=default_session()) = API.mlirOpOperandGetOperandNumber(session, op)

"""
    next(opOperand)

Returns an op operand representing the next use of the value, or `nothing` if there is no next use.
"""
function next(op::OpOperand; session::Session=default_session())
    op = API.mlirOpOperandGetNextUse(session, op)
    mlirIsNull(op) && return nothing
    return OpOperand(op)
end
