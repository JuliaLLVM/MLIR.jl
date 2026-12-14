@checked struct Operation
    ref::API.MlirOperation
end

function dispose(op::Operation; session::Session=default_session())
    return mark_dispose(op -> API.mlirOperationDestroy(session, op), op)
end

Base.cconvert(::Core.Type{API.MlirOperation}, op::Operation) = op
Base.unsafe_convert(::Core.Type{API.MlirOperation}, op::Operation) = mark_use(op).ref

function Base.:(==)(op::Operation, other::Operation; session::Session=default_session())
    return API.mlirOperationEqual(session, op, other)
end

"""
    parse(::Type{Operation}, code; context=current_context())

Parses an operation from the string and transfers ownership to the caller.
"""
function Base.parse(
    ::Core.Type{Operation},
    code;
    session::Session=default_session(),
    verify::Bool=false,
    context::Context=current_context(),
    block=Block(; session),
    location::Location=Location(; session),
)
    return Operation(
        mark_alloc(API.mlirOperationParse(session, context, block, code, location, verify))
    )
end

function Base.show(io::IO, operation::Operation; session::Session=default_session())
    if mlirIsNull(operation.ref)
        return write(io, "Operation(NULL)")
    end

    c_print_callback = @cfunction(print_callback, Cvoid, (API.MlirStringRef, Any))

    buffer = IOBuffer()
    ref = Ref(buffer)

    flags = API.mlirOpPrintingFlagsCreate(session)

    API.mlirOpPrintingFlagsEnableDebugInfo(session, flags, get(io, :debug, false), false)
    API.mlirOperationPrintWithFlags(session, operation, flags, c_print_callback, ref)
    API.mlirOpPrintingFlagsDestroy(session, flags)

    return write(io, rstrip(String(take!(buffer))))
end

Base.IteratorSize(::Core.Type{Operation}) = Base.HasLength()
Base.IteratorEltype(::Core.Type{Operation}) = Base.HasEltype()
Base.eltype(::Operation) = Region
Base.length(it::Operation; session::Session=default_session()) = nregions(it; session)

"""
    Base.iterate(op::Operation)

Iterates over all sub-regions for the given operation.
"""
function Base.iterate(it::Operation; session::Session=default_session())
    raw_region = API.mlirOperationGetFirstRegion(session, it)
    if mlirIsNull(raw_region)
        nothing
    else
        region = Region(raw_region)
        (region, region)
    end
end

function Base.iterate(::Operation, region; session::Session=default_session())
    raw_region = API.mlirRegionGetNextInOperation(session, region)
    if mlirIsNull(raw_region)
        nothing
    else
        region = Region(raw_region)
        (region, region)
    end
end

"""
    copy(op)

Creates a deep copy of an operation. The operation is not inserted and ownership is transferred to the caller.
"""
function Base.copy(op::Operation; session::Session=default_session())
    return Operation(mark_alloc(API.mlirOperationClone(session, op)))
end

"""
    context(op)

Gets the context this operation is associated with.
"""
function context(op::Operation; session::Session=default_session())
    return Context(API.mlirOperationGetContext(session, op))
end

"""
    location(op)

Gets the location of the operation.
"""
function location(op::Operation; session::Session=default_session())
    return Location(API.mlirOperationGetLocation(session, op))
end

"""
    typeid(op)

Gets the type id of the operation. Returns null if the operation does not have a registered operation description.
"""
typeid(op::Operation; session::Session=default_session()) = TypeID(API.mlirOperationGetTypeID(session, op))

"""
    name(op)

Gets the name of the operation as an identifier.
"""
function name(op::Operation; session::Session=default_session())
    return String(API.mlirOperationGetName(session, op); session)
end

"""
    block(op)

Gets the block that owns this operation, returning null if the operation is not owned.
"""
block(op::Operation; session::Session=default_session()) = Block(API.mlirOperationGetBlock(session, op))

"""
    parent_op(op)

Gets the operation that owns this operation, returning null if the operation is not owned.
"""
function parent_op(op::Operation; session::Session=default_session())
    return Operation(API.mlirOperationGetParentOperation(session, op))
end

"""
    rmfromparent!(op)

Removes the given operation from its parent block. The operation is not destroyed.
The ownership of the operation is transferred to the caller.
"""
function rmfromparent!(op::Operation; session::Session=default_session())
    API.mlirOperationRemoveFromParent(session, op)
    # TODO mark ownership moved to the caller
    return op
end

dialect(op::Operation; session::Session=default_session()) = Symbol(first(split(name(op; session), '.')))

"""
    nregions(op)

Returns the number of regions attached to the given operation.
"""
nregions(op::Operation; session::Session=default_session()) = API.mlirOperationGetNumRegions(session, op)

"""
    region(op, i)

Returns `i`-th region attached to the operation.
"""
function region(op::Operation, i; session::Session=default_session())
    i ∉ 1:nregions(op; session) && throw(BoundsError(op, i))
    return Region(API.mlirOperationGetRegion(session, op, i - 1))
end

"""
    nresults(op)

Returns the number of results of the operation.
"""
nresults(op::Operation; session::Session=default_session()) = API.mlirOperationGetNumResults(session, op)

"""
    result(op, i)

Returns `i`-th result of the operation.
"""
function result(op::Operation, i=1; session::Session=default_session())
    i ∉ 1:nresults(op; session) && throw(BoundsError(op, i))
    return Value(API.mlirOperationGetResult(session, op, i - 1))
end
results(op; session::Session=default_session()) = [result(op, i; session) for i in 1:nresults(op; session)]

"""
    noperands(op)

Returns the number of operands of the operation.
"""
noperands(op::Operation; session::Session=default_session()) = API.mlirOperationGetNumOperands(session, op)

"""
    operand(op, i)

Returns `i`-th operand of the operation.
"""
function operand(op::Operation, i=1; session::Session=default_session())
    i ∉ 1:noperands(op; session) && throw(BoundsError(op, i))
    return Value(API.mlirOperationGetOperand(session, op, i - 1))
end

"""
    operands(op)

Return an array of all operands of the operation.
"""
function operands(op; session::Session=default_session())
    return Value[operand(op, i; session) for i in 1:noperands(op; session)]
end

"""
    setoperand!(op, i, value)

Sets the `i`-th operand of the operation.
"""
function setoperand!(op::Operation, i, value; session::Session=default_session())
    i ∉ 1:noperands(op; session) && throw(BoundsError(op, i))
    API.mlirOperationSetOperand(session, op, i - 1, value)
    return value
end

"""
    nsuccessors(op)

Returns the number of successor blocks of the operation.
"""
nsuccessors(op::Operation; session::Session=default_session()) = API.mlirOperationGetNumSuccessors(session, op)

"""
    successor(op, i)

Returns `i`-th successor of the operation.
"""
function successor(op::Operation, i; session::Session=default_session())
    i ∉ 1:nsuccessors(op; session) && throw(BoundsError(op, i))
    return Block(API.mlirOperationGetSuccessor(session, op, i - 1))
end

"""
    nattrs(op)

Returns the number of attributes attached to the operation.
"""
nattrs(op::Operation; session::Session=default_session()) = API.mlirOperationGetNumAttributes(session, op)

"""
    getattr(op, i)

Return `i`-th attribute of the operation.
"""
function getattr(op::Operation, i; session::Session=default_session())
    i ∉ 1:nattrs(op; session) && throw(BoundsError(op, i))
    return NamedAttribute(API.mlirOperationGetAttribute(session, op, i - 1))
end

"""
    getattr(op, name)

Returns an attribute attached to the operation given its name.
"""
function getattr(op::Operation, name::AbstractString; session::Session=default_session())
    raw_attr = API.mlirOperationGetAttributeByName(session, op, name)
    if mlirIsNull(raw_attr)
        return nothing
    end
    return Attribute(raw_attr)
end

"""
    setattr!(op, name, attr)

Sets an attribute by name, replacing the existing if it exists or adding a new one otherwise.
"""
function setattr!(op::Operation, name, attribute; session::Session=default_session())
    API.mlirOperationSetAttributeByName(session, op, name, attribute)
    return op
end

"""
    rmattr!(op, name)

Removes an attribute by name. Returns false if the attribute was not found and true if removed.
"""
function rmattr!(op::Operation, name; session::Session=default_session())
    return API.mlirOperationRemoveAttributeByName(session, op, name)
end

"""
    verify(op)

Verify the operation and return true if it passes, false if it fails.
"""
verify(operation::Operation; session::Session=default_session()) = API.mlirOperationVerify(session, operation)

"""
    move_after!(op, other)

Moves the given operation immediately after the other operation in its parent block. The given operation may be owned by the caller or by its current block. The other operation must belong to a block. In any case, the ownership is transferred to the block of the other operation.
"""
function move_after!(operation::Operation, other::Operation; session::Session=default_session())
    mark_donate(operation)
    return API.mlirOperationMoveAfter(session, operation, other)
end

"""
    move_before!(op, other)

Moves the given operation immediately before the other operation in its parent block.
The given operation may be owner by the caller or by its current block.
The other operation must belong to a block.
In any case, the ownership is transferred to the block of the other operation.
"""
function move_before!(op::Operation, other::Operation; session::Session=default_session())
    mark_donate(op)
    return API.mlirOperationMoveBefore(session, op, other)
end

"""
    is_registered(name; context=current_context())

Returns whether the given fully-qualified operation (i.e. 'dialect.operation') is registered with the context.
This will return true if the dialect is loaded and the operation is registered within the dialect.
"""
function is_registered(
    opname; session::Session=default_session(), context::Context=current_context()
)
    return API.mlirContextIsRegisteredOperation(session, context, opname)
end

function create_operation_common(
    name,
    loc;
    session::Session=default_session(),
    results=nothing,
    operands=nothing,
    owned_regions=nothing,
    successors=nothing,
    attributes=nothing,
    result_inference=isnothing(results),
)
    GC.@preserve name loc begin
        state = Ref(API.mlirOperationStateGet(session, name, loc))
        if !isnothing(results)
            if result_inference
                error("Result inference and provided results conflict")
            end
            API.mlirOperationStateAddResults(session, state, length(results), results)
        end
        if !isnothing(operands)
            API.mlirOperationStateAddOperands(session, state, length(operands), operands)
        end
        if !isnothing(owned_regions)
            mark_donate.(owned_regions)
            GC.@preserve owned_regions begin
                mlir_regions = Base.unsafe_convert.(API.MlirRegion, owned_regions)
                API.mlirOperationStateAddOwnedRegions(session, state, length(mlir_regions), mlir_regions)
            end
        end
        if !isnothing(successors)
            GC.@preserve successors begin
                mlir_blocks = Base.unsafe_convert.(API.MlirBlock, successors)
                API.mlirOperationStateAddSuccessors(session, state, length(mlir_blocks), mlir_blocks)
            end
        end
        if !isnothing(attributes)
            API.mlirOperationStateAddAttributes(session, state, length(attributes), attributes)
        end
        if result_inference
            API.mlirOperationStateEnableResultTypeInference(session, state)
        end
        op = API.mlirOperationCreate(session, state)
        if mlirIsNull(op)
            error("Create Operation '$name' failed")
        end
        return Operation(op)
    end
end

function create_operation(args...; session::Session=default_session(), kwargs...)
    res = create_operation_common(args...; session, kwargs...)
    if has_block()
        push!(current_block(), res; session)
    end
    return res
end

function create_operation_at_front(args...; session::Session=default_session(), kwargs...)
    res = create_operation_common(args...; session, kwargs...)
    Base.pushfirst!(current_block(), res; session)
    return res
end

function FunctionType(op::Operation; session::Session=default_session())
    is_function_op = API.mlirIsFunctionOpInterface(session, op)
    if is_function_op
        return Type(API.mlirGetFunctionTypeFromOperation(session, op))
    else
        throw("operation is not a function operation")
    end
end

"""
    verifyall(operation; debug=false)

Prints the operations which could not be verified.
"""
function verifyall(operation::Operation; session::Session=default_session(), debug=false)
    io = IOBuffer()
    visit(operation; session) do op
        ok = verifyall(op; session, debug)
        if !ok || !verify(op; session)
            if ok
                show(IOContext(io, :debug => debug), op; session)
                error(String(take!(io)))
            end
            false
        else
            true
        end
    end
end
