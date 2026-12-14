"""
    Block

A `Block` is a sequence of [`Operation`](@ref)s with a list of arguments.
"""
@checked struct Block
    ref::API.MlirBlock
end

Block(; session::Session=default_session()) = Block(mark_alloc(API.mlirBlockCreate(session, 0, C_NULL, C_NULL)))

"""
    Block(args, locs)

Creates a new empty block with the given argument types and transfers ownership to the caller.
"""
function Block(args::Vector{Type}, locs::Vector{Location}; session::Session=default_session())
    @assert length(args) == length(locs) "there should be one args for each locs (got $(length(args)) & $(length(locs)))"
    return Block(mark_alloc(API.mlirBlockCreate(session, length(args), args, locs)))
end

"""
    dispose(blk::Block)

Disposes the given block and releases its resources.
After calling this function, the block must not be used anymore.
"""
function dispose(blk::Block; session::Session=default_session())
    return mark_dispose(blk -> API.mlirBlockDestroy(session, blk), blk)
end

"""
    ==(block, other)

Checks whether two blocks handles point to the same block. This does not perform deep comparison.
"""
Base.:(==)(a::Block, b::Block; session::Session=default_session()) = API.mlirBlockEqual(session, a, b)

Base.cconvert(::Core.Type{API.MlirBlock}, block::Block) = block
Base.unsafe_convert(::Core.Type{API.MlirBlock}, block::Block) = mark_use(block).ref

Base.IteratorSize(::Core.Type{Block}) = Base.SizeUnknown()
Base.IteratorEltype(::Core.Type{Block}) = Base.HasEltype()
Base.eltype(::Block) = Operation

"""
    Base.iterate(block::Block)

Iterates over all operations for the given block.
"""
function Base.iterate(it::Block; session::Session=default_session())
    raw_op = API.mlirBlockGetFirstOperation(session, it)
    if mlirIsNull(raw_op)
        nothing
    else
        op = Operation(raw_op)
        (op, op)
    end
end

function Base.iterate(::Block, op; session::Session=default_session())
    raw_op = API.mlirOperationGetNextInBlock(session, op)
    if mlirIsNull(raw_op)
        nothing
    else
        op = Operation(raw_op)
        (op, op)
    end
end

function Base.show(io::IO, block::Block; session::Session=default_session())
    c_print_callback = @cfunction(print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    return API.mlirBlockPrint(session, block, c_print_callback, ref)
end

"""
    parent_op(block)

Returns the closest surrounding operation that contains this block.
"""
function parent_op(block::Block; session::Session=default_session())
    return Operation(API.mlirBlockGetParentOperation(session, block))
end

"""
    parent_region(block)

Returns the region that contains this block.
"""
function parent_region(block::Block; session::Session=default_session())
    return Region(API.mlirBlockGetParentRegion(session, block))
end

Base.parent(block::Block; session::Session=default_session()) = parent_region(block; session)

"""
    next(block)

Returns the block immediately following the given block in its parent region or `nothing` if last.
"""
function next(block::Block; session::Session=default_session())
    block = API.mlirBlockGetNextInRegion(session, block)
    mlirIsNull(block) && return nothing
    return Block(block)
end

"""
    nargs(block)

Returns the number of arguments of the block.
"""
nargs(block::Block; session::Session=default_session()) = API.mlirBlockGetNumArguments(session, block)

"""
    argument(block, i)

Returns `i`-th argument of the block.
"""
function argument(block::Block, i; session::Session=default_session())
    i ∉ 1:nargs(block; session) && throw(BoundsError(block, i))
    return Value(API.mlirBlockGetArgument(session, block, i - 1))
end

"""
    push_argument!(block, type; location=Location())

Appends an argument of the specified type to the block. Returns the newly added argument.
"""
function push_argument!(
    block::Block, type; session::Session=default_session(), location::Location=Location(; session)
)
    return Value(API.mlirBlockAddArgument(session, block, type, location))
end

"""
    erase_argument!(block, i)

Erase argument `i` of the block. Returns the block.
"""
function erase_argument!(block, i; session::Session=default_session())
    if i ∉ 1:nargs(block; session)
        throw(BoundsError(block, i))
    end
    API.mlirBlockEraseArgument(session, block, i - 1)
    return block
end

"""
    first_op(block)

Returns the first operation in the block or `nothing` if empty.
"""
function first_op(block::Block; session::Session=default_session())
    op = API.mlirBlockGetFirstOperation(session, block)
    mlirIsNull(op) && return nothing
    return Operation(op)
end
Base.first(block::Block; session::Session=default_session()) = first_op(block; session)

"""
    terminator(block)

Returns the terminator operation in the block or `nothing` if no terminator.
"""
function terminator(block::Block; session::Session=default_session())
    op = API.mlirBlockGetTerminator(session, block)
    mlirIsNull(op) && return nothing
    return Operation(op)
end

"""
    push!(block, operation)

Takes an operation owned by the caller and appends it to the block.
"""
function Base.push!(block::Block, op::Operation; session::Session=default_session())
    API.mlirBlockAppendOwnedOperation(session, block, mark_donate(op))
    return op
end

"""
    insert!(block, index, operation)

Takes an operation owned by the caller and inserts it as `index` to the block.
This is an expensive operation that scans the block linearly, prefer insertBefore/After instead.
"""
function Base.insert!(block::Block, index, op::Operation; session::Session=default_session())
    API.mlirBlockInsertOwnedOperation(session, block, index - 1, mark_donate(op))
    return op
end

function Base.pushfirst!(block::Block, op::Operation; session::Session=default_session())
    insert!(block, 1, op; session)
    return op
end

"""
    insert_after!(block, reference, operation)

Takes an operation owned by the caller and inserts it after the (non-owned) reference operation in the given block. If the reference is null, prepends the operation. Otherwise, the reference must belong to the block.
"""
function insert_after!(block::Block, reference::Operation, op::Operation; session::Session=default_session())
    API.mlirBlockInsertOwnedOperationAfter(session, block, reference, mark_donate(op))
    return op
end

"""
    insert_before!(block, reference, operation)

Takes an operation owned by the caller and inserts it before the (non-owned) reference operation in the given block. If the reference is null, appends the operation. Otherwise, the reference must belong to the block.
"""
function insert_before!(block::Block, reference::Operation, op::Operation; session::Session=default_session())
    API.mlirBlockInsertOwnedOperationBefore(session, block, reference, mark_donate(op))
    return op
end

# to simplify the API, we maintain a stack of contexts in task local storage
# and pass them implicitly to MLIR API's that require them.
function activate(blk::Block)
    stack = get!(task_local_storage(), :mlir_block) do
        return Block[]
    end::Vector{Block}
    Base.push!(stack, blk)
    return nothing
end

function deactivate(blk::Block)
    # compare handles directly, without calling into libMLIR
    current_block() === blk || error("Deactivating wrong block")
    return Base.pop!(task_local_storage(:mlir_block))
end

function has_block()
    return haskey(task_local_storage(), :mlir_block) &&
           !Base.isempty(task_local_storage(:mlir_block)::Vector{Block})
end

function current_block(; throw_error::Core.Bool=true)
    if !has_block()
        throw_error && error("No MLIR block is active")
        return nothing
    end
    return last(task_local_storage(:mlir_block)::Vector{Block})
end

macro with_block(blk, body)
    quote
        blk = $(esc(blk))
        $activate(blk)
        try
            $(esc(body))
        finally
            $deactivate(blk)
        end
    end
end
