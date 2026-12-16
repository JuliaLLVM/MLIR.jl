module rocdl

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`cos`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.cos %a f32 -> f32
```
"""
function cos(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cos",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`exp`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.exp %a f32 -> f32
```
"""
function exp(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.exp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`exp2`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.exp2 %a f32 -> f32
```
"""
function exp2(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.exp2",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`log`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.log %a f32 -> f32
```
"""
function log(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.log",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`rcp`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.rcp %a f32 -> f32
```
"""
function rcp(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.rcp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`rsq`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.rsq %a f32 -> f32
```
"""
function rsq(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.rsq",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sin`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.sin %a f32 -> f32
```
"""
function sin(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.sin",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sqrt`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.sqrt %a f32 -> f32
```
"""
function sqrt(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.sqrt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tanh`

Note: In the general case, prefer the conventional `arith`, `math`, or `llvm` ops over this.
Use this ROCDL-specific operation only when you fully understand its implication and
when it is strictly necessary. This op is usually chosen when a small loss in precision is
acceptable in exchange for higher execution speed.

# Example
```mlir
%0 = rocdl.tanh %a f32 -> f32
```
"""
function tanh(arg::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[arg,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.tanh",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`asyncmark`

This operation, in conjunction with `rocdl.wait.asyncmark`, forms the
compiler-provided framework for tracking explicitly asynchronous
memory operations, such as copies to LDS that use async intrinsics
and gfx1250\'s tensor loads.

Details of its behavior can be found in
[the LLVM documentation on async tracking](/llvm/docs/AMDGPUAsyncOperations.rst).

See `rocdl.wait.asyncmark`\'s documentation for a usage example.

# Example
```mlir
// Mark the end of an async operation group.
rocdl.asyncmark
```

Available on gfx9 and later.
"""
function asyncmark(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.asyncmark",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ballot`

Ballot provides a bit mask containing the 1-bit predicate value from each lane.
The nth bit of the result contains the 1 bit contributed by the nth warp lane.

# Example
```mlir
// Ballot across thread group.
%0 = rocdl.ballot %pred : i64
```
"""
function ballot(pred::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[pred,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.ballot",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_init`

Available on gfx1250+.

# Example
```mlir
// Initialize a named barrier with member count.
rocdl.s.barrier.init %ptr member_cnt = 1 : !llvm.ptr<3>
```
"""
function s_barrier_init(ptr::Value; memberCnt, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("memberCnt", memberCnt),]

    return IR.create_operation(
        "rocdl.s.barrier.init",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_join`

Available on gfx1250+.

# Example
```mlir
// Join a named barrier.
rocdl.s.barrier.join %ptr : !llvm.ptr<3>
```
"""
function s_barrier_join(ptr::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.s.barrier.join",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_leave`

Available on gfx1250+.

# Example
```mlir
// Leave a named barrier by id.
rocdl.s.barrier.leave id = 1
```
"""
function s_barrier_leave(; id, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("id", id),]

    return IR.create_operation(
        "rocdl.s.barrier.leave",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`barrier`

An operation with the same expansion as HIP\'s __synchthreads();

**DEPRECATION NOTICE**: Use `gpu.barrier`, which will expand to these
operations, instead.

# Example
```mlir
// Workgroup barrier with acquire/release fences.
rocdl.barrier
```
"""
function barrier(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_signal_isfirst`

Available on gfx1200+.

# Example
```mlir
// Signal barrier and check if this wave is first to arrive.
%0 = rocdl.s.barrier.signal.isfirst id = 1 -> i1
```
"""
function s_barrier_signal_isfirst(; res::IR.Type, id, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("id", id),]

    return IR.create_operation(
        "rocdl.s.barrier.signal.isfirst",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_signal`

Signal a barrier by id. Available on gfx1250+.

# Example
```mlir
// Signal barrier with id -1 (all barriers).
rocdl.s.barrier.signal id = -1
```
"""
function s_barrier_signal(; id, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("id", id),]

    return IR.create_operation(
        "rocdl.s.barrier.signal",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_signal_var`

Available on gfx1250+.

If `memberCnt` is 0, the member count is retained from a previous initialization.

# Example
```mlir
// Signal a named barrier with variable ID.
rocdl.s.barrier.signal.var %ptr member_cnt = 1 : !llvm.ptr<3>
```
"""
function s_barrier_signal_var(ptr::Value; memberCnt, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("memberCnt", memberCnt),]

    return IR.create_operation(
        "rocdl.s.barrier.signal.var",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier_wait`

Wait on a barrier by id. Available on gfx1200+.

# Example
```mlir
// Wait on barrier with id -1 (all barriers).
rocdl.s.barrier.wait id = -1
```
"""
function s_barrier_wait(; id, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("id", id),]

    return IR.create_operation(
        "rocdl.s.barrier.wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`workgroup_id_x`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function workgroup_id_x(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.workgroup.id.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`workgroup_id_y`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function workgroup_id_y(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.workgroup.id.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`workgroup_id_z`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function workgroup_id_z(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.workgroup.id.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_id_x`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function cluster_id_x(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.cluster.id.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_id_y`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function cluster_id_y(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.cluster.id.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_id_z`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function cluster_id_z(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.cluster.id.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_load_async_to_lds_b8`

Broadcasts memory load of 8 bits of data for a cluster of workgroups.

Available on gfx1250+.

# Example
```mlir
// Cluster broadcast 8-bit load to LDS.
rocdl.cluster.load.async.to.lds.b8 %src, %dst, 0, 0, %mask : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function cluster_load_async_to_lds_b8(
    globalPtr::Value,
    ldsPtr::Value,
    mask::Value;
    offset,
    cpol=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr, mask]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(cpol) && push!(attributes, NamedAttribute("cpol", cpol))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.cluster.load.async.to.lds.b8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_load_async_to_lds_b32`

Broadcasts memory load of 32 bits of data for a cluster of workgroups.

Available on gfx1250+.

# Example
```mlir
// Cluster broadcast 32-bit load to LDS.
rocdl.cluster.load.async.to.lds.b32 %src, %dst, 0, 0, %mask : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function cluster_load_async_to_lds_b32(
    globalPtr::Value,
    ldsPtr::Value,
    mask::Value;
    offset,
    cpol=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr, mask]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(cpol) && push!(attributes, NamedAttribute("cpol", cpol))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.cluster.load.async.to.lds.b32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_load_async_to_lds_b64`

Broadcasts memory load of 64 bits of data for a cluster of workgroups.

Available on gfx1250+.

# Example
```mlir
// Cluster broadcast 64-bit load to LDS.
rocdl.cluster.load.async.to.lds.b64 %src, %dst, 0, 0, %mask : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function cluster_load_async_to_lds_b64(
    globalPtr::Value,
    ldsPtr::Value,
    mask::Value;
    offset,
    cpol=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr, mask]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(cpol) && push!(attributes, NamedAttribute("cpol", cpol))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.cluster.load.async.to.lds.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_load_async_to_lds_b128`

Broadcasts memory load of 128 bits of data for a cluster of workgroups.

Available on gfx1250+.

# Example
```mlir
// Cluster broadcast 128-bit load to LDS.
rocdl.cluster.load.async.to.lds.b128 %src, %dst, 0, 0, %mask : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function cluster_load_async_to_lds_b128(
    globalPtr::Value,
    ldsPtr::Value,
    mask::Value;
    offset,
    cpol=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr, mask]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(cpol) && push!(attributes, NamedAttribute("cpol", cpol))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.cluster.load.async.to.lds.b128",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_workgroup_id_x`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function cluster_workgroup_id_x(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.cluster.workgroup.id.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_workgroup_id_y`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function cluster_workgroup_id_y(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.cluster.workgroup.id.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cluster_workgroup_id_z`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function cluster_workgroup_id_z(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.cluster.workgroup.id.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_f32_bf8`

Convert 8-bit bf8 value from the `byteSel`th bit of `srcA` to fp32.

# Example
```mlir
// Convert bf8 byte 0 to f32.
%0 = rocdl.cvt.f32.bf8 %src[0] : f32
```
"""
function cvt_f32_bf8(srcA::Value; res::IR.Type, byteSel, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[srcA,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("byteSel", byteSel),]

    return IR.create_operation(
        "rocdl.cvt.f32.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_f32_fp8`

Convert 8-bit fp8 value from the `byteSel`th bit of `srcA` to fp32.

# Example
```mlir
// Convert fp8 byte 0 to f32.
%0 = rocdl.cvt.f32.fp8 %src[0] : f32
```
"""
function cvt_f32_fp8(srcA::Value; res::IR.Type, byteSel, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[srcA,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("byteSel", byteSel),]

    return IR.create_operation(
        "rocdl.cvt.f32.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_pk_bf8_f32`

Convert `srcA` and `srcB` to bf8 and store into the low/high word of
`old`, preserving the other word.

# Example
```mlir
// Pack two f32 values into bf8 in the low word of old.
%0 = rocdl.cvt.pk.bf8.f32 %a, %b -> %old[false] : i32
```
"""
function cvt_pk_bf8_f32(
    srcA::Value, srcB::Value, old::Value; res::IR.Type, wordSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[srcA, srcB, old]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("wordSel", wordSel),]

    return IR.create_operation(
        "rocdl.cvt.pk.bf8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_pk_f32_bf8`

Convert `src` based on \$wordSel to packed fp32.

# Example
```mlir
// Unpack bf8 word to packed f32.
%0 = rocdl.cvt.pk.f32.bf8 %src[false] : vector<2xf32>
```
"""
function cvt_pk_f32_bf8(src::Value; res::IR.Type, wordSel, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("wordSel", wordSel),]

    return IR.create_operation(
        "rocdl.cvt.pk.f32.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_pk_f32_fp8`

Convert `src` based on \$wordSel to packed fp32.

# Example
```mlir
// Unpack fp8 word to packed f32.
%0 = rocdl.cvt.pk.f32.fp8 %src[false] : vector<2xf32>
```
"""
function cvt_pk_f32_fp8(src::Value; res::IR.Type, wordSel, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("wordSel", wordSel),]

    return IR.create_operation(
        "rocdl.cvt.pk.f32.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_pk_fp8_f32`

Convert `srcA` and `srcB` to fp8 and store into the low/high word of
`old`, preserving the other word.

# Example
```mlir
// Pack two f32 values into fp8 in the low word of old.
%0 = rocdl.cvt.pk.fp8.f32 %a, %b -> %old[false] : i32
```
"""
function cvt_pk_fp8_f32(
    srcA::Value, srcB::Value, old::Value; res::IR.Type, wordSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[srcA, srcB, old]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("wordSel", wordSel),]

    return IR.create_operation(
        "rocdl.cvt.pk.fp8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_pkrtz`

Convert two f32 values into a packed vector<2xf16>.

# Example
```mlir
// Pack two f32 values into a vector<2xf16> with round-to-zero.
%0 = rocdl.cvt.pkrtz %a, %b : vector<2xf16>
```
"""
function cvt_pkrtz(srcA::Value, srcB::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[srcA, srcB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.pkrtz",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_bf16_bf8`

Available on gfx1250+.
"""
function cvt_scale_pk8_bf16_bf8(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.bf16.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_bf16_fp4`

Available on gfx1250+.
"""
function cvt_scale_pk8_bf16_fp4(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.bf16.fp4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_bf16_fp8`

Available on gfx1250+.
"""
function cvt_scale_pk8_bf16_fp8(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.bf16.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_f16_bf8`

Available on gfx1250+.
"""
function cvt_scale_pk8_f16_bf8(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.f16.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_f16_fp4`

Available on gfx1250+.
"""
function cvt_scale_pk8_f16_fp4(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.f16.fp4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_f16_fp8`

Available on gfx1250+.
"""
function cvt_scale_pk8_f16_fp8(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.f16.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_f32_bf8`

Available on gfx1250+.
"""
function cvt_scale_pk8_f32_bf8(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.f32.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_f32_fp4`

Available on gfx1250+.
"""
function cvt_scale_pk8_f32_fp4(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.f32.fp4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk8_f32_fp8`

Available on gfx1250+.
"""
function cvt_scale_pk8_f32_fp8(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk8.f32.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk16_bf16_bf6`

Available on gfx1250+.
"""
function cvt_scale_pk16_bf16_bf6(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk16.bf16.bf6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk16_bf16_fp6`

Available on gfx1250+.
"""
function cvt_scale_pk16_bf16_fp6(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk16.bf16.fp6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk16_f16_bf6`

Available on gfx1250+.
"""
function cvt_scale_pk16_f16_bf6(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk16.f16.bf6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk16_f16_fp6`

Available on gfx1250+.
"""
function cvt_scale_pk16_f16_fp6(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk16.f16.fp6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk16_f32_bf6`

Available on gfx1250+.
"""
function cvt_scale_pk16_f32_bf6(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk16.f32.bf6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scale_pk16_f32_fp6`

Available on gfx1250+.
"""
function cvt_scale_pk16_f32_fp6(
    src::Value, scale::Value; res::IR.Type, scaleSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("scaleSel", scaleSel),]

    return IR.create_operation(
        "rocdl.cvt.scale.pk16.f32.fp6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_f16_bf8`

Convert a bf8 byte from `src`, selected by
`srcSelIndex`, to f16 while multiplying it by the expontent of `scale`,
and place it into the `dstLoHiSel`th bit
of `oldVdst` preserving the other element of that vector in
the return value.

The bytes are stored as an `i32` and not a `<4 x i8>`.
"""
function cvt_scalef32_f16_bf8(
    oldVdst::Value,
    src::Value,
    scale::Value;
    res::IR.Type,
    srcSelIndex,
    dstLoHiSel,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("srcSelIndex", srcSelIndex), NamedAttribute("dstLoHiSel", dstLoHiSel)
    ]

    return IR.create_operation(
        "rocdl.cvt.scalef32.f16.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_f16_fp8`

Convert a fp8 byte from `src`, selected by
`srcSelIndex`, to f16 while multiplying it by the expontent of `scale`,
and place it into the `dstLoHiSel`th bit
of `oldVdst` preserving the other element of that vector in
the return value.

The bytes are stored as an `i32` and not a `<4 x i8>`.
"""
function cvt_scalef32_f16_fp8(
    oldVdst::Value,
    src::Value,
    scale::Value;
    res::IR.Type,
    srcSelIndex,
    dstLoHiSel,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("srcSelIndex", srcSelIndex), NamedAttribute("dstLoHiSel", dstLoHiSel)
    ]

    return IR.create_operation(
        "rocdl.cvt.scalef32.f16.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_f32_bf8`

Convert a bf8 byte from `src`, selected by
`srcSelIndex`, to f32, multiplying it by the exponent of `scale`.

The bytes are stored in an `i32`, not a `<4 x i8>`.
"""
function cvt_scalef32_f32_bf8(
    src::Value, scale::Value; res::IR.Type, srcSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcSelIndex", srcSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.f32.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_f32_fp8`

Convert a fp8 byte from `src`, selected by
`srcSelIndex`, to f32, multiplying it by the exponent of `scale`.

The bytes are stored in an `i32`, not a `<4 x i8>`.
"""
function cvt_scalef32_f32_fp8(
    src::Value, scale::Value; res::IR.Type, srcSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcSelIndex", srcSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.f32.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_bf8_bf16`

Convert 8 packed bf16 values to packed bf8, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_bf8_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.bf8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_bf8_f16`

Convert 8 packed f16 values to packed bf8, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_bf8_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.bf8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_bf8_f32`

Convert 8 packed f32 values to packed bf8, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_bf8_f32(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.bf8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_fp4_bf16`

Convert 8 packed bf16 values to packed fp4, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_fp4_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.fp4.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_fp4_f16`

Convert 8 packed f16 values to packed fp4, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_fp4_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.fp4.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_fp4_f32`

Convert 8 packed f32 values to packed fp4, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_fp4_f32(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.fp4.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_fp8_bf16`

Convert 8 packed bf16 values to packed fp8, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_fp8_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.fp8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_fp8_f16`

Convert 8 packed f16 values to packed fp8, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_fp8_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.fp8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk8_fp8_f32`

Convert 8 packed f32 values to packed fp8, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk8_fp8_f32(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk8.fp8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk16_bf6_bf16`

Convert 8 packed bf16 values to packed bf6, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk16_bf6_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk16.bf6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk16_bf6_f16`

Convert 8 packed f16 values to packed bf6, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk16_bf6_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk16.bf6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk16_bf6_f32`

Convert 8 packed f32 values to packed bf6, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk16_bf6_f32(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk16.bf6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk16_fp6_bf16`

Convert 8 packed bf16 values to packed fp6, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk16_fp6_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk16.fp6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk16_fp6_f16`

Convert 8 packed f16 values to packed fp6, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk16_fp6_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk16.fp6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk16_fp6_f32`

Convert 8 packed f32 values to packed fp6, multiplying by the exponent part of `scale`
before doing so. This op is for gfx1250+ arch.
"""
function cvt_scalef32_pk16_fp6_f32(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk16.fp6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_bf6_bf16`

Convert 32 packed bf16 values to packed bf6, dividing by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_bf6_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.bf6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_bf6_f16`

Convert 32 packed f16 values to packed bf6, dividing by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_bf6_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.bf6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_bf16_bf6`

Convert 32 packed bf6 values to packed bf16, multiplying by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_bf16_bf6(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.bf16.bf6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_bf16_fp6`

Convert 32 packed fp6 values to packed bf16, multiplying by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_bf16_fp6(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.bf16.fp6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_f16_bf6`

Convert 32 packed bf6 values to packed f16, multiplying by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_f16_bf6(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.f16.bf6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_f16_fp6`

Convert 32 packed fp6 values to packed f16, multiplying by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_f16_fp6(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.f16.fp6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_f32_bf6`

Convert 32 packed bf6 values to packed f32, multiplying by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_f32_bf6(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.f32.bf6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_f32_fp6`

Convert 32 packed fp6 values to packed f32, multiplying by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_f32_fp6(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.f32.fp6",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_fp6_bf16`

Convert 32 packed bf16 values to packed fp6, dividing by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_fp6_bf16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.fp6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk32_fp6_f16`

Convert 32 packed f16 values to packed fp6, dividing by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_pk32_fp6_f16(
    src::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk32.fp6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_bf8_bf16`

Convert two bf16 values in `src0` to two bf8 bytes, dividing by the exponent in `scale`. The bytes are
packed into a 16-bit value which is inserted into `oldVdst` at the
`dstLoHiSel` position, with the entire updated vector being returned.
"""
function cvt_scalef32_pk_bf8_bf16(
    oldVdst::Value, src0::Value, scale::Value; res::IR.Type, dstLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstLoHiSel", dstLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.bf8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_bf8_f16`

Convert two f16 values in `src0` to two bf8 bytes, dividing by the exponent in `scale`. The bytes are
packed into a 16-bit value which is inserted into `oldVdst` at the
`dstLoHiSel` position, with the entire updated vector being returned.
"""
function cvt_scalef32_pk_bf8_f16(
    oldVdst::Value, src0::Value, scale::Value; res::IR.Type, dstLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstLoHiSel", dstLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.bf8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_bf8_f32`

Convert two f32 values in `src0` and `src1` to two bf8 bytes,
dividing by the exponent in `scale`. The bytes are packed into
a 16-bit value which is inserted into `oldVdst` at the `dstLoHiSel`
position, with the entire updated vector being returned.
"""
function cvt_scalef32_pk_bf8_f32(
    oldVdst::Value,
    src0::Value,
    src1::Value,
    scale::Value;
    res::IR.Type,
    dstLoHiSel,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, src1, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstLoHiSel", dstLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.bf8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_bf16_bf8`

Convert two packed bf8 values in `src0` to two bf16 values, multiplying by the exponent in `scale`.
The two values to be converted are selected from the low or high half
of `src` (a packed vector represented as an `i32`)
on the basis of `srcLoHiSel`.
"""
function cvt_scalef32_pk_bf16_bf8(
    src::Value, scale::Value; res::IR.Type, srcLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcLoHiSel", srcLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.bf16.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_bf16_fp4`

Convert two packed fp4 (f4E2M1) values  stored as one byte of a 32-bit integer
to packed bf16, multiplying by the exponent part of `scale`
before doing so.

The byte to convert is chosen by `srcSelIndex`.
"""
function cvt_scalef32_pk_bf16_fp4(
    src::Value, scale::Value; res::IR.Type, srcSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcSelIndex", srcSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.bf16.fp4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_bf16_fp8`

Convert two packed fp8 values in `src0` to two bf16 values, multiplying by the exponent in `scale`.
The two values to be converted are selected from the low or high half
of `src` (a packed vector represented as an `i32`)
on the basis of `srcLoHiSel`.
"""
function cvt_scalef32_pk_bf16_fp8(
    src::Value, scale::Value; res::IR.Type, srcLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcLoHiSel", srcLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.bf16.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_f16_bf8`

Convert two packed bf8 values in `src0` to two f16 values, multiplying by the exponent in `scale`.
The two values to be converted are selected from the low or high half
of `src` (a packed vector represented as an `i32`)
on the basis of `srcLoHiSel`.
"""
function cvt_scalef32_pk_f16_bf8(
    src::Value, scale::Value; res::IR.Type, srcLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcLoHiSel", srcLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.f16.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_f16_fp4`

Convert two packed fp4 (f4E2M1) values  stored as one byte of a 32-bit integer
to packed f16, multiplying by the exponent part of `scale`
before doing so.

The byte to convert is chosen by `srcSelIndex`.
"""
function cvt_scalef32_pk_f16_fp4(
    src::Value, scale::Value; res::IR.Type, srcSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcSelIndex", srcSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.f16.fp4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_f16_fp8`

Convert two packed fp8 values in `src0` to two f16 values, multiplying by the exponent in `scale`.
The two values to be converted are selected from the low or high half
of `src` (a packed vector represented as an `i32`)
on the basis of `srcLoHiSel`.
"""
function cvt_scalef32_pk_f16_fp8(
    src::Value, scale::Value; res::IR.Type, srcLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcLoHiSel", srcLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.f16.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_f32_bf8`

Convert two packed bf8 values in `src0` to two f32 values, multiplying by the exponent in `scale`.
The two values to be converted are selected from the low or high half
of `src` (a packed vector represented as an `i32`)
on the basis of `srcLoHiSel`.
"""
function cvt_scalef32_pk_f32_bf8(
    src::Value, scale::Value; res::IR.Type, srcLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcLoHiSel", srcLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.f32.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_f32_fp4`

Convert two packed fp4 (f4E2M1) values  stored as one byte of a 32-bit integer
to packed f32, multiplying by the exponent part of `scale`
before doing so.

The byte to convert is chosen by `srcSelIndex`.
"""
function cvt_scalef32_pk_f32_fp4(
    src::Value, scale::Value; res::IR.Type, srcSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcSelIndex", srcSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.f32.fp4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_f32_fp8`

Convert two packed fp8 values in `src0` to two f32 values, multiplying by the exponent in `scale`.
The two values to be converted are selected from the low or high half
of `src` (a packed vector represented as an `i32`)
on the basis of `srcLoHiSel`.
"""
function cvt_scalef32_pk_f32_fp8(
    src::Value, scale::Value; res::IR.Type, srcLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("srcLoHiSel", srcLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.f32.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_fp4_bf16`

Convert two packed bf16 values to packed
fp4, dividing by the exponent part of `scale`
before doing so.

The two scaled values are packed  into a byte.
That byte is used to update the `dstSelIndex`th
byte of `oldVdst`, which is returned in its entirity.
"""
function cvt_scalef32_pk_fp4_bf16(
    oldVdst::Value, src::Value, scale::Value; res::IR.Type, dstSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.fp4.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_fp4_f16`

Convert two packed f16 values to packed
fp4, dividing by the exponent part of `scale`
before doing so.

The two scaled values are packed  into a byte.
That byte is used to update the `dstSelIndex`th
byte of `oldVdst`, which is returned in its entirity.
"""
function cvt_scalef32_pk_fp4_f16(
    oldVdst::Value, src::Value, scale::Value; res::IR.Type, dstSelIndex, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.fp4.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_fp4_f32`

Convert two single-precision float values, passed in `src0` and `src1`
into two fp4 values, dividing them by the expontent part of `scale`
before doing so.

The two scaled values are packed  into a byte.
That byte is used to update the `dstSelIndex`th
byte of `oldVdst`, which is returned in its entirity.

# Example
```mlir
// Scaled convert two f32 values to packed fp4 in byte 0 of old.
%0 = rocdl.cvt.scalef32.pk.fp4.f32 %a, %b, %scale -> %old[0] : i32
```
"""
function cvt_scalef32_pk_fp4_f32(
    oldVdst::Value,
    src0::Value,
    src1::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, src1, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.fp4.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_fp8_bf16`

Convert two bf16 values in `src0` to two fp8 bytes, dividing by the exponent in `scale`. The bytes are
packed into a 16-bit value which is inserted into `oldVdst` at the
`dstLoHiSel` position, with the entire updated vector being returned.
"""
function cvt_scalef32_pk_fp8_bf16(
    oldVdst::Value, src0::Value, scale::Value; res::IR.Type, dstLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstLoHiSel", dstLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.fp8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_fp8_f16`

Convert two f16 values in `src0` to two fp8 bytes, dividing by the exponent in `scale`. The bytes are
packed into a 16-bit value which is inserted into `oldVdst` at the
`dstLoHiSel` position, with the entire updated vector being returned.
"""
function cvt_scalef32_pk_fp8_f16(
    oldVdst::Value, src0::Value, scale::Value; res::IR.Type, dstLoHiSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstLoHiSel", dstLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.fp8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_pk_fp8_f32`

Convert two f32 values in `src0` and `src1` to two fp8 bytes,
dividing by the exponent in `scale`. The bytes are packed into
a 16-bit value which is inserted into `oldVdst` at the `dstLoHiSel`
position, with the entire updated vector being returned.
"""
function cvt_scalef32_pk_fp8_f32(
    oldVdst::Value,
    src0::Value,
    src1::Value,
    scale::Value;
    res::IR.Type,
    dstLoHiSel,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, src1, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstLoHiSel", dstLoHiSel),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.pk.fp8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_bf8_bf16`

Convert a bf16 value in `src0` to a bf8 bytes, dividing by the exponent in `scale` and using `seed`
for stochiastic rounding. Place the resulting byte in the
`dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
which is stored as an `i32`.
"""
function cvt_scalef32_sr_bf8_bf16(
    oldVdst::Value,
    src0::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.bf8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_bf8_f16`

Convert a f16 value in `src0` to a bf8 bytes, dividing by the exponent in `scale` and using `seed`
for stochiastic rounding. Place the resulting byte in the
`dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
which is stored as an `i32`.
"""
function cvt_scalef32_sr_bf8_f16(
    oldVdst::Value,
    src0::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.bf8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_bf8_f32`

Convert a f32 value in `src0` to a bf8 bytes, dividing by the exponent in `scale` and using `seed`
for stochiastic rounding. Place the resulting byte in the
`dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
which is stored as an `i32`.
"""
function cvt_scalef32_sr_bf8_f32(
    oldVdst::Value,
    src0::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.bf8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_fp8_bf16`

Convert a bf16 value in `src0` to a fp8 bytes, dividing by the exponent in `scale` and using `seed`
for stochiastic rounding. Place the resulting byte in the
`dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
which is stored as an `i32`.
"""
function cvt_scalef32_sr_fp8_bf16(
    oldVdst::Value,
    src0::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.fp8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_fp8_f16`

Convert a f16 value in `src0` to a fp8 bytes, dividing by the exponent in `scale` and using `seed`
for stochiastic rounding. Place the resulting byte in the
`dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
which is stored as an `i32`.
"""
function cvt_scalef32_sr_fp8_f16(
    oldVdst::Value,
    src0::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.fp8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_fp8_f32`

Convert a f32 value in `src0` to a fp8 bytes, dividing by the exponent in `scale` and using `seed`
for stochiastic rounding. Place the resulting byte in the
`dstSelIndex`th bit of `oldVdst` and return the entire packed vector,
which is stored as an `i32`.
"""
function cvt_scalef32_sr_fp8_f32(
    oldVdst::Value,
    src0::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src0, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.fp8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_bf8_bf16`

Convert 8 packed bf16 values to packed bf8, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_bf8_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.bf8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_bf8_f16`

Convert 8 packed f16 values to packed bf8, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_bf8_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.bf8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_bf8_f32`

Convert 8 packed f32 values to packed bf8, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_bf8_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.bf8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_fp4_bf16`

Convert 8 packed bf16 values to packed fp4, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_fp4_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.fp4.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_fp4_f16`

Convert 8 packed f16 values to packed fp4, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_fp4_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.fp4.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_fp4_f32`

Convert 8 packed f32 values to packed fp4, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_fp4_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.fp4.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_fp8_bf16`

Convert 8 packed bf16 values to packed fp8, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_fp8_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.fp8.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_fp8_f16`

Convert 8 packed f16 values to packed fp8, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_fp8_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.fp8.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk8_fp8_f32`

Convert 8 packed f32 values to packed fp8, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk8_fp8_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk8.fp8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk16_bf6_bf16`

Convert 8 packed bf16 values to packed bf6, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk16_bf6_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk16.bf6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk16_bf6_f16`

Convert 8 packed f16 values to packed bf6, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk16_bf6_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk16.bf6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk16_bf6_f32`

Convert 8 packed f32 values to packed bf6, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk16_bf6_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk16.bf6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk16_fp6_bf16`

Convert 8 packed bf16 values to packed fp6, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk16_fp6_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk16.fp6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk16_fp6_f16`

Convert 8 packed f16 values to packed fp6, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk16_fp6_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk16.fp6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk16_fp6_f32`

Convert 8 packed f32 values to packed fp6, multiplying by the exponent part of `scale`
before doing so and apply stochastic rounding. This op is for gfx1250+ arch.
"""
function cvt_scalef32_sr_pk16_fp6_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk16.fp6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk32_bf6_bf16`

Convert 32 packed bf16 values to packed bf6, dividing by the exponent part of `scale`
before doing so and applying random rounding derived from
`seed`.
"""
function cvt_scalef32_sr_pk32_bf6_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk32.bf6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk32_bf6_f16`

Convert 32 packed f16 values to packed bf6, dividing by the exponent part of `scale`
before doing so and applying random rounding derived from
`seed`.
"""
function cvt_scalef32_sr_pk32_bf6_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk32.bf6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk32_bf6_f32`

Convert 32 packed f32 values to packed bf6, dividing by the exponent part of `scale`
before doing so and applying random rounding derived from
`seed`.
"""
function cvt_scalef32_sr_pk32_bf6_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk32.bf6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk32_fp6_bf16`

Convert 32 packed bf16 values to packed fp6, dividing by the exponent part of `scale`
before doing so and applying random rounding derived from
`seed`.
"""
function cvt_scalef32_sr_pk32_fp6_bf16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk32.fp6.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk32_fp6_f16`

Convert 32 packed f16 values to packed fp6, dividing by the exponent part of `scale`
before doing so and applying random rounding derived from
`seed`.
"""
function cvt_scalef32_sr_pk32_fp6_f16(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk32.fp6.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk32_fp6_f32`

Convert 32 packed f32 values to packed fp6, dividing by the exponent part of `scale`
before doing so and applying random rounding derived from
`seed`.
"""
function cvt_scalef32_sr_pk32_fp6_f32(
    src::Value, seed::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk32.fp6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk_fp4_bf16`

Convert two packed bf16 values to packed
fp4, dividing by the exponent part of `scale`
before doing so and using `seed` as the random seed for
stochiastic rounding.

The two scaled values are packed (little-endian)
into a byte. That byte is used to update the `dstSelIndex`th
byte of `oldVdst`, which is returned in its entirity.
"""
function cvt_scalef32_sr_pk_fp4_bf16(
    oldVdst::Value,
    src::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk.fp4.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk_fp4_f16`

Convert two packed f16 values to packed
fp4, dividing by the exponent part of `scale`
before doing so and using `seed` as the random seed for
stochiastic rounding.

The two scaled values are packed (little-endian)
into a byte. That byte is used to update the `dstSelIndex`th
byte of `oldVdst`, which is returned in its entirity.
"""
function cvt_scalef32_sr_pk_fp4_f16(
    oldVdst::Value,
    src::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk.fp4.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_sr_pk_fp4_f32`

Convert two packed f32 values to packed
fp4, dividing by the exponent part of `scale`
before doing so and using `seed` as the random seed for
stochiastic rounding.

The two scaled values are packed (little-endian)
into a byte. That byte is used to update the `dstSelIndex`th
byte of `oldVdst`, which is returned in its entirity.
"""
function cvt_scalef32_sr_pk_fp4_f32(
    oldVdst::Value,
    src::Value,
    seed::Value,
    scale::Value;
    res::IR.Type,
    dstSelIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[oldVdst, src, seed, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("dstSelIndex", dstSelIndex),]

    return IR.create_operation(
        "rocdl.cvt.scalef32.sr.pk.fp4.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_2xpk16_bf6_f32`

Convert 32 single-precision float values, packed into two length-16
vectors that will be logically concanenated, to packed bf6, dividing by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_2xpk16_bf6_f32(
    src0::Value, src1::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src0, src1, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.2xpk16.bf6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_scalef32_2xpk16_fp6_f32`

Convert 32 single-precision float values, packed into two length-16
vectors that will be logically concanenated, to packed fp6, dividing by the exponent part of `scale`
before doing so.
"""
function cvt_scalef32_2xpk16_fp6_f32(
    src0::Value, src1::Value, scale::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[src0, src1, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.cvt.scalef32.2xpk16.fp6.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_sr_bf8_f32`

Convert `srcA` to bf8, adding the rounding factor from `srcB`,
and store into the `byteSel`th byte of `old`, preserving the others.

# Example
```mlir
// Stochastic rounding convert f32 to bf8 in byte 2 of old.
%0 = rocdl.cvt.sr.bf8.f32 %val, %stoch -> %old[2] : i32
```
"""
function cvt_sr_bf8_f32(
    srcA::Value, srcB::Value, old::Value; res::IR.Type, byteSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[srcA, srcB, old]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("byteSel", byteSel),]

    return IR.create_operation(
        "rocdl.cvt.sr.bf8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cvt_sr_fp8_f32`

Convert `srcA` to fp8, adding the rounding factor from `srcB`,
and store into the `byteSel`th byte of `old`, preserving the others.

# Example
```mlir
// Stochastic rounding convert f32 to fp8 in byte 3 of old.
%0 = rocdl.cvt.sr.fp8.f32 %val, %stoch -> %old[3] : i32
```
"""
function cvt_sr_fp8_f32(
    srcA::Value, srcB::Value, old::Value; res::IR.Type, byteSel, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[srcA, srcB, old]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("byteSel", byteSel),]

    return IR.create_operation(
        "rocdl.cvt.sr.fp8.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function update_dpp(
    old::Value,
    src::Value;
    res::IR.Type,
    dppCtrl,
    rowMask,
    bankMask,
    boundCtrl,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[old, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("dppCtrl", dppCtrl),
        NamedAttribute("rowMask", rowMask),
        NamedAttribute("bankMask", bankMask),
        NamedAttribute("boundCtrl", boundCtrl),
    ]

    return IR.create_operation(
        "rocdl.update.dpp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_atomic_async_barrier_arrive_b64`

Waits on a given DS barrier and decrements pending count by -1.
Stays in order with ASYNC loads to LDS, and uses ASYNCcnt to track its completion.
Available on gfx1250+.

# Example
```mlir
// Async atomic barrier arrive (fire-and-forget).
rocdl.ds.atomic.async.barrier.arrive.b64 %ptr : !llvm.ptr<3>
```
"""
function ds_atomic_async_barrier_arrive_b64(
    barrierPtr::Value;
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[barrierPtr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.atomic.async.barrier.arrive.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_atomic_barrier_arrive_rtn_b64`

Waits on a given DS barrier and decrements its pending count by a given value. Note, the barrier state
is given as a 64-bit structure containing pending count, phase and init count. The op returns the old
barrier state. The op is executed as an ordinary LDS operations and it is ordered with other LDS operations.
Thus, check DSCNT to determine when this instruction has executed.
Available on gfx1250+.

# Example
```mlir
// Atomic barrier arrive with return of old barrier state.
%res = rocdl.ds.atomic.barrier.arrive.rtn.b64 %ptr, %val : !llvm.ptr<3>, i64 -> i64
```
"""
function ds_atomic_barrier_arrive_rtn_b64(
    barrierPtr::Value,
    val::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[barrierPtr, val]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.atomic.barrier.arrive.rtn.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_bpermute`

Perform a backward permute (pull) operation across lanes using DS/LDS permute hardware.

Each lane reads the value of `src` from the lane whose byte address is
given by `index` (i.e. lane id = `index / 4`).

This is “backward” (pull) in contrast to `ds_permute_b32`, which is
“forward” (push/scatter).

# Example
```mlir
// Backward permute across lanes (pull from selected lane).
%0 = rocdl.ds_bpermute %index, %src : (i32, i32) -> i32
```
"""
function ds_bpermute(index::Value, src::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[index, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.ds_bpermute",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_load_tr4_b64`

Load a matrix of 4-bit data from the ds memory,
transpose data between row-major and column-major order,
and store the result into a 64-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function ds_load_tr4_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.load.tr4.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_load_tr6_b96`

Load a matrix of 6-bit data from the ds memory,
transpose data between row-major and column-major order,
and store the result into a 96-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function ds_load_tr6_b96(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.load.tr6.b96",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_load_tr8_b64`

Load a matrix of 8-bit data from the ds memory,
transpose data between row-major and column-major order,
and store the result into a 64-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function ds_load_tr8_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.load.tr8.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_load_tr16_b128`

Load a matrix of 16-bit data from the ds memory,
transpose data between row-major and column-major order,
and store the result into a 128-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function ds_load_tr16_b128(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.load.tr16.b128",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`ds_swizzle`

Perform a data-sharing swizzle operation within a wavefront.

The `offset` operand encodes the *swizzle pattern* that will be placed in the
instruction\'s `offset` field (i.e., the pattern used by `ds_swizzle_b32`).
See https://llvm.org/docs/AMDGPUModifierSyntax.html#swizzle-pattern for
how this 16-bit pattern is constructed.

# Example
```mlir
// Swizzle data within a wavefront.
%0 = rocdl.ds_swizzle %src, %offset : (i32, i32) -> i32
```
"""
function ds_swizzle(src::Value, offset::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[src, offset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.ds_swizzle",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fmed3`

Computes the median of three floating-point values using the AMDGPU fmed3 intrinsic.
This operation is equivalent to `max(min(a, b), min(max(a, b), c))` but uses the
hardware-accelerated V_MED3_F16/V_MED3_F32 instruction for better performance.

The operation supports both scalar and vector floating-point types (f16, f32).

# Example
```mlir
// Scalar f32 median
%result = rocdl.fmed3 %a, %b, %c : f32

// Vector f16 median
%result = rocdl.fmed3 %va, %vb, %vc : vector<4xf16>
```
"""
function fmed3(src0::Value, src1::Value, src2::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[src0, src1, src2]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.fmed3",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`flat_prefetch`

Prefetches 1 byte of data per lane using flat-memory addresses into the WGP-cache or L2-cache.
Available on gfx1250+.

# Example
```mlir
// Prefetch from flat memory into cache.
rocdl.flat.prefetch %ptr, 0 : !llvm.ptr
```
"""
function flat_prefetch(
    ptr::Value;
    cachePolicy=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.flat.prefetch",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_get_barrier_state`

Available on gfx1200+.

# Example
```mlir
// Query barrier state by id.
%0 = rocdl.s.get.barrier.state id = 1 -> i32
```
"""
function s_get_barrier_state(; res::IR.Type, id, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("id", id),]

    return IR.create_operation(
        "rocdl.s.get.barrier.state",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_get_named_barrier_state`

Available on gfx1250+.

# Example
```mlir
// Query named barrier state by pointer.
%0 = rocdl.s.get.named.barrier.state %ptr : !llvm.ptr<3> -> i32
```
"""
function s_get_named_barrier_state(ptr::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.s.get.named.barrier.state",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_async_lds`

This operation works identically to `rocdl.load.async.to.lds` except that the
global pointer argument is limited to pointers in address space 1 (pure global
pointers) instead of also allowing fat buffer pointers.

Available on gfx9 and gfx10.

For the operation introduced in gfx1250, see `rocdl.global.load.async.to.lds.bN`.

# Example
```mlir
// Async load from global pointer to LDS (address space 1 only).
rocdl.load.async.to.lds %global, %shared, 4, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_load_async_lds(
    globalPtr::Value,
    ldsPtr::Value;
    size,
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("size", size), NamedAttribute("offset", offset)
    ]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.async.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_async_to_lds_b8`

Asynchronously loads 8 bits of data from a global memory pointer
to a Local Data Share (LDS) pointer.

Available on gfx1250+.

# Example
```mlir
// Async 8-bit load from global to LDS.
rocdl.global.load.async.to.lds.b8 %src, %dst, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_load_async_to_lds_b8(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.async.to.lds.b8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_async_to_lds_b32`

Asynchronously loads 32 bits of data from a global memory pointer
to a Local Data Share (LDS) pointer.

Available on gfx1250+.

# Example
```mlir
// Async 32-bit load from global to LDS.
rocdl.global.load.async.to.lds.b32 %src, %dst, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_load_async_to_lds_b32(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.async.to.lds.b32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_async_to_lds_b64`

Asynchronously loads 64 bits of data from a global memory pointer
to a Local Data Share (LDS) pointer.

Available on gfx1250+.

# Example
```mlir
// Async 64-bit load from global to LDS.
rocdl.global.load.async.to.lds.b64 %src, %dst, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_load_async_to_lds_b64(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.async.to.lds.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_async_to_lds_b128`

Asynchronously loads 128 bits of data from a global memory pointer
to a Local Data Share (LDS) pointer.

Available on gfx1250+.

# Example
```mlir
// Async 128-bit load from global to LDS.
rocdl.global.load.async.to.lds.b128 %src, %dst, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_load_async_to_lds_b128(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.async.to.lds.b128",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function global_load_lds(
    globalPtr::Value,
    ldsPtr::Value;
    size,
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("size", size), NamedAttribute("offset", offset)
    ]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_tr4_b64`

Load a matrix of 4-bit data from the global memory,
transpose data between row-major and column-major order,
and store the result into a 64-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function global_load_tr4_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.tr4.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_tr6_b96`

Load a matrix of 6-bit data from the global memory,
transpose data between row-major and column-major order,
and store the result into a 96-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function global_load_tr6_b96(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.tr6.b96",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_tr_b64`

Load a matrix of 8-bit data from the global memory,
transpose data between row-major and column-major order,
and store the result into a 64-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function global_load_tr_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.tr.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_load_tr_b128`

Load a matrix of 16-bit data from the global memory,
transpose data between row-major and column-major order,
and store the result into a 128-bit vector register.

Available in gfx1250+.

Example (concrete mnemonics depend on address space and element size):
```mlir
// 64-bit transpose load from global memory.
%0 = rocdl.global.load.tr4.b64 %ptr : !llvm.ptr<1> -> vector<2xi32>

// 128-bit transpose load from global memory with f16 result.
%1 = rocdl.global.load.tr.b128 %ptr : !llvm.ptr<1> -> vector<8xf16>

// 64-bit transpose load from LDS.
%2 = rocdl.ds.load.tr4.b64 %ptr : !llvm.ptr<3> -> vector<2xi32>

// 128-bit transpose load from LDS with bf16 result.
%3 = rocdl.ds.load.tr16.b128 %ptr : !llvm.ptr<3> -> vector<8xbf16>
```
"""
function global_load_tr_b128(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.load.tr.b128",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_prefetch`

Prefetches 1 byte of data per lane from global memory into the WGP-cache or L2-cache.
Available on gfx1250+.

# Example
```mlir
// Prefetch from global memory into cache.
rocdl.global.prefetch %ptr, 0 : !llvm.ptr<1>
```
"""
function global_prefetch(
    ptr::Value;
    cachePolicy=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.prefetch",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_store_async_from_lds_b8`

Asynchronously stores 8 bits of data from a Local Data Share (LDS)
pointer to a global memory pointer.

Available on gfx1250+.

# Example
```mlir
// Async 8-bit store from LDS to global.
rocdl.global.store.async.from.lds.b8 %dst, %src, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_store_async_from_lds_b8(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.store.async.from.lds.b8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_store_async_from_lds_b32`

Asynchronously stores 32 bits of data from a Local Data Share (LDS)
pointer to a global memory pointer.

Available on gfx1250+.

# Example
```mlir
// Async 32-bit store from LDS to global.
rocdl.global.store.async.from.lds.b32 %dst, %src, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_store_async_from_lds_b32(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.store.async.from.lds.b32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_store_async_from_lds_b64`

Asynchronously stores 64 bits of data from a Local Data Share (LDS)
pointer to a global memory pointer.

Available on gfx1250+.

# Example
```mlir
// Async 64-bit store from LDS to global.
rocdl.global.store.async.from.lds.b64 %dst, %src, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_store_async_from_lds_b64(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.store.async.from.lds.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_store_async_from_lds_b128`

Asynchronously stores 128 bits of data from a Local Data Share (LDS)
pointer to a global memory pointer.

Available on gfx1250+.

# Example
```mlir
// Async 128-bit store from LDS to global.
rocdl.global.store.async.from.lds.b128 %dst, %src, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>
```
"""
function global_store_async_from_lds_b128(
    globalPtr::Value,
    ldsPtr::Value;
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("offset", offset),]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.global.store.async.from.lds.b128",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`iglp_opt`

Instruction-group-level parallelism optimization hint.

# Example
```mlir
// IGLP optimization hint variant 0.
rocdl.iglp.opt 0
```
"""
function iglp_opt(; variant, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("variant", variant),]

    return IR.create_operation(
        "rocdl.iglp.opt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`load_async_to_lds`

Load `size` bytes (the valid sizes vary by architecture) from the global memory
pointed to by `globalPtr` and put them at `ldsPtr`, concantenating (and applying
padding for sizes less than 4 bytes, along with padding out 12-byte reads
to 16-byte writes). The value of `globalPtr` can vary between lanes, while
`sharedPtr` must be subgroup-uniform (the values from each lane are concatentated
before being written to LDS with appropriate padding applied.)

`offset` is a constant offset applied to **both** pointers, and `aux` sets the cache
policy. Unlike `rocdl.load.to.lds`, the compiler will not automatically inserts waits
for this load to complete at the point it thinks you\'re using a region of LDS you\'ve
stored values to - you need to use the `rocdl.asyncmark` and `rocdl.wait.asyncmark`
operations to explicitly group these operations and wait for their completion.

Available on gfx10 and earlier with varying suppported values of `size`.

# Example
```mlir
// Async load 4 bytes from global pointer to LDS.
rocdl.load.async.to.lds %global, %shared, 4, 0, 0 : !llvm.ptr<1>, !llvm.ptr<3>

// Async load 4 bytes from fat buffer pointer to LDS.
rocdl.load.async.to.lds %fatBuffer, %shared, 4, 0, 0 : !llvm.ptr<7>, !llvm.ptr<3>
```
"""
function load_async_to_lds(
    globalPtr::Value,
    ldsPtr::Value;
    size,
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("size", size), NamedAttribute("offset", offset)
    ]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.load.async.to.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function load_to_lds(
    globalPtr::Value,
    ldsPtr::Value;
    size,
    offset,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[globalPtr, ldsPtr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("size", size), NamedAttribute("offset", offset)
    ]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.load.to.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function make_buffer_rsrc(
    base::Value,
    stride::Value,
    numRecords::Value,
    flags::Value;
    res::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[base, stride, numRecords, flags]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.make.buffer.rsrc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mbcnt_hi`

Masked bit count of threads below the current lane in a wavefront.

`in0` is a 32-bit mask that is AND-ed with the relevant half of the
execution mask and the bits below the current lane; `in1` is added
to the resulting popcount:

- **lo**: `in1 + popcount(in0 & exec_lo & ((1 << min(lane_id, 32)) - 1))`
- **hi**: `in1 + popcount(in0 & exec_hi & ((1 << saturating_usub(lane_id, 32)) - 1))`

To obtain a unique thread index within a wave64, chain the two ops
with `in0 = -1` (all bits set):

# Example
```mlir
%all_ones = arith.constant -1 : i32
%zero = arith.constant 0 : i32

// Count active threads below this lane in the low 32 lanes.
%lo = rocdl.mbcnt.lo %all_ones, %zero : (i32, i32) -> i32

// Add the count from the high 32 lanes to get the full lane index.
%hi = rocdl.mbcnt.hi %all_ones, %lo : (i32, i32) -> i32
```
"""
function mbcnt_hi(
    in0::Value,
    in1::Value;
    res::IR.Type,
    arg_attrs=nothing,
    res_attrs=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[in0, in1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))

    return IR.create_operation(
        "rocdl.mbcnt.hi",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mbcnt_lo`

Masked bit count of threads below the current lane in a wavefront.

`in0` is a 32-bit mask that is AND-ed with the relevant half of the
execution mask and the bits below the current lane; `in1` is added
to the resulting popcount:

- **lo**: `in1 + popcount(in0 & exec_lo & ((1 << min(lane_id, 32)) - 1))`
- **hi**: `in1 + popcount(in0 & exec_hi & ((1 << saturating_usub(lane_id, 32)) - 1))`

To obtain a unique thread index within a wave64, chain the two ops
with `in0 = -1` (all bits set):

# Example
```mlir
%all_ones = arith.constant -1 : i32
%zero = arith.constant 0 : i32

// Count active threads below this lane in the low 32 lanes.
%lo = rocdl.mbcnt.lo %all_ones, %zero : (i32, i32) -> i32

// Add the count from the high 32 lanes to get the full lane index.
%hi = rocdl.mbcnt.hi %all_ones, %lo : (i32, i32) -> i32
```
"""
function mbcnt_lo(
    in0::Value,
    in1::Value;
    res::IR.Type,
    arg_attrs=nothing,
    res_attrs=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[in0, in1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))

    return IR.create_operation(
        "rocdl.mbcnt.lo",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`permlane16_swap`

Performs a `permlane16.swap` operation with the given operands, applying the
permutation specified by \$fi to the provided inputs.

# Example
```mlir
// Swap lanes between groups of 16 threads.
%res = rocdl.permlane16.swap %src, %src, 0, -1 : (i32, i32) -> !llvm.struct<(i32, i32)>
```
"""
function permlane16_swap(
    old::Value, src::Value; res::IR.Type, fi, boundControl, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[old, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("fi", fi), NamedAttribute("boundControl", boundControl)
    ]

    return IR.create_operation(
        "rocdl.permlane16.swap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`permlane16_var`

Performs a `permlane16.var` operation: a per-lane variable-selector
intra-row permutation (within each 16-lane row). Maps to
`llvm.amdgcn.permlane16.var`.

Each destination lane within a 16-lane row reads its value from the
source lane whose index is given by the corresponding per-lane entry
in `\$src1` (a VGPR). `\$fi` and `\$boundControl` are immediate i1 attrs
matching the underlying intrinsic\'s modifiers.

# Example
```mlir
%res = rocdl.permlane16.var %old, %src, %selector, false, true : (i32, i32, i32) -> i32
```
"""
function permlane16_var(
    old::Value,
    src0::Value,
    src1::Value;
    res::IR.Type,
    fi,
    boundControl,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[old, src0, src1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("fi", fi), NamedAttribute("boundControl", boundControl)
    ]

    return IR.create_operation(
        "rocdl.permlane16.var",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`permlane32_swap`

Performs a `permlane32.swap` operation with the given operands, applying the
permutation specified by \$fi to the provided inputs.

# Example
```mlir
// Swap lanes between groups of 32 threads.
%res = rocdl.permlane32.swap %src, %src, 0, -1 : (i32, i32) -> !llvm.struct<(i32, i32)>
```
"""
function permlane32_swap(
    old::Value, src::Value; res::IR.Type, fi, boundControl, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[old, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("fi", fi), NamedAttribute("boundControl", boundControl)
    ]

    return IR.create_operation(
        "rocdl.permlane32.swap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`permlanex16`

Performs a `permlanex16` operation with the given operands, applying the
permutation specified by \$fi to the provided inputs.

# Example
```mlir
// Scalar permlanex16.
%ret0 = rocdl.permlanex16 %src0, %src0, %sel, %sel, 0, -1 : f32, i32

// Vector permlanex16.
%ret1 = rocdl.permlanex16 %src1, %src1, %sel, %sel, 0, -1 : vector<2xf32>, i32
```
"""
function permlanex16(
    old::Value,
    src0::Value,
    src1::Value,
    src2::Value;
    res::IR.Type,
    fi,
    boundControl,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[old, src0, src1, src2]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("fi", fi), NamedAttribute("boundControl", boundControl)
    ]

    return IR.create_operation(
        "rocdl.permlanex16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`permlanex16_var`

Performs a `permlanex16.var` operation: a per-lane variable-selector
cross-row permutation (each lane in one 16-lane row reads from a
per-lane-chosen source lane in the opposite row). Maps to
`llvm.amdgcn.permlanex16.var`.

With per-lane \"identity\" selectors this realises an XOR-16 swap pattern
in pure VALU; with arbitrary selectors it enables general per-lane
cross-half-wave permutations. `\$fi` and `\$boundControl` are immediate
i1 attrs matching the underlying intrinsic\'s modifiers.

# Example
```mlir
%res = rocdl.permlanex16.var %old, %src, %selector, false, true : (i32, i32, i32) -> i32
```
"""
function permlanex16_var(
    old::Value,
    src0::Value,
    src1::Value;
    res::IR.Type,
    fi,
    boundControl,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[old, src0, src1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("fi", fi), NamedAttribute("boundControl", boundControl)
    ]

    return IR.create_operation(
        "rocdl.permlanex16.var",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_atomic_cmpswap(
    src::Value,
    cmp::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, cmp, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.atomic.cmpswap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_atomic_fadd(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.atomic.fadd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_atomic_fmax(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.atomic.fmax",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_atomic_smax(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.atomic.smax",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_atomic_umin(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.atomic.umin",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_load(
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_buffer_store(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    aux=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))

    return IR.create_operation(
        "rocdl.raw.buffer.store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_atomic_cmpswap(
    src::Value,
    cmp::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[src, cmp, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.atomic.cmpswap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_atomic_fadd(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.atomic.fadd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_atomic_fmax(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.atomic.fmax",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_atomic_smax(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.atomic.smax",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_atomic_umin(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.atomic.umin",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`raw_ptr_buffer_load_async_lds`

Load from a buffer resource `rsrc` to `ldsPtr`, which must be uniform.

See `rocdl.load.async.to.lds` for overall semantics of such loads, noting that
here `voffset` can be lane-varying and that `rsrc` (which holds the base addres)
must, as always, be uniform.

Available on gfx9 and gfx10.

# Example
```mlir
// Async buffer load to LDS via buffer resource pointer.
rocdl.raw.ptr.buffer.load.async.lds %rsrc, %ldsPtr, %size, %voffset, %soffset, %offset, 0
```
"""
function raw_ptr_buffer_load_async_lds(
    rsrc::Value,
    ldsPtr::Value,
    size::Value,
    voffset::Value,
    soffset::Value,
    offset::Value;
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[rsrc, ldsPtr, size, voffset, soffset, offset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.load.async.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_load_lds(
    rsrc::Value,
    ldsPtr::Value,
    size::Value,
    voffset::Value,
    soffset::Value,
    offset::Value;
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[rsrc, ldsPtr, size, voffset, soffset, offset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.load.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_load(
    rsrc::Value,
    offset::Value,
    soffset::Value;
    res::IR.Type,
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function raw_ptr_buffer_store(
    vdata::Value,
    rsrc::Value,
    offset::Value,
    soffset::Value;
    aux=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[vdata, rsrc, offset, soffset]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(aux) && push!(attributes, NamedAttribute("aux", aux))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.raw.ptr.buffer.store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`readfirstlane`

Returns the value in the lowest active lane of the input operand.

# Example
```mlir
// Scalar readfirstlane.
%0 = rocdl.readfirstlane %src0 : f32

// Vector readfirstlane.
%1 = rocdl.readfirstlane %src1 : vector<2xf32>
```
"""
function readfirstlane(src::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.readfirstlane",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`readlane`

Get the value in lane `src1` from input `src0`.

# Example
```mlir
// Scalar readlane.
%0 = rocdl.readlane %src0, %idx : (f32, i32) -> f32

// Vector readlane.
%1 = rocdl.readlane %src1, %idx : (vector<2xf32>, i32) -> vector<2xf32>
```
"""
function readlane(src0::Value, src1::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[src0, src1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.readlane",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_barrier`

Insert a workgroup barrier without memory fences.

Available on gfx9 and later but deprecated on gfx12+; see
`rocdl.s.barrier.signal` and `rocdl.s.barrier.wait` instead.

# Example
```mlir
// Synchronize threads within a workgroup.
rocdl.s.barrier
```
"""
function s_barrier(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.s.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_nop`

Insert a number of NOP cycles.

# Example
```mlir
// Insert a no-op.
rocdl.s.nop 0
```
"""
function s_nop(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.nop",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_sleep`

Sleep for a number of clock cycles.

# Example
```mlir
// Sleep for a minimum duration.
rocdl.s.sleep 0
```
"""
function s_sleep(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.sleep",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_waitcnt`

Wait for outstanding memory operations to complete, as specified by a
bitfield whose semantics depend on the target chipset.

# Example
```mlir
// Wait for all counters to reach zero.
rocdl.s.waitcnt 0
```
"""
function s_waitcnt(; bitfield, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("bitfield", bitfield),]

    return IR.create_operation(
        "rocdl.s.waitcnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sched_barrier`

Insert a scheduling barrier with the given mask. The mask is a
bitfield that controls which instruction types may be scheduled
across the barrier. The mask values mirror the `llvm.amdgcn.sched.barrier`
intrinsic\'s documented mask values and the AMDGPU backend\'s
`SchedGroupMask` enum.

# Example
```mlir
// Scheduling barrier with no instructions allowed to cross.
rocdl.sched.barrier none

// Allow VALU and all VMEM instructions to cross.
rocdl.sched.barrier valu|all_vmem
```
"""
function sched_barrier(; mask, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("mask", mask),]

    return IR.create_operation(
        "rocdl.sched.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sched_group_barrier`

Insert a scheduling group barrier. The first parameter uses the same
scheduling group mask values as `rocdl.sched.barrier`.

# Example
```mlir
// Schedule group barrier with mask, size, and group id.
rocdl.sched.group.barrier mfma_wmma, 1, 0
```
"""
function sched_group_barrier(; mask, size, groupId, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("mask", mask),
        NamedAttribute("size", size),
        NamedAttribute("groupId", groupId),
    ]

    return IR.create_operation(
        "rocdl.sched.group.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_setprio`

Set the wavefront scheduling priority.

# Example
```mlir
// Set priority to 0.
rocdl.s.setprio 0
```
"""
function s_setprio(; priority, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("priority", priority),]

    return IR.create_operation(
        "rocdl.s.setprio",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tensor_load_to_lds`

Moves tiles of tensor data between global memory and LDS. The tile is
described by the \$dgroup descriptors. 5 \$dgroup descriptors allows for
movement of up to 5D tensors. \$cachePolicy describes the memory scope and an
indicator of expected data re-use.

This op is for gfx1250+ architectures.

# Example
```mlir
// Tensor load from global memory to LDS using 4 descriptor groups.
rocdl.tensor.load.to.lds %dg0, %dg1, %dg2, %dg3, %dg4, 0 : vector<4xi32>, vector<8xi32>

// Tensor store from LDS to global memory using 4 descriptor groups.
rocdl.tensor.store.from.lds %dg0, %dg1, %dg2, %dg3, %dg4, 0 : vector<4xi32>, vector<8xi32>
```
"""
function tensor_load_to_lds(
    dgroup0::Value,
    dgroup1::Value,
    dgroup2::Value,
    dgroup3::Value,
    dgroup4::Value;
    cachePolicy=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dgroup0, dgroup1, dgroup2, dgroup3, dgroup4]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.tensor.load.to.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tensor_store_from_lds`

Moves tiles of tensor data between global memory and LDS. The tile is
described by the \$dgroup descriptors. 5 \$dgroup descriptors allows for
movement of up to 5D tensors. \$cachePolicy describes the memory scope and an
indicator of expected data re-use.

This op is for gfx1250+ architectures.

# Example
```mlir
// Tensor load from global memory to LDS using 4 descriptor groups.
rocdl.tensor.load.to.lds %dg0, %dg1, %dg2, %dg3, %dg4, 0 : vector<4xi32>, vector<8xi32>

// Tensor store from LDS to global memory using 4 descriptor groups.
rocdl.tensor.store.from.lds %dg0, %dg1, %dg2, %dg3, %dg4, 0 : vector<4xi32>, vector<8xi32>
```
"""
function tensor_store_from_lds(
    dgroup0::Value,
    dgroup1::Value,
    dgroup2::Value,
    dgroup3::Value,
    dgroup4::Value;
    cachePolicy=nothing,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dgroup0, dgroup1, dgroup2, dgroup3, dgroup4]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(cachePolicy) && push!(attributes, NamedAttribute("cachePolicy", cachePolicy))
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.tensor.store.from.lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`workitem_id_x`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function workitem_id_x(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.workitem.id.x",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`workitem_id_y`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function workitem_id_y(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.workitem.id.y",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`workitem_id_z`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function workitem_id_z(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.workitem.id.z",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wait_asynccnt`

Wait for the counter specified to be less-than or equal-to the `count`
before continuing.

Available on gfx1250+.

# Example
```mlir
// Wait for async counter to drain.
rocdl.s.wait.asynccnt 0
```
"""
function s_wait_asynccnt(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.wait.asynccnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wait_asyncmark`

This operation, along with `rocdl.asyncmark`, forms the compiler-provided
framework for explicitly tracking asynchronous operations.

At the point where a wait.asyncmark operation is executed, all async operations
that were parts of any async group (established by asyncmark in program order)
other than the `count` previously-added ones will have finished executing.

For more detail, including on how this mechanism composes with function calls,
see [the LLVM documentation on async tracking](/llvm/docs/AMDGPUAsyncOperations.rst).

Available on gfx9 and later.

# Example
```mlir
// Wait until at most N async groups remain outstanding.
rocdl.wait.asyncmark 1
```

Usage example:
```mlir
rocdl.tensor.load.to.lds ...
rocdl.global.async.load.to.lds ...

rocdl.asyncmark

rocdl.tensor.load.to.lds ...
rocdl.global.async.load.to.lds ...

rocdl.asyncmark

rocdl.wait.asyncmark 1 // First group of loads completes after this
```
"""
function wait_asyncmark(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.wait.asyncmark",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wait_dscnt`

Wait for the counter specified to be less-than or equal-to the `count`
before continuing.

Available on gfx12+.

# Example
```mlir
// Wait for data-sharing counter to drain.
rocdl.s.wait.dscnt 0
```
"""
function s_wait_dscnt(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.wait.dscnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wait_expcnt`

Wait for the counter specified to be less-than or equal-to the `count`
before continuing.

Available on gfx12+.

# Example
```mlir
// Wait for export counter to drain.
rocdl.s.wait.expcnt 0
```
"""
function s_wait_expcnt(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.wait.expcnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wait_loadcnt`

Wait for the counter specified to be less-than or equal-to the `count`
before continuing.

Available on gfx12+.

# Example
```mlir
// Wait for load counter to drain.
rocdl.s.wait.loadcnt 0
```
"""
function s_wait_loadcnt(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.wait.loadcnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wait_storecnt`

Wait for the counter specified to be less-than or equal-to the `count`
before continuing.

Available on gfx12+.

# Example
```mlir
// Wait for store counter to drain.
rocdl.s.wait.storecnt 0
```
"""
function s_wait_storecnt(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.wait.storecnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wait_tensorcnt`

Wait for the counter specified to be less-than or equal-to the `count`
before continuing.

Available on gfx1250+.

# Example
```mlir
// Wait for tensor counter to drain.
rocdl.s.wait.tensorcnt 0
```
"""
function s_wait_tensorcnt(; count, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("count", count),]

    return IR.create_operation(
        "rocdl.s.wait.tensorcnt",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`s_wakeup_barrier`

Wakes up waves associated with a given named barrier. Note, This op does not release waves waiting
at the barrier. It just signal other waves in the same work-group waiting on the indicated named barrier
to wake up.
Available on gfx1250+.

# Example
```mlir
// Wake up waves waiting on a named barrier.
rocdl.s.wakeup.barrier %ptr : !llvm.ptr<3>
```
"""
function s_wakeup_barrier(ptr::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.s.wakeup.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wave_barrier`

Insert a wave-level (subgroup) barrier. Synchronizes lanes within a
single wave/wavefront without any memory ordering guarantees.

# Example
```mlir
rocdl.wave.barrier
```
"""
function wave_barrier(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wave.barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wave_id`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function wave_id(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.wave.id",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wavefrontsize`

Read a hardware register for thread/workgroup/cluster identification.
An optional `range` attribute can constrain the returned value.

# Example
```mlir
// Read the workitem id in the x dimension.
%0 = rocdl.workitem.id.x : i32

// Read with a known range constraint.
%1 = rocdl.workitem.id.x range <i32, 0, 64> : i32
```
"""
function wavefrontsize(; res::IR.Type, range=nothing, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(range) && push!(attributes, NamedAttribute("range", range))

    return IR.create_operation(
        "rocdl.wavefrontsize",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dot4_f32_bf8_bf8`

Packed intra-lane dot-product with no clamp control.
Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
CLAMP bit in their modifier word.

# Example
```mlir
%r = rocdl.dot4.f32.bf8.bf8 %a, %b, %c : (i32, i32, f32) -> f32
```
"""
function dot4_f32_bf8_bf8(a::Value, b::Value, c::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.dot4.f32.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dot4_f32_bf8_fp8`

Packed intra-lane dot-product with no clamp control.
Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
CLAMP bit in their modifier word.

# Example
```mlir
%r = rocdl.dot4.f32.bf8.fp8 %a, %b, %c : (i32, i32, f32) -> f32
```
"""
function dot4_f32_bf8_fp8(a::Value, b::Value, c::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.dot4.f32.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dot4_f32_fp8_bf8`

Packed intra-lane dot-product with no clamp control.
Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
CLAMP bit in their modifier word.

# Example
```mlir
%r = rocdl.dot4.f32.fp8.bf8 %a, %b, %c : (i32, i32, f32) -> f32
```
"""
function dot4_f32_fp8_bf8(a::Value, b::Value, c::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.dot4.f32.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dot4_f32_fp8_fp8`

Packed intra-lane dot-product with no clamp control.
Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
CLAMP bit in their modifier word.

# Example
```mlir
%r = rocdl.dot4.f32.fp8.fp8 %a, %b, %c : (i32, i32, f32) -> f32
```
"""
function dot4_f32_fp8_fp8(a::Value, b::Value, c::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.dot4.f32.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function ds_read_tr4_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.read.tr4.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function ds_read_tr6_b96(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.read.tr6.b96",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function ds_read_tr8_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.read.tr8.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function ds_read_tr16_b64(
    ptr::Value;
    res::IR.Type,
    alias_scopes=nothing,
    noalias_scopes=nothing,
    tbaa=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[ptr,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(alias_scopes) &&
        push!(attributes, NamedAttribute("alias_scopes", alias_scopes))
    !isnothing(noalias_scopes) &&
        push!(attributes, NamedAttribute("noalias_scopes", noalias_scopes))
    !isnothing(tbaa) && push!(attributes, NamedAttribute("tbaa", tbaa))

    return IR.create_operation(
        "rocdl.ds.read.tr16.b64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fdot2`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.fdot2 %a, %b, %c {clamp = true} :
     (vector<2xf16>, vector<2xf16>, f32) -> f32
```
"""
function fdot2(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.fdot2",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fdot2_bf16_bf16`

Packed intra-lane dot-product with no clamp control.
Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
CLAMP bit in their modifier word.

# Example
```mlir
%r = rocdl.fdot2.bf16.bf16 %a, %b, %c : (vector<2xbf16>, vector<2xbf16>, bf16) -> bf16
```
"""
function fdot2_bf16_bf16(a::Value, b::Value, c::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.fdot2.bf16.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fdot2_f16_f16`

Packed intra-lane dot-product with no clamp control.
Computes `res = sum_i a[i]*b[i] + c`. Covers the full-f16/bf16
accumulator forms (`fdot2.f16.f16`, `fdot2.bf16.bf16`) and the
FP8/BF8 `dot4.f32.*` variants, whose hardware instructions have no
CLAMP bit in their modifier word.

# Example
```mlir
%r = rocdl.fdot2.f16.f16 %a, %b, %c : (vector<2xf16>, vector<2xf16>, f16) -> f16
```
"""
function fdot2_f16_f16(a::Value, b::Value, c::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.fdot2.f16.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fdot2_f32_bf16`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.fdot2.f32.bf16 %a, %b, %c {clamp = true} :
     (vector<2xbf16>, vector<2xbf16>, f32) -> f32
```
"""
function fdot2_f32_bf16(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.fdot2.f32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_4x4x1f32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.4x4x1f32 %a0, %b0, %c0, 0, 0, none : (f32, f32, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_4x4x1f32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.4x4x1f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_4x4x2bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.4x4x2bf16 %a0, %b0, %c0, 0, 0, none : (vector<2xi16>, vector<2xi16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_4x4x2bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.4x4x2bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_4x4x4bf16_1k`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.4x4x4bf16.1k %a0, %b0, %c0, 0, 0, none : (vector<4xi16>, vector<4xi16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_4x4x4bf16_1k(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.4x4x4bf16.1k",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_4x4x4f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.4x4x4f16 %a0, %b0, %c0, 0, 0, none : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_4x4x4f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.4x4x4f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x1f32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x1f32 %a0, %b0, %c0, 0, 0, none : (f32, f32, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_16x16x1f32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x1f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x2bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x2bf16 %a0, %b0, %c0, 0, 0, none : (vector<2xi16>, vector<2xi16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_16x16x2bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x2bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x4bf16_1k`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x4bf16.1k %a0, %b0, %c0, 0, 0, none : (vector<4xi16>, vector<4xi16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_16x16x4bf16_1k(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x4bf16.1k",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x4f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x4f16 %a0, %b0, %c0, 0, 0, none : (vector<4xf16>, vector<4xf16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_16x16x4f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x4f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x4f32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x4f32 %a0, %b0, %c0, 0, 0, none : (f32, f32, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x4f32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x4f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x8_xf32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x8.xf32 %a0, %b0, %c0, 0, 0, none : (vector<2xf32>, vector<2xf32>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x8_xf32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x8.xf32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x8bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x8bf16 %a0, %b0, %c0, 0, 0, none : (vector<2xi16>, vector<2xi16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x8bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x8bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x16bf16_1k`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x16bf16.1k %a0, %b0, %c0, 0, 0, none : (vector<4xi16>, vector<4xi16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x16bf16_1k(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x16bf16.1k",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x16f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x16f16 %a0, %b0, %c0, 0, 0, none : (vector<4xf16>, vector<4xf16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x16f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x16f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x32_bf8_bf8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x32.bf8.bf8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x32_bf8_bf8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x32.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x32_bf8_fp8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x32.bf8.fp8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x32_bf8_fp8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x32.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x32_bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x32.bf16 %a0, %b0, %c0, 0, 0, none : (vector<8xbf16>, vector<8xbf16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x32_bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x32_f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x32.f16 %a0, %b0, %c0, 0, 0, none : (vector<8xf16>, vector<8xf16>, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x32_f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x32_fp8_bf8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x32.fp8.bf8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x32_fp8_bf8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x32.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_16x16x32_fp8_fp8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.16x16x32.fp8.fp8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<4xf32>) -> vector<4xf32>
```
"""
function mfma_f32_16x16x32_fp8_fp8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.16x16x32.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x1f32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x1f32 %a0, %b0, %c0, 0, 0, none : (f32, f32, vector<32xf32>) -> vector<32xf32>
```
"""
function mfma_f32_32x32x1f32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x1f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x2bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x2bf16 %a0, %b0, %c0, 0, 0, none : (vector<2xi16>, vector<2xi16>, vector<32xf32>) -> vector<32xf32>
```
"""
function mfma_f32_32x32x2bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x2bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x2f32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x2f32 %a0, %b0, %c0, 0, 0, none : (f32, f32, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x2f32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x2f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x4_xf32`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x4.xf32 %a0, %b0, %c0, 0, 0, none : (vector<2xf32>, vector<2xf32>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x4_xf32(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x4.xf32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x4bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x4bf16 %a0, %b0, %c0, 0, 0, none : (vector<2xi16>, vector<2xi16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x4bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x4bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x4bf16_1k`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x4bf16.1k %a0, %b0, %c0, 0, 0, none : (vector<4xi16>, vector<4xi16>, vector<32xf32>) -> vector<32xf32>
```
"""
function mfma_f32_32x32x4bf16_1k(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x4bf16.1k",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x4f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x4f16 %a0, %b0, %c0, 0, 0, none : (vector<4xf16>, vector<4xf16>, vector<32xf32>) -> vector<32xf32>
```
"""
function mfma_f32_32x32x4f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x4f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x8bf16_1k`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x8bf16.1k %a0, %b0, %c0, 0, 0, none : (vector<4xi16>, vector<4xi16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x8bf16_1k(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x8bf16.1k",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x8f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x8f16 %a0, %b0, %c0, 0, 0, none : (vector<4xf16>, vector<4xf16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x8f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x8f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x16_bf8_bf8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x16.bf8.bf8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x16_bf8_bf8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x16.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x16_bf8_fp8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x16.bf8.fp8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x16_bf8_fp8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x16.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x16_bf16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x16.bf16 %a0, %b0, %c0, 0, 0, none : (vector<8xbf16>, vector<8xbf16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x16_bf16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x16.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x16_f16`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x16.f16 %a0, %b0, %c0, 0, 0, none : (vector<8xf16>, vector<8xf16>, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x16_f16(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x16.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x16_fp8_bf8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x16.fp8.bf8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x16_fp8_bf8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x16.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f32_32x32x16_fp8_fp8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.f32.32x32x16.fp8.fp8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<16xf32>) -> vector<16xf32>
```
"""
function mfma_f32_32x32x16_fp8_fp8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f32.32x32x16.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f64_4x4x4f64`

Double-precision matrix fused multiply-add (MFMA) intrinsic. On gfx94x,
the `blgp` immarg is a NEG bitfield rather than a B-lane permutation.

# Example
```mlir
%r0 = mfma.f64.4x4x4f64 %a0, %b0, %c0, 0, 0, neg_a|neg_b : (f64, f64, f64) -> f64
```
"""
function mfma_f64_4x4x4f64(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f64.4x4x4f64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_f64_16x16x4f64`

Double-precision matrix fused multiply-add (MFMA) intrinsic. On gfx94x,
the `blgp` immarg is a NEG bitfield rather than a B-lane permutation.

# Example
```mlir
%r0 = mfma.f64.16x16x4f64 %a0, %b0, %c0, 0, 0, neg_a|neg_b : (f64, f64, vector<4xf64>) -> vector<4xf64>
```
"""
function mfma_f64_16x16x4f64(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.f64.16x16x4f64",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_4x4x4i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.4x4x4i8 %a0, %b0, %c0, 0, 0, none : (i32, i32, vector<4xi32>) -> vector<4xi32>
```
"""
function mfma_i32_4x4x4i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.4x4x4i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_16x16x4i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.16x16x4i8 %a0, %b0, %c0, 0, 0, none : (i32, i32, vector<16xi32>) -> vector<16xi32>
```
"""
function mfma_i32_16x16x4i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.16x16x4i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_16x16x16i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.16x16x16i8 %a0, %b0, %c0, 0, 0, none : (i32, i32, vector<4xi32>) -> vector<4xi32>
```
"""
function mfma_i32_16x16x16i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.16x16x16i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_16x16x32_i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.16x16x32.i8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<4xi32>) -> vector<4xi32>
```
"""
function mfma_i32_16x16x32_i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.16x16x32.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_16x16x64_i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.16x16x64.i8 %a0, %b0, %c0, 0, 0, none : (vector<4xi32>, vector<4xi32>, vector<4xi32>) -> vector<4xi32>
```
"""
function mfma_i32_16x16x64_i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.16x16x64.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_32x32x4i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.32x32x4i8 %a0, %b0, %c0, 0, 0, none : (i32, i32, vector<32xi32>) -> vector<32xi32>
```
"""
function mfma_i32_32x32x4i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.32x32x4i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_32x32x8i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.32x32x8i8 %a0, %b0, %c0, 0, 0, none : (i32, i32, vector<16xi32>) -> vector<16xi32>
```
"""
function mfma_i32_32x32x8i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.32x32x8i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_32x32x16_i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.32x32x16.i8 %a0, %b0, %c0, 0, 0, none : (i64, i64, vector<16xi32>) -> vector<16xi32>
```
"""
function mfma_i32_32x32x16_i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.32x32x16.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_i32_32x32x32_i8`

Matrix fused multiply-add (MFMA) intrinsic. Computes `D = A * B + C`
with matrix operands. The `cbsz`, `abid`, and `blgp` attributes control
broadcast and block layout modes.

# Example
```mlir
%r0 = mfma.i32.32x32x32.i8 %a0, %b0, %c0, 0, 0, none : (vector<4xi32>, vector<4xi32>, vector<16xi32>) -> vector<16xi32>
```
"""
function mfma_i32_32x32x32_i8(
    a::Value, b::Value, c::Value; res::IR.Type, cbsz, abid, blgp, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("abid", abid),
        NamedAttribute("blgp", blgp),
    ]

    return IR.create_operation(
        "rocdl.mfma.i32.32x32x32.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_scale_f32_16x16x128_f8f6f4`

Scaled matrix fused multiply-add (MFMA) intrinsic with per-operand scaling.
The `opselA`/`opselB` and `scaleA`/`scaleB` arguments control the scaling
of input operands.

# Example
```mlir
// Scaled MFMA with fp8 * fp8 inputs.
%r0 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %a, %c, fp8_e4m3, fp8_e4m3, 0, %scaleA, 0, %scaleB :
  (vector<8xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>

// Scaled MFMA with fp8 * bf8 inputs.
%r1 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %a, %c, fp8_e4m3, fp8_e5m2, 0, %scaleA, 0, %scaleB :
  (vector<8xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>

// Scaled MFMA with fp8 * fp6 inputs (6xi32 operand B).
%r2 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %b6, %c, fp8_e4m3, fp6_e2m3, 0, %scaleA, 0, %scaleB :
  (vector<8xi32>, vector<6xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
```
"""
function mfma_scale_f32_16x16x128_f8f6f4(
    a::Value,
    b::Value,
    c::Value,
    scaleA::Value,
    scaleB::Value;
    res::IR.Type,
    cbsz,
    blgp,
    opselA,
    opselB,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("blgp", blgp),
        NamedAttribute("opselA", opselA),
        NamedAttribute("opselB", opselB),
    ]

    return IR.create_operation(
        "rocdl.mfma.scale.f32.16x16x128.f8f6f4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma_scale_f32_32x32x64_f8f6f4`

Scaled matrix fused multiply-add (MFMA) intrinsic with per-operand scaling.
The `opselA`/`opselB` and `scaleA`/`scaleB` arguments control the scaling
of input operands.

# Example
```mlir
// Scaled MFMA with fp8 * fp8 inputs.
%r0 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %a, %c, fp8_e4m3, fp8_e4m3, 0, %scaleA, 0, %scaleB :
  (vector<8xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>

// Scaled MFMA with fp8 * bf8 inputs.
%r1 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %a, %c, fp8_e4m3, fp8_e5m2, 0, %scaleA, 0, %scaleB :
  (vector<8xi32>, vector<8xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>

// Scaled MFMA with fp8 * fp6 inputs (6xi32 operand B).
%r2 = rocdl.mfma.scale.f32.32x32x64.f8f6f4 %a, %b6, %c, fp8_e4m3, fp6_e2m3, 0, %scaleA, 0, %scaleB :
  (vector<8xi32>, vector<6xi32>, vector<16xf32>, i32, i32) -> vector<16xf32>
```
"""
function mfma_scale_f32_32x32x64_f8f6f4(
    a::Value,
    b::Value,
    c::Value,
    scaleA::Value,
    scaleB::Value;
    res::IR.Type,
    cbsz,
    blgp,
    opselA,
    opselB,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("cbsz", cbsz),
        NamedAttribute("blgp", blgp),
        NamedAttribute("opselA", opselA),
        NamedAttribute("opselB", opselB),
    ]

    return IR.create_operation(
        "rocdl.mfma.scale.f32.32x32x64.f8f6f4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sdot2`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.sdot2 %a, %b, %c {clamp = true} :
     (vector<2xi16>, vector<2xi16>, i32) -> i32
```
"""
function sdot2(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.sdot2",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sdot4`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.sdot4 %a, %b, %c {clamp = true} :
     (i32, i32, i32) -> i32
```
"""
function sdot4(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.sdot4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sdot8`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.sdot8 %a, %b, %c {clamp = true} :
     (i32, i32, i32) -> i32
```
"""
function sdot8(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.sdot8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x32_bf16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x32_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x32_f16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x32_f16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x64_bf8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x64_bf8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x64.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x64_bf8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x64_bf8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x64.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x64_bf16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x64_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x64.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x64_f16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x64_f16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x64.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x64_fp8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x64_fp8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x64.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x64_fp8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x64_fp8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x64.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x128_bf8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x128_bf8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x128.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x128_bf8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x128_bf8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x128.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x128_fp8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x128_fp8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x128.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_16x16x128_fp8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_16x16x128_fp8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.16x16x128.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x16_bf16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x16_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x16.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x16_f16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x16_f16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x16.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x32_bf8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x32_bf8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x32.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x32_bf8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x32_bf8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x32.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x32_bf16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x32_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x32_f16`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x32_f16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x32_fp8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x32_fp8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x32.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x32_fp8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x32_fp8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x32.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x64_bf8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x64_bf8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x64.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x64_bf8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x64_bf8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x64.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x64_fp8_bf8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x64_fp8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x64.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_f32_32x32x64_fp8_fp8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_f32_32x32x64_fp8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.f32.32x32x64.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_i32_16x16x64_i8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_i32_16x16x64_i8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.i32.16x16x64.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_i32_16x16x128_i8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_i32_16x16x128_i8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.i32.16x16x128.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_i32_32x32x32_i8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_i32_32x32x32_i8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.i32.32x32x32.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`smfmac_i32_32x32x64_i8`

Sparse matrix fused multiply-accumulate (SMFMAC) intrinsic with 2:4
structured sparsity. The `index` operand provides the sparsity metadata,
and `cbsz`/`abid` control broadcast modes.

# Example
```mlir
// SMFMAC with f16 inputs.
%r0 = rocdl.smfmac.f32.16x16x32.f16 %a0, %b0, %c0, %idx, 0, 0 :
  (vector<4xf16>, vector<8xf16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with bf16 inputs.
%r1 = rocdl.smfmac.f32.16x16x32.bf16 %a1, %b1, %c0, %idx, 0, 0 :
  (vector<4xi16>, vector<8xi16>, vector<4xf32>, i32) -> vector<4xf32>

// SMFMAC with i8 inputs and i32 accumulator.
%r2 = rocdl.smfmac.i32.16x16x64.i8 %a2, %b2, %c2, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xi32>, i32) -> vector<4xi32>

// SMFMAC with fp8 inputs.
%r3 = rocdl.smfmac.f32.16x16x64.fp8.fp8 %a2, %b2, %c0, %idx, 0, 0 :
  (vector<2xi32>, vector<4xi32>, vector<4xf32>, i32) -> vector<4xf32>
```
"""
function smfmac_i32_32x32x64_i8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    cbsz,
    abid,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cbsz", cbsz), NamedAttribute("abid", abid)]

    return IR.create_operation(
        "rocdl.smfmac.i32.32x32x64.i8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sudot4`

Mixed-signedness packed dot-product with per-operand sign controls.
Computes `res = sum_i a[i]*b[i] + c`. Each lane of `a` is treated as
signed when `signA = true`; when `signA = false`, the unsigned lane
value is zero-extended into a wider signed integer. `signB` controls
the same for `b`. `clamp` controls result clamping.

These ops correspond to RDNA\'s unified mixed-sign `v_dot4_i32_iu8`
and `v_dot8_i32_iu4` instructions (gfx11+).

# Example
```mlir
%r = rocdl.sudot4 %a, %b, %c
       {signA = true, signB = false, clamp = true} :
     (i32, i32, i32) -> i32
```
"""
function sudot4(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.sudot4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sudot8`

Mixed-signedness packed dot-product with per-operand sign controls.
Computes `res = sum_i a[i]*b[i] + c`. Each lane of `a` is treated as
signed when `signA = true`; when `signA = false`, the unsigned lane
value is zero-extended into a wider signed integer. `signB` controls
the same for `b`. `clamp` controls result clamping.

These ops correspond to RDNA\'s unified mixed-sign `v_dot4_i32_iu8`
and `v_dot8_i32_iu4` instructions (gfx11+).

# Example
```mlir
%r = rocdl.sudot8 %a, %b, %c
       {signA = true, signB = false, clamp = true} :
     (i32, i32, i32) -> i32
```
"""
function sudot8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.sudot8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_bf16_16x16x32_bf16(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.bf16.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_bf16_16x16x64_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.bf16.16x16x64.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_bf16f32_16x16x64_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.bf16f32.16x16x64.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f16_16x16x32_f16(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f16.16x16x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f16_16x16x64_f16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f16.16x16x64.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f16_16x16x128_bf8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f16.16x16x128.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f16_16x16x128_bf8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f16.16x16x128.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f16_16x16x128_fp8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f16.16x16x128.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f16_16x16x128_fp8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f16.16x16x128.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x32_bf8_bf8(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x32.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x32_bf8_fp8(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x32.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x32_bf16(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x32_f16(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x32_fp8_bf8(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x32.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x32_fp8_fp8(
    a::Value, b::Value, c::Value, index::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x32.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x64_bf16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x64.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x64_f16(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x64.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x128_bf8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x128.bf8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x128_bf8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x128.bf8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x128_fp8_bf8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x128.fp8.bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_f32_16x16x128_fp8_fp8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.swmmac.f32.16x16x128.fp8.fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_i32_16x16x32_iu4(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.swmmac.i32.16x16x32.iu4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_i32_16x16x32_iu8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.swmmac.i32.16x16x32.iu8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_i32_16x16x64_iu4(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.swmmac.i32.16x16x64.iu4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function swmmac_i32_16x16x128_iu8(
    a::Value,
    b::Value,
    c::Value,
    index::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, index]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.swmmac.i32.16x16x128.iu8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`udot2`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.udot2 %a, %b, %c {clamp = true} :
     (vector<2xi16>, vector<2xi16>, i32) -> i32
```
"""
function udot2(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.udot2",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`udot4`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.udot4 %a, %b, %c {clamp = true} :
     (i32, i32, i32) -> i32
```
"""
function udot4(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.udot4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`udot8`

Packed intra-lane dot-product with optional result clamping (`clamp`).
Computes `res = sum_i a[i]*b[i] + c`, where `a` and `b` hold packed
4/8/16-bit data (for `dot2`,`dot4`,`dot8`).

# Example
```mlir
%r = rocdl.udot8 %a, %b, %c {clamp = true} :
     (i32, i32, i32) -> i32
```
"""
function udot8(
    a::Value, b::Value, c::Value; res::IR.Type, clamp=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.udot8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_bf16_16x16x16_bf16`

Wave Matrix Multiply-Accumulate (WMMA) with output operand selection.

# Example
```mlir
// WMMA f16 with opsel control.
%r = rocdl.wmma.f16.16x16x16.f16 %a, %b, %c {opsel = false} :
  (vector<16xf16>, vector<16xf16>, vector<16xf16>) -> vector<16xf16>
```
"""
function wmma_bf16_16x16x16_bf16(
    a::Value, b::Value, c::Value; res::IR.Type, opsel=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(opsel) && push!(attributes, NamedAttribute("opsel", opsel))

    return IR.create_operation(
        "rocdl.wmma.bf16.16x16x16.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_bf16_16x16x32_bf16`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_bf16_16x16x32_bf16(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.bf16.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_bf16f32_16x16x32_bf16`

Wave Matrix Multiply-Accumulate (WMMA) with different C and D types.

# Example
```mlir
// WMMA bf16 output from f32 accumulator with bf16 inputs.
%r = rocdl.wmma.bf16f32.16x16x32.bf16 %a, %b, %c, modC = none :
  (vector<16xbf16>, vector<16xbf16>, vector<8xf32>) -> vector<16xbf16>
```
"""
function wmma_bf16f32_16x16x32_bf16(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.bf16f32.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x16_f16`

Wave Matrix Multiply-Accumulate (WMMA) with output operand selection.

# Example
```mlir
// WMMA f16 with opsel control.
%r = rocdl.wmma.f16.16x16x16.f16 %a, %b, %c {opsel = false} :
  (vector<16xf16>, vector<16xf16>, vector<16xf16>) -> vector<16xf16>
```
"""
function wmma_f16_16x16x16_f16(
    a::Value, b::Value, c::Value; res::IR.Type, opsel=nothing, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(opsel) && push!(attributes, NamedAttribute("opsel", opsel))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x16.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x32_f16`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x32_f16(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x64_bf8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x64_bf8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x64.bf8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x64_bf8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x64_bf8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x64.bf8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x64_fp8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x64_fp8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x64.fp8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x64_fp8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x64_fp8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x64.fp8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x128_bf8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x128_bf8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x128.bf8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x128_bf8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x128_bf8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x128.bf8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x128_fp8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x128_fp8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x128.fp8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f16_16x16x128_fp8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f16_16x16x128_fp8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f16.16x16x128.fp8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x4_f32`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x4_f32(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x4.f32",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x16_bf8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

# Example
```mlir
// WMMA with f16 inputs and f32 accumulator.
%r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
  (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x16_bf8_bf8(
    a::Value, b::Value, c::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x16.bf8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x16_bf8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

# Example
```mlir
// WMMA with f16 inputs and f32 accumulator.
%r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
  (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x16_bf8_fp8(
    a::Value, b::Value, c::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x16.bf8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x16_bf16`

Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

# Example
```mlir
// WMMA with f16 inputs and f32 accumulator.
%r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
  (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x16_bf16(
    a::Value, b::Value, c::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x16.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x16_f16`

Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

# Example
```mlir
// WMMA with f16 inputs and f32 accumulator.
%r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
  (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x16_f16(
    a::Value, b::Value, c::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x16.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x16_fp8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

# Example
```mlir
// WMMA with f16 inputs and f32 accumulator.
%r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
  (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x16_fp8_bf8(
    a::Value, b::Value, c::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x16.fp8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x16_fp8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) intrinsic.

# Example
```mlir
// WMMA with f16 inputs and f32 accumulator.
%r = rocdl.wmma.f32.16x16x16.f16 %a, %b, %c :
  (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x16_fp8_fp8(
    a::Value, b::Value, c::Value; res::IR.Type, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x16.fp8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x32_bf16`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x32_bf16(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x32.bf16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x32_f16`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x32_f16(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x32.f16",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x64_bf8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x64_bf8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x64.bf8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x64_bf8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x64_bf8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x64.bf8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x64_fp8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x64_fp8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x64.fp8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x64_fp8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x64_fp8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x64.fp8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x128_bf8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x128_bf8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x128.bf8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x128_bf8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x128_bf8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x128.bf8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x128_fp8_bf8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x128_fp8_bf8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x128.fp8_bf8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_f32_16x16x128_fp8_fp8`

Wave Matrix Multiply-Accumulate (WMMA) with modC and reuse controls.

# Example
```mlir
// WMMA f32 with fp8 inputs and modC/reuse controls.
%r = rocdl.wmma.f32.16x16x64.fp8_fp8 %a, %b, %c, modC = none :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>) -> vector<8xf32>
```
"""
function wmma_f32_16x16x128_fp8_fp8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    modC=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.f32.16x16x128.fp8_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_i32_16x16x16_iu4`

Wave Matrix Multiply-Accumulate (WMMA) for integer types with
sign and clamp control.

# Example
```mlir
// WMMA i32 with unsigned i8 inputs.
%r = rocdl.wmma.i32.16x16x16.iu8 %a, %b, %c
  {signA = false, signB = false, clamp = false} :
  (vector<4xi32>, vector<4xi32>, vector<8xi32>) -> vector<8xi32>
```
"""
function wmma_i32_16x16x16_iu4(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.wmma.i32.16x16x16.iu4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_i32_16x16x16_iu8`

Wave Matrix Multiply-Accumulate (WMMA) for integer types with
sign and clamp control.

# Example
```mlir
// WMMA i32 with unsigned i8 inputs.
%r = rocdl.wmma.i32.16x16x16.iu8 %a, %b, %c
  {signA = false, signB = false, clamp = false} :
  (vector<4xi32>, vector<4xi32>, vector<8xi32>) -> vector<8xi32>
```
"""
function wmma_i32_16x16x16_iu8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.wmma.i32.16x16x16.iu8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_i32_16x16x32_iu4`

Wave Matrix Multiply-Accumulate (WMMA) for integer types with
sign and clamp control.

# Example
```mlir
// WMMA i32 with unsigned i8 inputs.
%r = rocdl.wmma.i32.16x16x16.iu8 %a, %b, %c
  {signA = false, signB = false, clamp = false} :
  (vector<4xi32>, vector<4xi32>, vector<8xi32>) -> vector<8xi32>
```
"""
function wmma_i32_16x16x32_iu4(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.wmma.i32.16x16x32.iu4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_i32_16x16x64_iu8`

Wave Matrix Multiply-Accumulate (WMMA) for integer types with
sign, reuse, and clamp controls.

# Example
```mlir
// WMMA i32 with unsigned i8 inputs and reuse controls.
%r = rocdl.wmma.i32.16x16x64.iu8 %a, %b, %c
  {signA = false, signB = false, reuseA = false, reuseB = false, clamp = false} :
  (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<8xi32>
```
"""
function wmma_i32_16x16x64_iu8(
    a::Value,
    b::Value,
    c::Value;
    res::IR.Type,
    signA=nothing,
    signB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(signA) && push!(attributes, NamedAttribute("signA", signA))
    !isnothing(signB) && push!(attributes, NamedAttribute("signB", signB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "rocdl.wmma.i32.16x16x64.iu8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_scale16_f32_16x16x128_f8f6f4`

Scaled Wave Matrix Multiply-Accumulate (WMMA) with per-operand scaling.

# Example
```mlir
// Scaled WMMA with f8f6f4 format inputs.
%r = rocdl.wmma.scale.f32.16x16x128.f8f6f4 %a, %b, %c, %scaleA, %scaleB
  fmtA = fp8_e4m3, fmtB = fp8_e4m3, modC = none,
  scaleAType = row0, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
```
"""
function wmma_scale16_f32_16x16x128_f8f6f4(
    a::Value,
    b::Value,
    c::Value,
    scaleA::Value,
    scaleB::Value;
    res::IR.Type,
    fmtA=nothing,
    fmtB=nothing,
    modC=nothing,
    scaleAType=nothing,
    fmtScaleA=nothing,
    scaleBType=nothing,
    fmtScaleB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(fmtA) && push!(attributes, NamedAttribute("fmtA", fmtA))
    !isnothing(fmtB) && push!(attributes, NamedAttribute("fmtB", fmtB))
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(scaleAType) && push!(attributes, NamedAttribute("scaleAType", scaleAType))
    !isnothing(fmtScaleA) && push!(attributes, NamedAttribute("fmtScaleA", fmtScaleA))
    !isnothing(scaleBType) && push!(attributes, NamedAttribute("scaleBType", scaleBType))
    !isnothing(fmtScaleB) && push!(attributes, NamedAttribute("fmtScaleB", fmtScaleB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.scale16.f32.16x16x128.f8f6f4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_scale16_f32_32x16x128_f4`

Scaled Wave Matrix Multiply-Accumulate (WMMA) for F4 format inputs.

# Example
```mlir
// Scaled WMMA with f4 format inputs.
%r = rocdl.wmma.scale.f32.16x16x128.f4 %a, %b, %c, %scaleA, %scaleB
  modC = none, scaleAType = row0, fmtScaleA = e8,
  scaleBType = row0, fmtScaleB = e8 :
  (vector<8xi32>, vector<8xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
```
"""
function wmma_scale16_f32_32x16x128_f4(
    a::Value,
    b::Value,
    c::Value,
    scaleA::Value,
    scaleB::Value;
    res::IR.Type,
    modC=nothing,
    scaleAType=nothing,
    fmtScaleA=nothing,
    scaleBType=nothing,
    fmtScaleB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(scaleAType) && push!(attributes, NamedAttribute("scaleAType", scaleAType))
    !isnothing(fmtScaleA) && push!(attributes, NamedAttribute("fmtScaleA", fmtScaleA))
    !isnothing(scaleBType) && push!(attributes, NamedAttribute("scaleBType", scaleBType))
    !isnothing(fmtScaleB) && push!(attributes, NamedAttribute("fmtScaleB", fmtScaleB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.scale16.f32.32x16x128.f4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_scale_f32_16x16x128_f8f6f4`

Scaled Wave Matrix Multiply-Accumulate (WMMA) with per-operand scaling.

# Example
```mlir
// Scaled WMMA with f8f6f4 format inputs.
%r = rocdl.wmma.scale.f32.16x16x128.f8f6f4 %a, %b, %c, %scaleA, %scaleB
  fmtA = fp8_e4m3, fmtB = fp8_e4m3, modC = none,
  scaleAType = row0, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 :
  (vector<16xi32>, vector<16xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
```
"""
function wmma_scale_f32_16x16x128_f8f6f4(
    a::Value,
    b::Value,
    c::Value,
    scaleA::Value,
    scaleB::Value;
    res::IR.Type,
    fmtA=nothing,
    fmtB=nothing,
    modC=nothing,
    scaleAType=nothing,
    fmtScaleA=nothing,
    scaleBType=nothing,
    fmtScaleB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(fmtA) && push!(attributes, NamedAttribute("fmtA", fmtA))
    !isnothing(fmtB) && push!(attributes, NamedAttribute("fmtB", fmtB))
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(scaleAType) && push!(attributes, NamedAttribute("scaleAType", scaleAType))
    !isnothing(fmtScaleA) && push!(attributes, NamedAttribute("fmtScaleA", fmtScaleA))
    !isnothing(scaleBType) && push!(attributes, NamedAttribute("scaleBType", scaleBType))
    !isnothing(fmtScaleB) && push!(attributes, NamedAttribute("fmtScaleB", fmtScaleB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.scale.f32.16x16x128.f8f6f4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma_scale_f32_32x16x128_f4`

Scaled Wave Matrix Multiply-Accumulate (WMMA) for F4 format inputs.

# Example
```mlir
// Scaled WMMA with f4 format inputs.
%r = rocdl.wmma.scale.f32.16x16x128.f4 %a, %b, %c, %scaleA, %scaleB
  modC = none, scaleAType = row0, fmtScaleA = e8,
  scaleBType = row0, fmtScaleB = e8 :
  (vector<8xi32>, vector<8xi32>, vector<8xf32>, i32, i32) -> vector<8xf32>
```
"""
function wmma_scale_f32_32x16x128_f4(
    a::Value,
    b::Value,
    c::Value,
    scaleA::Value,
    scaleB::Value;
    res::IR.Type,
    modC=nothing,
    scaleAType=nothing,
    fmtScaleA=nothing,
    scaleBType=nothing,
    fmtScaleB=nothing,
    reuseA=nothing,
    reuseB=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[a, b, c, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(modC) && push!(attributes, NamedAttribute("modC", modC))
    !isnothing(scaleAType) && push!(attributes, NamedAttribute("scaleAType", scaleAType))
    !isnothing(fmtScaleA) && push!(attributes, NamedAttribute("fmtScaleA", fmtScaleA))
    !isnothing(scaleBType) && push!(attributes, NamedAttribute("scaleBType", scaleBType))
    !isnothing(fmtScaleB) && push!(attributes, NamedAttribute("fmtScaleB", fmtScaleB))
    !isnothing(reuseA) && push!(attributes, NamedAttribute("reuseA", reuseA))
    !isnothing(reuseB) && push!(attributes, NamedAttribute("reuseB", reuseB))

    return IR.create_operation(
        "rocdl.wmma.scale.f32.32x16x128.f4",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end
end # rocdl
