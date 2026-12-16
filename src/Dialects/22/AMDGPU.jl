module amdgpu

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`dpp`

This operation represents DPP functionality in a GPU program.
 DPP provides the following operations:
- Full crossbar in a group of four (`quad_perm`)
- Wavefront shift left by one lane (`wave_shl`)
- Wavefront shift right by one lane (`wave_shr`)
- Wavefront rotate right by one lane (`wave_ror`)
- Wavefront rotate left by one lane (`wave_rol`)
- Row shift left by 1–15 lanes (`row_shl`)
- Row shift right by 1–15 lanes (`row_shr`)
- Row rotate right by 1–15 lanes (`row_ror`)
- Reverse within a row (`row_mirror`)
- Reverse within a half-row (`row_half_mirror`)
- Broadcast the 15th lane of each row to the next row (`row_bcast`)
- Broadcast lane 31 to rows 2 and 3 (`row_bcast`)
"""
function dpp(
    old::Value,
    src::Value;
    result=nothing::Union{Nothing,IR.Type},
    kind,
    permArgument=nothing,
    row_mask=nothing,
    bank_mask=nothing,
    bound_ctrl=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[old, src]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(permArgument) &&
        push!(attributes, NamedAttribute("permArgument", permArgument))
    !isnothing(row_mask) && push!(attributes, NamedAttribute("row_mask", row_mask))
    !isnothing(bank_mask) && push!(attributes, NamedAttribute("bank_mask", bank_mask))
    !isnothing(bound_ctrl) && push!(attributes, NamedAttribute("bound_ctrl", bound_ctrl))

    return IR.create_operation(
        "amdgpu.dpp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`ext_packed_fp8`

Extend one or two 8-bit floats in `source[index]` to a 32-bit float or
two floats and return them.

This rather unusual signature arises from the fact that AMD GPUs cannot
easily work with sub 32-bit quantities, so the compiler intrinsics for
extending 8-bit floats (which are, currently, the only way to work with
this operation) take packed vectors of 4 such floats.

If the passed-in vector has fewer than four elements, or the input is scalar,
the remaining values in the <4 x i8> will be filled with
undefined values as needed.
"""
function ext_packed_fp8(source::Value; res::IR.Type, index, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("index", index),]

    return IR.create_operation(
        "amdgpu.ext_packed_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fat_raw_buffer_cast`

Wraps the memory pointed to by `source` as a raw buffer fat pointer, or,
in LLVM terms, a `ptr addrspace(7)`, returning a memref that has the same
sizes and layout but the `#amdgpu.address_space<fat_raw_buffer>`
address space.

This memref can be used with standard memref operations like `memref.load`,
`memref.store`, and `memref.atomicrmw`, which will be lowered to the relevant
buffer intrinsics. (`vector.masked_load/store` will work once there\'s backend
support for lowering them, and then this document will be updated)

If `validBytes` is given, it is the number of bytes that will be valid as
an offset to `out`. If it is not provided, this will be inferred from
the size of the memref during lowering. This size is
max_{d = 0 upto rank(source)} (sizes[d] * strides[d]) * sizeof(element type).

The flags of the buffer descriptor will be set up to enable raw usage -
for example, stride = 0, add_tid = 0, and so on. The `boundsCheck`
property determines if bounds checking is enabled or not (on architectures
where this can be controlled - that is, on RDNA chips).

If `cacheSwizzleStride` is provided, L1 cache swizzling will be enabled
on architectures that support it. This swizzling, unlike the main swizzling
mode (whose usage makes a buffer non-raw) does not affect index calculation,
but does affect cache behavior. Mixing access between cache-swizzled raw
buffers and other forms of memory access, like ordinary pointer loads or
unswizzled buffer pointers can cause incorrect behavior and must be avoided.

This operation preserves the sizes, strides, and offset of the input
memref - they\'ll be added in by `memref.load` later. However, if
`resetOffset` is set, that offset will be added to the base pointer.
If the value of the memref\'s offset is not uniform (independent of the lane/thread ID),
this will lead to substantially decreased performance due to the need for
a waterfall loop on the base address of the buffer resource.
"""
function fat_raw_buffer_cast(
    source::Value,
    validBytes=nothing::Union{Nothing,Value};
    cacheSwizzleStride=nothing::Union{Nothing,Value},
    result=nothing::Union{Nothing,IR.Type},
    boundsCheck=nothing,
    resetOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(validBytes) && push!(operands, validBytes)
    !isnothing(cacheSwizzleStride) && push!(operands, cacheSwizzleStride)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(validBytes)), Int(!isnothing(cacheSwizzleStride))
        ]),
    )
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(resetOffset) && push!(attributes, NamedAttribute("resetOffset", resetOffset))

    return IR.create_operation(
        "amdgpu.fat_raw_buffer_cast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`gather_to_lds`

The `amdgpu.gather_to_lds` op is a wrapper around the `global_load_lds` instructions.

Operands:
* `\$src`: global memory (including fat buffer) memref to read from.
* `\$srcIndices`: indices into `\$src` to read from for this thread.
* `\$dst`: LDS memory memref to write to.
* `\$dstIndices`: base indices into `\$dst` to write to for the subgroup of this thread.
  The elements gathered by the subgroup will be written contiguously in order of lane ID
  starting at `\$dst[\$dstIndices]`. Byte-sized (ex. i8) or short-sized (ex. i16)
  types will be zero-padded/extended to 32 bits before being written. 96-bit types
  (ex. vector<3xf32>) will be zero-padded to 128 bits before being written. Only the
  offsets held by lane 0 are used.
* `\$transferType`: type of the data to be transferred by each thread. This is used to determine
  the size of the data to be transferred and the number of threads in the subgroup.
  The transfer type must be a scalar type or a vector type with a single element type.

The `\$dst`, along with its indices, points to the memory location the subgroup of this thread
will write to.

Note: only supported on gfx9 and gfx10.
"""
function gather_to_lds(
    src::Value,
    srcIndices::Vector{Value},
    dst::Value,
    dstIndices::Vector{Value};
    transferType,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src, srcIndices..., dst, dstIndices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("transferType", transferType),]
    push!(attributes, operandsegmentsizes([1, length(srcIndices), 1, length(dstIndices)]))

    return IR.create_operation(
        "amdgpu.gather_to_lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`lds_barrier`

`amdgpu.lds_barrier` is both a barrier (all workitems in a workgroup must reach
the barrier before any of them may proceed past it) and a wait for all
operations that affect the Local Data Store (LDS) issued from that wrokgroup
to complete before the workgroup may continue. Since the LDS is per-workgroup
memory, this barrier may be used, for example, to ensure all workitems have
written data to LDS before any workitem attempts to read from it.

Note that `lds_barrier` does **not** force reads to or from global memory
to complete before execution continues. Therefore, it should be used when
operations on global memory can be issued far in advance of when their results
are used (for example, by writing them to LDS).

WARNING: On architectures that do not support the BackOffBarrier feature,
(those which will implement this barrier by emitting inline assembly),
use of this operation will impede the usabiliity of memory watches (including
breakpoints set on variables) when debugging.
"""
function lds_barrier(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "amdgpu.lds_barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mfma`

The `amdgpu.mfma` op is an MLIR wrapper around intrinsics
for various `mfma` instructions in the CDNA architecture, which perform
multiple outer products in order to allow fast matrix multiplication.

The wrapper will select an appropriate `mfma` instruction, if one is available,
based on the provided `m`, `k`, `n`, and `nBlks` attributes, along with the
types of the source and destination arguments.

For information on the layouts of the input and output matrices (which are stored
in `sourceA`, `sourceB`, `destC`, and `destD`), see the CDNA ISA documentation.

The `cbsz`, `abid`, and `blgp` parameters control how the lanes of the wave
are permuted when matrix data is being loaded: `blgp` can be any number of
fixed permutations, `cbsz` specifies the log_2 of the number of chunks the lanes
holding sourceA are split into, and `abid` selects one of those chunks.

Note, this wrapper allows specifying `vector<4Kxi8>` arguments to MFMA
intrinsics that take an integer type of width `4K`. For example,
one can provide a vector<4xi8> as an argument to an MFMA instruction that
logically takes 4 i8s but whose intrinsics are specified to take an i32.
In these cases, the bytes in the vector will be concatenated in little-endian
order (that is, v[0] will go to arg[7:0], v[1] to arg[15:8] and so on).

The negateA, negateB, and negateC flags are only supported for double-precision
operations on gfx94x.

# Example
```mlir
  %0 = amdgpu.mfma 16x16x16 %matA * %matB + %matC
    : vector<4xf16>, vector<4xf16>, vector<4xf32>

  %1 = amdgpu.mfma 32x32x1 %matD * %matE + %matF
    { abid = 1 : i32, cbsz = 1 : i32, blocks = 2 : i32 }
    blgp = bcast_second_32 : f32, f32, vector<32xf32>
```
"""
function mfma(
    sourceA::Value,
    sourceB::Value,
    destC::Value;
    destD=nothing::Union{Nothing,IR.Type},
    m,
    n,
    k,
    blocks=nothing,
    cbsz=nothing,
    abid=nothing,
    blgp=nothing,
    reducePrecision=nothing,
    negateA=nothing,
    negateB=nothing,
    negateC=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[sourceA, sourceB, destC]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m), NamedAttribute("n", n), NamedAttribute("k", k)
    ]
    !isnothing(destD) && push!(op_ty_results, destD)
    !isnothing(blocks) && push!(attributes, NamedAttribute("blocks", blocks))
    !isnothing(cbsz) && push!(attributes, NamedAttribute("cbsz", cbsz))
    !isnothing(abid) && push!(attributes, NamedAttribute("abid", abid))
    !isnothing(blgp) && push!(attributes, NamedAttribute("blgp", blgp))
    !isnothing(reducePrecision) &&
        push!(attributes, NamedAttribute("reducePrecision", reducePrecision))
    !isnothing(negateA) && push!(attributes, NamedAttribute("negateA", negateA))
    !isnothing(negateB) && push!(attributes, NamedAttribute("negateB", negateB))
    !isnothing(negateC) && push!(attributes, NamedAttribute("negateC", negateC))

    return IR.create_operation(
        "amdgpu.mfma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`make_dma_base`

This operation creates a pair of addresses that will be used by tensor_load_to_lds
and tensor_store_from_lds.

This operation creates a value corresponding to the tensor descriptor (D#) group 0
found in TensorLoadToLDSOp and TensorStoreFromLDSOp in the rocdl dialect.

For example:

```mlir
  %base = amdgpu.make_dma_base %global[%idx0, %idx1], %lds[%idx2, %idx3] : memref<64x64xi32>, memref<64x64xi32, #gpu.address_space<workgroup>> -> !amdgpu.tdm_base<i32>
  %descriptor = amdgpu.make_dma_descriptor %base globalSize [2, 2] globalStride [2, 1] sharedSize [2, 2] : !amdgpu.tdm_base<i32> -> !amdgpu.tdm_descriptor
  amdgpu.tensor_load_to_lds %descriptor : !amdgpu.tdm_descriptor
```

to

```mlir
  // pseudo-code
  %global_base = llvm.extractvalue %global_memref[1]
  %global_address = llvm.get_element_ptr ...

  %lds_base = llvm.extractvalue %lds_memref[1]
  %lds_address = llvm.get_element_ptr ...

  // Definition of %base
  %undef = llvm.mlir.undef : vector<4xi32>
  %v0 = llvm.insertelement %15, %undef[0] : vector<4xi32>
  %v1 = llvm.insertelement %lds_address, %v0[1] : vector<4xi32>
  %v2 = llvm.insertelement %global_address_low, %v1[2] : vector<4xi32>
  %base = llvm.insertelement %global_address_high, %v2[3] : vector<4xi32>

  rocdl.tensor.load.to.lds %base, %dgroup1, %dgroup2, %dgroup3 cachepolicy 0 : vector<4xi32>, vector<8xi32>
```

These tensor DMA operations were introduced in gfx1250.
"""
function make_dma_base(
    global_::Value,
    global_indices::Vector{Value},
    lds::Value,
    lds_indices::Vector{Value};
    base::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[base,]
    operands = Value[global_, global_indices..., lds, lds_indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(
        attributes, operandsegmentsizes([1, length(global_indices), 1, length(lds_indices)])
    )

    return IR.create_operation(
        "amdgpu.make_dma_base",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`make_dma_descriptor`

Make all descriptor groups needed by tensor memory operations.

The \$base operand corresponds to the base pair addresses, one must be an address in LDS
while the other must be a global memory location.

\$global_{static/dynamic}_sizes determine the size of the tensor.
\$global_{static/dynamic}_strides determine the strides of the tensor.
\$shared_{static/dynamic}_sizes determines the size of the tile.

\$workgroup_mask broadcast load to workgroups inside of a workgroup cluster
(0 = do not broadcast result to workgroup, 1 = broadcast result to workgroup). Ignored for stores.
An all zeros mask is interpreted as a non-broadcasted load.

\$early_timeout return data to requesters as soon as cache supplies it.

Padding can be applied to the LDS address when copying from memory to LDS,
but not when copying from LDS to memory.
The values in the padded target addresses remain the same as before the operation was applied.
\$pad_interval must be a power of two contained in [2, 256].
\$pad_amount must be a value contained in [1, 128].

\$atomic_barrier_address must be aligned to 8 bytes.

2D and 3D tensors may be iterated over by setting \$global_increment, \$lds_increment, and \$iteration_count.
\$global_increment determines how much to increment the starting global memory address per iteration in units of the \$base\'s element type.
\$lds_increment determines how much to increment the starting LDS address per iteration in units of the \$base\'s element type.
\$iterate_count determines how many times to iterate, it must be a value in the inclusive interval [1, 256].

```mlir
 // Example of moving a two-dimensional tensor to LDS.
 %base = amdgpu.make_dma_base %global[0, 0], %lds[0, 0] : memref<64x64xi32>, memref<64x64xi32, #gpu.address_space<workgroup>> -> !amdgpu.tdm_base<i32>
 %descriptor = amdgpu.make_dma_descriptor %base globalSize [64, 64] globalStride [64, 1] sharedSize [64, 64] : !amdgpu.tdm_base<i32> -> !amdgpu.tdm_descriptor
 amdgpu.tensor_load_to_lds %descriptor : !amdgpu.tdm_descriptor

 // Example of moving a two dimension tensor to LDS where padding is applied after every integer.
 %base = amdgpu.make_dma_base %global[0, 0], %lds[0, 0] : memref<32x32xi32>, memref<64x64xi32, #gpu.address_space<workgroup>> -> !amdgpu.tdm_base<i32>
 %descriptor = amdgpu.make_dma_descriptor %base globalSize [32, 32] globalStride [32, 1] sharedSize [64, 64] padShared(%pad_amount every %pad_interval) : !amdgpu.tdm_base<i32> -> !amdgpu.tdm_descriptor
 amdgpu.tensor_load_to_lds %descriptor : !amdgpu.tdm_descriptor
```
"""
function make_dma_descriptor(
    base::Value,
    global_dynamic_sizes::Vector{Value},
    global_dynamic_strides::Vector{Value},
    shared_dynamic_sizes::Vector{Value},
    workgroup_mask=nothing::Union{Nothing,Value};
    early_timeout=nothing::Union{Nothing,Value},
    pad_amount=nothing::Union{Nothing,Value},
    pad_interval=nothing::Union{Nothing,Value},
    atomic_barrier_address=nothing::Union{Nothing,Value},
    atomic_barrier_indices::Vector{Value},
    global_increment=nothing::Union{Nothing,Value},
    lds_increment=nothing::Union{Nothing,Value},
    iteration_count=nothing::Union{Nothing,Value},
    desc=nothing::Union{Nothing,IR.Type},
    global_static_sizes,
    global_static_strides,
    shared_static_sizes,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        base,
        global_dynamic_sizes...,
        global_dynamic_strides...,
        shared_dynamic_sizes...,
        atomic_barrier_indices...,
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("global_static_sizes", global_static_sizes),
        NamedAttribute("global_static_strides", global_static_strides),
        NamedAttribute("shared_static_sizes", shared_static_sizes),
    ]
    !isnothing(workgroup_mask) && push!(operands, workgroup_mask)
    !isnothing(early_timeout) && push!(operands, early_timeout)
    !isnothing(pad_amount) && push!(operands, pad_amount)
    !isnothing(pad_interval) && push!(operands, pad_interval)
    !isnothing(atomic_barrier_address) && push!(operands, atomic_barrier_address)
    !isnothing(global_increment) && push!(operands, global_increment)
    !isnothing(lds_increment) && push!(operands, lds_increment)
    !isnothing(iteration_count) && push!(operands, iteration_count)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            length(global_dynamic_sizes),
            length(global_dynamic_strides),
            length(shared_dynamic_sizes),
            Int(!isnothing(workgroup_mask)),
            Int(!isnothing(early_timeout)),
            Int(!isnothing(pad_amount)),
            Int(!isnothing(pad_interval)),
            Int(!isnothing(atomic_barrier_address)),
            length(atomic_barrier_indices),
            Int(!isnothing(global_increment)),
            Int(!isnothing(lds_increment)),
            Int(!isnothing(iteration_count)),
        ]),
    )
    !isnothing(desc) && push!(op_ty_results, desc)

    return IR.create_operation(
        "amdgpu.make_dma_descriptor",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`make_gather_dma_base`

This operation creates a pair of addresses that will be used by `tensor_load_to_lds`
and `tensor_store_from_lds`.

This operation creates a value corresponding to the tensor descriptor (D#) group 0
found in TensorLoadToLDSOp and TensorStoreFromLDSOp in the rocdl dialect.

Unlike `make_dma_base`, this operation returns `!amdgpu.tdm_gather_base<\$element_type, \$index_type>`
which is only compatible with `make_gather_dma_descriptor`. Using the descriptor returned
by `make_gather_dma_descriptor` will set the `tensor_load_to_lds` and `tensor_store_from_lds` to gather mode.

```mlir
  %base = amdgpu.make_gather_dma_base %global[%idx0, %idx1], %lds[%idx2, %idx3] : memref<64x64xi32>, memref<64x64xi32, #gpu.address_space<workgroup>> -> !amdgpu.tdm_gather_base<i32, i16>
  // %indices : i16
  %descriptor = amdgpu.make_gather_dma_descriptor %base[%indices] globalSize [2, 2] globalStride [2, 1] sharedSize [2, 2] : !amdgpu.tdm_gather_base<i32, i16>, i16 -> !amdgpu.tdm_descriptor
  amdgpu.tensor_load_to_lds %descriptor : !amdgpu.tdm_descriptor
```
"""
function make_gather_dma_base(
    global_::Value,
    global_indices::Vector{Value},
    lds::Value,
    lds_indices::Vector{Value};
    base::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[base,]
    operands = Value[global_, global_indices..., lds, lds_indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(
        attributes, operandsegmentsizes([1, length(global_indices), 1, length(lds_indices)])
    )

    return IR.create_operation(
        "amdgpu.make_gather_dma_base",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function make_gather_dma_descriptor(
    base::Value,
    indices::Value,
    global_dynamic_sizes::Vector{Value},
    global_dynamic_strides::Vector{Value},
    shared_dynamic_sizes::Vector{Value},
    workgroup_mask=nothing::Union{Nothing,Value};
    early_timeout=nothing::Union{Nothing,Value},
    pad_amount=nothing::Union{Nothing,Value},
    pad_interval=nothing::Union{Nothing,Value},
    atomic_barrier_address=nothing::Union{Nothing,Value},
    atomic_barrier_indices::Vector{Value},
    global_increment=nothing::Union{Nothing,Value},
    lds_increment=nothing::Union{Nothing,Value},
    iteration_count=nothing::Union{Nothing,Value},
    desc=nothing::Union{Nothing,IR.Type},
    global_static_sizes,
    global_static_strides,
    shared_static_sizes,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        base,
        indices,
        global_dynamic_sizes...,
        global_dynamic_strides...,
        shared_dynamic_sizes...,
        atomic_barrier_indices...,
    ]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("global_static_sizes", global_static_sizes),
        NamedAttribute("global_static_strides", global_static_strides),
        NamedAttribute("shared_static_sizes", shared_static_sizes),
    ]
    !isnothing(workgroup_mask) && push!(operands, workgroup_mask)
    !isnothing(early_timeout) && push!(operands, early_timeout)
    !isnothing(pad_amount) && push!(operands, pad_amount)
    !isnothing(pad_interval) && push!(operands, pad_interval)
    !isnothing(atomic_barrier_address) && push!(operands, atomic_barrier_address)
    !isnothing(global_increment) && push!(operands, global_increment)
    !isnothing(lds_increment) && push!(operands, lds_increment)
    !isnothing(iteration_count) && push!(operands, iteration_count)
    push!(
        attributes,
        operandsegmentsizes([
            1,
            1,
            length(global_dynamic_sizes),
            length(global_dynamic_strides),
            length(shared_dynamic_sizes),
            Int(!isnothing(workgroup_mask)),
            Int(!isnothing(early_timeout)),
            Int(!isnothing(pad_amount)),
            Int(!isnothing(pad_interval)),
            Int(!isnothing(atomic_barrier_address)),
            length(atomic_barrier_indices),
            Int(!isnothing(global_increment)),
            Int(!isnothing(lds_increment)),
            Int(!isnothing(iteration_count)),
        ]),
    )
    !isnothing(desc) && push!(op_ty_results, desc)

    return IR.create_operation(
        "amdgpu.make_gather_dma_descriptor",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`memory_counter_wait`

Wait for the specified counters to be less-than or equal-to the provided
values before continuing.

Counters can lower to different instructions on different architectires,
including clamping to the some HW supported max value or combining multiple
counters into one.
"""
function memory_counter_wait(;
    load=nothing,
    store=nothing,
    ds=nothing,
    exp=nothing,
    tensor=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(load) && push!(attributes, NamedAttribute("load", load))
    !isnothing(store) && push!(attributes, NamedAttribute("store", store))
    !isnothing(ds) && push!(attributes, NamedAttribute("ds", ds))
    !isnothing(exp) && push!(attributes, NamedAttribute("exp", exp))
    !isnothing(tensor) && push!(attributes, NamedAttribute("tensor", tensor))

    return IR.create_operation(
        "amdgpu.memory_counter_wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`packed_scaled_trunc`

Scale and round the inputs `source` (which is undefined if not
specified) into the low or high word (bottom two or top two) elements
of the returned vector, keeping the other two elements of `existing`
unchanged if present (or undefined if it was not passed in).

The reason for this odd signature is that AMD GPUs cannot easily work with
sub-registers, and so the conversion intrinsics take 32-bit wide
packed vectors of float values.
"""
function packed_scaled_trunc(
    source::Value,
    scale::Value,
    existing=nothing::Union{Nothing,Value};
    res::IR.Type,
    index,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[source, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("index", index),]
    !isnothing(existing) && push!(operands, existing)

    return IR.create_operation(
        "amdgpu.packed_scaled_trunc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`packed_stoch_round_fp8`

Round the input `source`, adding in `stochiasticParam`, and place it into
the `storeIndex`th element of `res`.

If `existing` is passed in, elements of `res` other than the one at `storeIndex`
are copied from `existing`.

The reason for this odd signature is that AMD GPUs cannot easily work with
sub-registers, and so the conversion intrinsics (which are currently the
only way to work with 8-bit float types) take packed vectors of 4 8-bit
values.
"""
function packed_stoch_round_fp8(
    source::Value,
    stochiasticParam::Value,
    existing=nothing::Union{Nothing,Value};
    res::IR.Type,
    storeIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[source, stochiasticParam]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("storeIndex", storeIndex),]
    !isnothing(existing) && push!(operands, existing)

    return IR.create_operation(
        "amdgpu.packed_stoch_round_fp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`packed_trunc_2xfp8`

Round the inputs `sourceA` and `sourceB` (which is undefined if not
specified) into the low or high word (bottom two or top two) elements
of the returned vector, keeping the other two elements of `existing`
unchanged if present (or undefined if it was not passed in).

The reason for this odd signature is that AMD GPUs cannot easily work with
sub-registers, and so the conversion intrinsics (which are currently the
only way to work with 8-bit float types) take packed vectors of 4 8-bit
values.
"""
function packed_trunc_2xfp8(
    sourceA::Value,
    sourceB=nothing::Union{Nothing,Value};
    existing=nothing::Union{Nothing,Value},
    res::IR.Type,
    wordIndex,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[sourceA,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("wordIndex", wordIndex),]
    !isnothing(sourceB) && push!(operands, sourceB)
    !isnothing(existing) && push!(operands, existing)
    push!(
        attributes,
        operandsegmentsizes([1, Int(!isnothing(sourceB)), Int(!isnothing(existing))]),
    )

    return IR.create_operation(
        "amdgpu.packed_trunc_2xfp8",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`permlane_swap`

High-level wrapper on `rocdl.permlane{16,32}.swap` variants for permutations
on rows of lanes in a subgroup.

Supports arbitrary int/float/vector types, which will be repacked to i32 and
one or more `rocdl.permlane_swap` ops during lowering.
Supported lane permutations:
- Swap the data between odd and even rows of 16 lanes
- Swap the data between the first 32 lanes and the last 32 lanes

# Example
```mlir
%0 = amdgpu.permlane_swap %src 16 : f16
%1 = amdgpu.permlane_swap %src 32 { fetch_inactive = true, bound_ctrl = true } : f16
```

Operands:
* `\$src`: Vector register to permute across lanes of the subgroup.
* `\$row_length`: The length of a row to permute in number of lanes (valid values are 16 and 32).
* `\$fetch_inactive`: Optional. Used to dertermine behavior of a fetch from a disabled lane.
  `fetch_inactive = false`: If the source lane is disabled, use `bound_ctrl` to determine the source value.
  `fetch_inactive = true`: If the source lane is disabled, fetch the source value anyway (ignoring `bound_ctrl`).
* `\$bound_ctrl`: Optional. Used to determine what a thread should do if its source operand is from
  a disabled lane: use the value zero, or disable the write.
  `bound_ctrl = false`: Do not write when source is from a disabled lane
  `bound_ctrl = true`: Use zero as input if source is from a disabled lane

Note: Lowering is only supported on gfx950 and up.
"""
function permlane_swap(
    src::Value;
    result=nothing::Union{Nothing,IR.Type},
    row_length,
    fetch_inactive=nothing,
    bound_ctrl=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("row_length", row_length),]
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(fetch_inactive) &&
        push!(attributes, NamedAttribute("fetch_inactive", fetch_inactive))
    !isnothing(bound_ctrl) && push!(attributes, NamedAttribute("bound_ctrl", bound_ctrl))

    return IR.create_operation(
        "amdgpu.permlane_swap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`raw_buffer_atomic_cmpswap`

The `amdgpu.raw_buffer_atomic_cmpswap` op is a wrapper around the
buffer-based atomic compare-and-swap min available on AMD GPUs.

The index into the buffer is computed as for `memref.store` with the addition
of `indexOffset` (which is used to aid in emitting vectorized code) and,
if present `sgprOffset` (which is added after bounds checks and includes
any non-zero offset on the memref type).

All indexing components are given in terms of the memref\'s element size, not
the byte lengths required by the intrinsic.

Out of bounds atomic operations are ignored in hardware.

See `amdgpu.raw_buffer_load` for a description of how the underlying
instruction is constructed.
"""
function raw_buffer_atomic_cmpswap(
    src::Value,
    cmp::Value,
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    value=nothing::Union{Nothing,IR.Type},
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src, cmp, memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes,
        operandsegmentsizes([1, 1, 1, length(indices), Int(!isnothing(sgprOffset))]),
    )
    !isnothing(value) && push!(op_ty_results, value)
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_atomic_cmpswap",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`raw_buffer_atomic_fadd`

The `amdgpu.raw_buffer_atomic_fadd` op is a wrapper around the
buffer-based atomic floating point addition available on the MI-* series
of AMD GPUs.

The index into the buffer is computed as for `memref.store` with the addition
of `indexOffset` (which is used to aid in emitting vectorized code) and,
if present `sgprOffset` (which is added after bounds checks and includes
any non-zero offset on the memref type).

All indexing components are given in terms of the memref\'s element size, not
the byte lengths required by the intrinsic.

Out of bounds atomic operations are ignored in hardware.

See `amdgpu.raw_buffer_load` for a description of how the underlying
instruction is constructed.
"""
function raw_buffer_atomic_fadd(
    value::Value,
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes,
        operandsegmentsizes([1, 1, length(indices), Int(!isnothing(sgprOffset))]),
    )
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_atomic_fadd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`raw_buffer_atomic_fmax`

The `amdgpu.raw_buffer_atomic_fmax` op is a wrapper around the
buffer-based atomic floating point max available on AMD GPUs (except GFX9).

The index into the buffer is computed as for `memref.store` with the addition
of `indexOffset` (which is used to aid in emitting vectorized code) and,
if present `sgprOffset` (which is added after bounds checks and includes
any non-zero offset on the memref type).

All indexing components are given in terms of the memref\'s element size, not
the byte lengths required by the intrinsic.

Out of bounds atomic operations are ignored in hardware.

See `amdgpu.raw_buffer_load` for a description of how the underlying
instruction is constructed.
"""
function raw_buffer_atomic_fmax(
    value::Value,
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes,
        operandsegmentsizes([1, 1, length(indices), Int(!isnothing(sgprOffset))]),
    )
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_atomic_fmax",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`raw_buffer_atomic_smax`

The `amdgpu.raw_buffer_atomic_smax` op is a wrapper around the
buffer-based atomic signed integer max available on AMD GPUs.

The index into the buffer is computed as for `memref.store` with the addition
of `indexOffset` (which is used to aid in emitting vectorized code) and,
if present `sgprOffset` (which is added after bounds checks and includes
any non-zero offset on the memref type).

All indexing components are given in terms of the memref\'s element size, not
the byte lengths required by the intrinsic.

Out of bounds atomic operations are ignored in hardware.

See `amdgpu.raw_buffer_load` for a description of how the underlying
instruction is constructed.
"""
function raw_buffer_atomic_smax(
    value::Value,
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes,
        operandsegmentsizes([1, 1, length(indices), Int(!isnothing(sgprOffset))]),
    )
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_atomic_smax",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`raw_buffer_atomic_umin`

The `amdgpu.raw_buffer_atomic_umin` op is a wrapper around the
buffer-based atomic signed integer min available on AMD GPUs.

The index into the buffer is computed as for `memref.store` with the addition
of `indexOffset` (which is used to aid in emitting vectorized code) and,
if present `sgprOffset` (which is added after bounds checks and includes
any non-zero offset on the memref type).

All indexing components are given in terms of the memref\'s element size, not
the byte lengths required by the intrinsic.

Out of bounds atomic operations are ignored in hardware.

See `amdgpu.raw_buffer_load` for a description of how the underlying
instruction is constructed.
"""
function raw_buffer_atomic_umin(
    value::Value,
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes,
        operandsegmentsizes([1, 1, length(indices), Int(!isnothing(sgprOffset))]),
    )
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_atomic_umin",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`raw_buffer_load`

The `amdgpu.raw_buffer_load` op is a wrapper around the buffer load intrinsics
available on AMD GPUs, including extensions in newer GPUs.

The index into the buffer is computed as for `memref.load` with the additon
of `indexOffset` and `sgprOffset` (which **may or may not** be considered
in bounds checks and includes any offset present on the memref type if it\'s
non-zero).

All indices and offsets are in units of the memref\'s data type and are
converted to bytes during lowering.

When a load is out of bounds, the instruction returns zero.
Partially-out of bounds have chipset-dependent behavior: whether reading
2 elements starting at index 7 of a `memref<8xf32>` returns the last element
in the first vector component depends on the architecture.

The memref struct is converted into a buffer resource (a V#) and the arguments
are translated to intrinsic arguments as follows:
- The base address of the buffer is the base address of the memref
- The stride is 0 to enable raw mode
- The number of records is the size of the memref, in bytes
  In the case of dynamically-shaped memrefs, this is computed at runtime
  as max_d (size(d) * stride(d)) * sizeof(elementType(memref))
- The offset enable bit is 1, the index enable bit is 0.
- The thread ID addition bit is off
- If `boundsCheck` is false and the target chipset is RDNA, OOB_SELECT is set
  to 2 to disable bounds checks, otherwise it is 3
- The cache coherency bits are off
"""
function raw_buffer_load(
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    value::IR.Type,
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[value,]
    operands = Value[memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes, operandsegmentsizes([1, length(indices), Int(!isnothing(sgprOffset))])
    )
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`raw_buffer_store`

The `amdgpu.raw_buffer_store` op is a wrapper around the buffer store
intrinsics available on AMD GPUs, including extensions in newer GPUs.

The store index is computed as in `memref.store` with the addition of
`indexOffset` (which is included for uniformity with atomics and may be useful
when writing vectorized code) and `sgprOffset` (which is added after bounds
checks and implicitly includes the offset of the memref type if non-zero).
All index components are in terms of the elements of the memref, not bytes,
and are scaled up appropriately.

Out of bounds stores are ignored in hardware.
Wthether a vector write that includes some in-bounds and soeme out-of-bounds
components is partically completed is chipset-dependent.

See `amdgpu.raw_buffer_load` for a description of how the underlying
instruction is constructed.
"""
function raw_buffer_store(
    value::Value,
    memref::Value,
    indices::Vector{Value},
    sgprOffset=nothing::Union{Nothing,Value};
    boundsCheck=nothing,
    indexOffset=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, memref, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(sgprOffset) && push!(operands, sgprOffset)
    push!(
        attributes,
        operandsegmentsizes([1, 1, length(indices), Int(!isnothing(sgprOffset))]),
    )
    !isnothing(boundsCheck) && push!(attributes, NamedAttribute("boundsCheck", boundsCheck))
    !isnothing(indexOffset) && push!(attributes, NamedAttribute("indexOffset", indexOffset))

    return IR.create_operation(
        "amdgpu.raw_buffer_store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`scaled_ext_packed_matrix`

Extend matrix of microfloats (8 or 16 elements per lane) using a set of scales
that may be stored on other lanes.

The scales applied to the input microfloats are stored in bytes which
come from the `scales` input provided in a *half* of the wave identified
by `firstScaleLane`. The bytes used is selected by `firstScaleByte` and depends
on the type of `source`. The 16 vectors in consecutive lanes starting from
`firstScaleLane` (which we\'ll call the scale vectors) will be used by both
halves of the wave (with lane L reading from L % 16\'th scale vector).

When `source` is either F4E2M1FN, F6E2M3FN, or F6E3M2FN each half of the
wave will use a different byte. The first one being `firstScaleByte` and
the second one being `firstScaleByte` + 1. When the block size is 32,
`firstScaleByte` can be either 0 or 2, selecting halves of the scale vectors.
Lanes 0-15 will read from `firstScaleByte` and lanes 16-31 will read
from `firstScaleByte` + 1.


For example:
```mlir
// Input: 8-element vector of F8E4M3FN, converting to F32
// Lanes 0-15 read from byte 0, lanes 16-31 read from byte 1
%result = amdgpu.scaled_ext_packed_matrix %source scale(%scales)
  blockSize(32) firstScaleLane(0) firstScaleByte(0)
  : vector<8xf8E4M3FN>, vector<4xf8E8M0FNU> -> vector<8xf32>

// Input: 16-element vector of F6E2M3FN, converting to F16
// Lanes 0-15 read from byte 2, lanes 16-31 read from byte 3
%result = amdgpu.scaled_ext_packed_matrix %source scale(%scales)
  blockSize(32) firstScaleLane(16) firstScaleByte(2)
  : vector<16xf6E2M3FN>, vector<4xf8E8M0FNU> -> vector<16xf16>
```

When `source` is either F4E2M1FN, F6E2M3FN, or F6E3M2FN and
the block size is 16, `firstScaleByte` can be 0 or 1.
Lanes 0-15 read from the `firstScaleByte`th element of the scale vectors,
while lanes 16-31 read from `firstScaleByte` + 2.
For example:
```mlir
// Input: 8-element vector of F8E5M2, converting to BF16
// Lanes 0-15 read from byte 0, lanes 16-31 read from byte 2 (0+2)
%result = amdgpu.scaled_ext_packed_matrix %source scale(%scales)
  blockSize(16) firstScaleLane(0) firstScaleByte(0)
  : vector<8xf8E5M2>, vector<4xf8E8M0FNU> -> vector<8xbf16>

// Input: 16-element vector of F6E3M2FN, converting to F32
// Lanes 0-15 read from byte 1, lanes 16-31 read from byte 3 (1+2)
%result = amdgpu.scaled_ext_packed_matrix %source scale(%scales)
  blockSize(16) firstScaleLane(16) firstScaleByte(1)
  : vector<16xf6E3M2FN>, vector<4xf8E8M0FNU> -> vector<16xf32>
```

Note: the layout for the scales generally mirrors how the WMMA
instructions use for matrix scales. These selection operands allows
one to choose portions of the matrix to convert.

When `source` is either F8E4M3FN or F8E5M2 and `blockSize` is 32,
then the same byte will be used by both halves of the wave.
In this case, `firstScaleByte` can be any value from 0 to 3.

When `source` is either F8E4M3FN or F8E5M2 and `blockSize` is 16,
following combinations are allowed:
* `firstScaleLane(0), firstScaleByte(0)`
* `firstScaleLane(16), firstScaleByte(2)`
all other combinations are reserved.

Available on gfx1250+.
"""
function scaled_ext_packed_matrix(
    source::Value,
    scale::Value;
    res::IR.Type,
    blockSize,
    firstScaleLane,
    firstScaleByte,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[source, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("blockSize", blockSize),
        NamedAttribute("firstScaleLane", firstScaleLane),
        NamedAttribute("firstScaleByte", firstScaleByte),
    ]

    return IR.create_operation(
        "amdgpu.scaled_ext_packed_matrix",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`scaled_ext_packed`

Extend and scale two packed floats in `source[index]` to two floats and
return them.

This rather unusual signature arises from the fact that AMD GPUs cannot
easily work with sub 32-bit quantities, so the compiler intrinsics for
extending 8-bit floats (which are, currently, the only way to work with
this operation) take packed vectors of 2 such floats.

If the passed-in vector has fewer than two elements, or the input is scalar,
the remaining values in the <2 x i8> will be filled with
undefined values as needed.
"""
function scaled_ext_packed(
    source::Value, scale::Value; res::IR.Type, index, location=Location()
)
    op_ty_results = IR.Type[res,]
    operands = Value[source, scale]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("index", index),]

    return IR.create_operation(
        "amdgpu.scaled_ext_packed",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`scaled_mfma`

The `amdgpu.scaled_mfma` op is an MLIR wrapper around intrinsics
for various scaled versions of `mfma` instructions in the CDNA architecture, which
perform multiple outer products in order to allow fast matrix multiplication.

The wrapper will select an appropriate `mfma` instruction, if one is available,
based on the provided `m`, `k`, `n`, and `nBlks` attributes, along with the
types of the source and destination arguments.

Note, this wrapper allows specifying `vector<4Kxi8>` arguments to MFMA
intrinsics that take an integer type of width `4K`. For example,
one can provide a `vector<4xi8>` as an argument to an MFMA instruction that
logically takes 4 i8s but whose intrinsics are specified to take an i32.
In these cases, the bytes in the vector will be concatenated in little-endian
order (that is, v[0] will go to arg[7:0], v[1] to arg[15:8] and so on).

This wrapper takes inspiration from `amdgpu.mfma`, but has some key differences:
- `amdgpu.scaled_mfma` operates on fp4 (f4E2M1FN), fp6 (f6E2M3FN and f6E3M2FN) and
  fp8 (f8E4M3FN and f8E5M2) types using either M=N=16, K=128 or M=N=32, K=64 as
  their tile size.
- `amdgpu.scaled_mfma` does not support broadcasting. So, `cbsz`, `abid`, and `blgp`
  are omitted from this wrapper.
- The `negateA`, `negateB`, and `negateC` flags in `amdgpu.mfma` are only supported
  for double-precision operations on gfx94x and so are not included here.

# Example
```mlir
  %0 = amdgpu.scaled_mfma 32x32x64 (%arg0[0] * %arg1) * (%arg0[1] * %arg1) + %arg2
    : vector<4xf8E8M0FNU>, vector<32xf6E2M3FN>, f8E8M0FNU, vector<32xf6E2M3FN>, vector<16xf32>
```
"""
function scaled_mfma(
    sourceA::Value,
    sourceB::Value,
    destC::Value,
    scalesA::Value,
    scalesB::Value;
    destD=nothing::Union{Nothing,IR.Type},
    m,
    n,
    k,
    scalesIdxA,
    scalesIdxB,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[sourceA, sourceB, destC, scalesA, scalesB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m),
        NamedAttribute("n", n),
        NamedAttribute("k", k),
        NamedAttribute("scalesIdxA", scalesIdxA),
        NamedAttribute("scalesIdxB", scalesIdxB),
    ]
    !isnothing(destD) && push!(op_ty_results, destD)

    return IR.create_operation(
        "amdgpu.scaled_mfma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`scaled_wmma`

The `amdgpu.scaled_wmma` op is an MLIR wrapper around intrinsics for scaled
`wmma` instructions. These instructions perform matrix multiplication with
per-block scaling of inputs, supporting fp4, fp6, and fp8 data formats.

The scale instructions support a block size of 16 or 32 and two tile sizes:
- 16x16x128 with mixed f8/f6/f4 formats (output: vector<8xf32>)
- 32x16x128 with f4 format only (output: vector<16xf32>)

Scale parameters (`scaleA`, `scaleB`) are small vectors of f8 scale values
(either f8E8M0FNU, or f8E4M3FN) that are packed into i32/i64 values during
lowering. Each lane can operate on 4 bytes (4 scale values), and the
number of scales required for each matrix is determined by:
  num_scales_A = (M × K) / block_size
  num_scales_B = (N × K) / block_size

The index attributes (`a_first_scale_lane`, `b_first_scale_lane`) select
which lane to start reading scale values from (0 or 16):
- For block size 32, 32 lanes across a single wave are used for the scale
values. If the number of scales (num_scales_A or num_scales_B) can fit
into half of the available lanes
(i.e., num_scales / scales_per_lane == 16 (num_lanes)),
then then first_scale_lane can be either 0 or 16. If all lanes are required
for storing the scale values (num_scales / scales_per_lane == 32 (num_lanes)),
then the first_scale_lane must be 0.
- For block size 16, the same rules apply as above except that there are 64
lanes across two waves that are used for the scale values. When
num_scales / scales_per_lane == 32 (num lanes), then 16 lanes from each wave are used.
first_scale_lane of 0 or 16 will decide which lanes are used for this. When
num_scales / scales_per_lane == 64 (num_lanes), then first_scale_lane must
be set to 0.

# Example
```mlir
  // 16x16x128: fp8 inputs
  %0 = amdgpu.scaled_wmma 16x16x128 (%scaleVecA * %matA) * (%scaleVecB * %matB) + %matC
    {a_first_scale_lane = 0 : i32, b_first_scale_lane = 0 : i32}
    : vector<4xf8E8M0FNU>, vector<64xf8E4M3FN>,
    vector<4xf8E8M0FNU>, vector<64xf8E4M3FN>, vector<8xf32>

  // 32x16x128: fp4 inputs with different scale lanes
  %1 = amdgpu.scaled_wmma 32x16x128 (%scaleVecD * %matD) * (%scaleVecE * %matE) + %matF
    {a_first_scale_lane = 0 : i32, b_first_scale_lane = 16 : i32}
    : vector<8xf8E4M3FN>, vector<128xf4E2M1FN>,
    vector<8xf8E4M3FN>, vector<64xf4E2M1FN>, vector<16xf32>
```
"""
function scaled_wmma(
    sourceA::Value,
    sourceB::Value,
    destC::Value,
    scaleA::Value,
    scaleB::Value;
    destD=nothing::Union{Nothing,IR.Type},
    m,
    n,
    k,
    a_first_scale_lane,
    b_first_scale_lane,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[sourceA, sourceB, destC, scaleA, scaleB]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m),
        NamedAttribute("n", n),
        NamedAttribute("k", k),
        NamedAttribute("a_first_scale_lane", a_first_scale_lane),
        NamedAttribute("b_first_scale_lane", b_first_scale_lane),
    ]
    !isnothing(destD) && push!(op_ty_results, destD)

    return IR.create_operation(
        "amdgpu.scaled_wmma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`sched_barrier`

`amdgpu.sched_barrier` serves as a barrier that could be
configured to restrict movements of instructions through it as
defined by sched_barrier_opts.
"""
function sched_barrier(; opts, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("opts", opts),]

    return IR.create_operation(
        "amdgpu.sched_barrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sparse_mfma`

The `amdgpu.sparse_mfma` op is an MLIR wrapper around intrinsics for various
`smfmac` instructions in the AMDGPU architecture, which perform matrix
multiply-accumulate operations using 2:4 structured sparsity on matrix A
with dense matrices B, C, and D.

On gfx942, smfmac intrinsics support:
  - M=N=16, K=32 and M=N=32, K=16 for f16 and bf16 sources
  - M=N=16, K=64 and M=N=32, K=32 for i8 and fp8 sources

On gfx950, smfmac intrinsics additionally support:
  - M=N=16, K=64 and M=N=32, K=32 for f16 and bf16 sources
  - M=N=16, K=128 and M=N=32, K=64 for i8 and fp8 sources

The `sparseIdx` parameter contains packed indices identifying the positions
of non-zero elements in the 2:4 sparse matrix A. For 16-bit source data,
use `vector<4xi8>` (four 8-bit indices). For 8-bit source data, use
`vector<2xi16>` (two 16-bit indices).

The `cbsz` and `abid` parameters are repurposed to select the index set.
If `cbsz == 0`, then `abid[1:0]` selects which index set to use.
If `cbsz != 0`, then the very first is selected.

# Example
```mlir
  %0 = amdgpu.sparse_mfma 16x16x32 %matA * %matB + %matC sparse(%idx : vector<4xi8>)
    : vector<4xf16>, vector<8xf16>, vector<4xf32>

  %1 = amdgpu.sparse_mfma 16x16x64 %matA * %matB + %matC sparse(%idx : vector<2xi16>)
    : vector<8xi8>, vector<16xi8>, vector<4xi32>

  %2 = amdgpu.sparse_mfma 16x16x64 %matA * %matB + %matC sparse(%idx : vector<2xi16>)
    { cbsz = 0 : i32, abid = 1 : i32 }
    : vector<8xf8E4M3FNUZ>, vector<16xf8E4M3FNUZ>, vector<4xf32>
```
"""
function sparse_mfma(
    sourceA::Value,
    sourceB::Value,
    destC::Value,
    sparseIdx::Value;
    destD=nothing::Union{Nothing,IR.Type},
    m,
    n,
    k,
    cbsz=nothing,
    abid=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[sourceA, sourceB, destC, sparseIdx]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m), NamedAttribute("n", n), NamedAttribute("k", k)
    ]
    !isnothing(destD) && push!(op_ty_results, destD)
    !isnothing(cbsz) && push!(attributes, NamedAttribute("cbsz", cbsz))
    !isnothing(abid) && push!(attributes, NamedAttribute("abid", abid))

    return IR.create_operation(
        "amdgpu.sparse_mfma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`swizzle_bitmode`

High-level wrapper on bitmode `rocdl.ds_swizzle` op, masks are represented
as separate fields so user won\'t need to do manual bitpacking.

Supports arbitrary int/float/vector types, which will be repacked to i32 and
one or more `rocdl.ds_swizzle` ops during lowering.
"""
function swizzle_bitmode(
    src::Value;
    result=nothing::Union{Nothing,IR.Type},
    and_mask,
    or_mask,
    xor_mask,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("and_mask", and_mask),
        NamedAttribute("or_mask", or_mask),
        NamedAttribute("xor_mask", xor_mask),
    ]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "amdgpu.swizzle_bitmode",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end

"""
`tensor_load_to_lds`

Load tensors of up to five dimensions from global memory to LDS.

This operation was introduced in gfx1250.
"""
function tensor_load_to_lds(desc::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[desc,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "amdgpu.tensor_load_to_lds",
        location;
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

Store tensors of up to five dimensions from LDS to global memory.

This operation was introduced in gfx1250.
"""
function tensor_store_from_lds(desc::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[desc,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "amdgpu.tensor_store_from_lds",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`transpose_load`

The `amdgpu.transpose_load` op is a wrapper around the `ds_read_tr` instructions.
The transpose load op represents a subgroup load from LDS memory,
where the subgroup of threads collectively reads a matrix from the source
memref, with each thread reading a vector of the matrix, and gets a transposed matrix
in as the result. That is, each thread reads a vector of the col-major matrix at different
indices, and the thread\'s read result is a vector of the corresponding row of the transposed
matrix.

This op is a direct wrapper around the ROCDL `ds_read_tr` family intrinsics. Please refer
to the CDNA4 ISA documentation for more details about its exact semantics.

Format example:
```
%0 = amdgpu.transpose_load %src[%srcIndices] : memref<128x256xf16> -> vector<4xf16>
```
Operands:
* `\$src`: LDS memref to read from.
* `\$srcIndices`: indices into `\$src` to read from for this thread.
* `\$result`: target register this transpose load instruction will write to.

Note: Lowering is only supported on gfx950 and up.
"""
function transpose_load(
    src::Value, srcIndices::Vector{Value}; result::IR.Type, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[src, srcIndices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "amdgpu.transpose_load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wmma`

The `amdgpu.wmma` op is an MLIR wrapper around intrinsics for various `wmma`
instructions in the AMDGPU architecture, which perform matrix multiplication.

On gfx11/RDNA3, wmma intrinsics have M=N=K=16 dimensions.

On gfx12/RDNA4, wmma intrinsics have M=N=16 dimensions and support K=16 for
all element types, and K=32 for i4 sources.

On gfx1250, wmma intrinsics have M=N=16 and K dimensions of 4, 32, 64, or 128,
depending on the element types.

On gfx11/RDNA3, emitting f16->f16 (or bf16->bf16) wmma the output is a 16xf16
(or 16xbf16) vector containing only 8 valid values:
  - If `subwordOffset` is 0, then the output is stored at indices 0, 2, 4, ..., 14.
  - If `subwordOffset` is 1, then the output is stored at indices 1, 3, 5, ..., 15.
On gfx12/RDNA4 and gfx1250, the result is instead returned as vector where all
the values are valid and the `subwordOffset` must be `0`, as it cannot be used.

`unsignedA` and `unsignedB` flag that the `int8` LLVM inputs are unsigned.

The `clamp` flag is used to saturate the output of type T to `numeric_limits<T>::max()`
in case of overflow.

# Example
```mlir
  %0 = amdgpu.wmma 16x16x16 %matA * %matB + %matC : vector<8xf16>, vector<8xf16>, vector<8xf16>

  %1 = amdgpu.wmma 16x16x64 %matD * %matE + %matF : vector<32xi8>, vector<8xf32>, vector<8xf32>

  %2 = amdgpu.wmma 16x16x128 %matG * %matH + %matI : vector<64xf4E2M1FN>, vector<64xf4E2M1FN>, vector<8xf32>

  %3 = amdgpu.wmma 16x16x4 %matJ * %matK + %matL : vector<2xf32>, vector<2xf32>, vector<8xf32>
```
"""
function wmma(
    sourceA::Value,
    sourceB::Value,
    destC::Value;
    destD=nothing::Union{Nothing,IR.Type},
    m,
    n,
    k,
    subwordOffset=nothing,
    unsignedA=nothing,
    unsignedB=nothing,
    clamp=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[sourceA, sourceB, destC]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("m", m), NamedAttribute("n", n), NamedAttribute("k", k)
    ]
    !isnothing(destD) && push!(op_ty_results, destD)
    !isnothing(subwordOffset) &&
        push!(attributes, NamedAttribute("subwordOffset", subwordOffset))
    !isnothing(unsignedA) && push!(attributes, NamedAttribute("unsignedA", unsignedA))
    !isnothing(unsignedB) && push!(attributes, NamedAttribute("unsignedB", unsignedB))
    !isnothing(clamp) && push!(attributes, NamedAttribute("clamp", clamp))

    return IR.create_operation(
        "amdgpu.wmma",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=(length(op_ty_results) == 0 ? nothing : op_ty_results),
        result_inference=(length(op_ty_results) == 0 ? true : false),
    )
end
end # amdgpu
