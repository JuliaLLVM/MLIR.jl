module xegpu

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`alloc_nbarrier`
AllocNbarrier is to create a set of named barriers as
  specified by `nbarrier_num`. Named barriers are workgroup level resources,
    and are shared by all threads in the workgroup. For example, there are
    up to 32 barriers (range 0-31) for each XeCore on PVC. A typical use case
    is that a workgroup is partitioned into N subgroups of threads (N <= 32),
    and each subgroup coordinating their work with a separate barrier with id
    range from 0 to N respectively.
"""
function alloc_nbarrier(; nbarrier_num, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("nbarrier_num", nbarrier_num),]

    return IR.create_operation(
        "xegpu.alloc_nbarrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`atomic_rmw`

The `xegpu.atomic_rmw` operation provides a way to perform a read-modify-write
operation on the region described by the `TensorDesc` free from data races. The
`kind` enumeration specifies the modification to be performed, The `mask` operand
has the same shape with `TensorDesc`, and is used to enable or disable specific
data points of the `TensorDesc`. The `value` operand represents the new value to
be applied during the modification.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:
- `kind`: An attribute that specifies the atomic operation to be performed
  (e.g., add, min, max, exchange, etc.).

- `tensorDesc`: A `TensorDesc` describing the memory region on which the atomic
  read-modify-write is performed.

- `mask`: A predicate mask with the same shape as `tensorDesc`. Only elements
  with a true (non-zero) mask value participate in the atomic operation;
  masked-out elements are not modified.

- `value`: The input values used by the atomic operation. It must have the same
  shape and element type as `tensorDesc` and `result`.

- `layout`: [optional] An attribute that identifies the operation as an anchor,
  enabling users to assign a layout that governs distribution at the subgroup
  and/or lane level. Only valid at workgroup and subgroup levels.
"""
function atomic_rmw(
    tensorDesc::Value,
    mask::Value,
    value::Value;
    result::IR.Type,
    kind,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[tensorDesc, mask, value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("kind", kind),]
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.atomic_rmw",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`convert_layout`

`convert_layout` redistribute data across subgroups and/or lanes from the `input_layout` to
the `target_layout`. Both `input_layout` and `target_layout` must correspond to the same programming
scope, such as workgroup level (wg) or subgroup level (sg) code. This operation is not valid once
the IR is lowered to WI level because that is the end result of all distributions.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:
- `source`: The input vector whose data is to be redistributed. The source and
result types must match.
- `input_layout`: The layout attribute describing the current distribution of `source`
across subgroups and/or lanes.
- `target_layout`: The layout attribute describing the desired distribution of the result
across subgroups and/or lanes.

Example (Subgroup level):
  ```mlir
    %coop_a = xegpu.convert_layout %a <{
          input_layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 128]>,
          target_layout = #xegpu.layout<sg_layout = [8, 8], sg_data = [16, 16]>}>
      : vector<128x128xf16>
  ```
"""
function convert_layout(
    source::Value; result::IR.Type, input_layout, target_layout, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("input_layout", input_layout),
        NamedAttribute("target_layout", target_layout),
    ]

    return IR.create_operation(
        "xegpu.convert_layout",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`create_mem_desc`

Creates a memory descriptor from a shared local memory (SLM) buffer, and xegpu
specific memory layout. The resulting memory descriptor has to have the same size
as the underlying shared local memory.

Arguments:
 - `source` : 1D or 2D statically shaped memref, representing the raw SLM buffer. The provided memref must be contiguous.

Results:
 - `mem_desc` : the memory descriptor (1D or higher).

Example (1D):
```mlir
  %mdesc = xegpu.create_mem_desc %mref
    : memref<128xi8, 3> -> !xegpu.mem_desc<64xf16>
```

Example (2D with layout):
```mlir
  %mdesc = xegpu.create_mem_desc %mref
    : memref<4096xi8, 3>
      -> !xegpu.mem_desc<32x64xf16, #xegpu.mem_layout<stride = [1, 32], block = [16, 16]>>
```
"""
function create_mem_desc(source::Value; mem_desc::IR.Type, location=Location())
    op_ty_results = IR.Type[mem_desc,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "xegpu.create_mem_desc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`create_nd_tdesc`

The \"create_nd_tdesc\" operation creates a TensorDescType which represents
a sub-view of a 1D/2D memory region inside the one or two innermost dimensions
of the source. (It can be extended to support n-D memory region if needed in
future). Elements in the subview continuous in each dimension. It encodes the
following important information for supporting Intel hardware features:

Arguments:
- `source`: an object representing (starting address/pointer of) a memory region.
   It can be either a memref object, or simply a pointer represented by uint64_t type.
   For the case of dynamic memrefs or pointer, the shape and layout information of the
   memory region should be explicitly passed via `shape` and `strides` parameters.

- `shape`: the shape information of the memory region pointed by the \"source\". It is
     typically encoded via the MemRefType of the source, e.g., memref<4096x4096xf16>.
    But if \"source\" is simply a pointer represented as uint64_t type, or a memref
    type without shape information e.g., memref<?x?xf16>, the shape information has
    to be explicitly passed via the \"shape\" and \"const_shape\" arguments.

- `strides`: the strides of the memory region pointed by the \"source\". Similar to shape,
    it is typically encoded via the MemRefType of the source too. But if \"source\" is
    simply a pointer represented as uint64_t type, or a memref type without shape
    information e.g., memref<?x?xf16>, the strides information has to be explicitly
    passed via the \"strides\" and \"const_strides\" argument.

Results:
- `res`: nd tensor descriptor

Example 1 (suppose the tensor shape inferred by the compiler is 8x16):
```mlir
%0 = memref.alloc() : memref<1024x1024xf32>
%1 = xegpu.create_nd_tdesc %0 : memref<1024x1024xf32> -> TensorDesc<8x16xf32>
```

Example 2 (suppose the tensor shape inferred by the compiler is 8x16):
```mlir
%0 = memref.alloc(%h, %w) : memref<?x?xf32>
%c1 = arith.constant 1 : index
%1 = xegpu.create_nd_tdesc %0, shape:[%h, %w], strides:[%w, %c1]: memref<?x?xf32> -> TensorDesc<8x16xf32>
```

Example 3 (suppose the tensor shape inferred by the compiler is 8x16):
```mlir
%0 = ... : ui64
%c1 = arith.constant 1 : index
%1 = xegpu.create_nd_tdesc %0, shape:[%h, %w], strides:[%w, %c1]: ui64 -> TensorDesc<8x16xf32>
```
"""
function create_nd_tdesc(
    source::Value,
    shape::Vector{Value},
    strides::Vector{Value};
    TensorDesc::IR.Type,
    const_shape=nothing,
    const_strides=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[TensorDesc,]
    operands = Value[source, shape..., strides...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(attributes, operandsegmentsizes([1, length(shape), length(strides)]))
    !isnothing(const_shape) && push!(attributes, NamedAttribute("const_shape", const_shape))
    !isnothing(const_strides) &&
        push!(attributes, NamedAttribute("const_strides", const_strides))

    return IR.create_operation(
        "xegpu.create_nd_tdesc",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dpas_mx`
DPAS MX performs matrix multiplication on matrix A and Matrix B
    of low precision data type. A is of size`mxk`
    size, B is of size `kxn`, and accumulate on matrix C of size `mxn` to the same size
    matrix.

    The operands can be 2D, 3D, or 4D vectors. When the vectors have more than 2
    dimensions, the leading dimensions are treated as **batch dimensions** that
    must match across all operands (a, b, acc, result, scale_a, scale_b). The batch
    dimensions represent independent matrix multiplications that are executed in
    parallel. For example:
    - 2D: `A: vector<8x32xf8E5M2>`, `B: vector<32x16xf8E5M2>` -> `C: vector<8x16xbf16>`
    - 3D: `A: vector<4x8x32xf8E5M2>`, `B: vector<4x32x16xf8E5M2>` -> `C: vector<4x8x16xbf16>`
      (4 independent 8x16 scaled matrix multiplications)
    - 4D: `A: vector<2x4x8x32xf8E5M2>`, `B: vector<2x4x32x16xf8E5M2>` -> `C: vector<2x4x8x16xbf16>`
      (2x4=8 independent 8x16 scaled matrix multiplications)

    The last 2 dimensions are always the core matrix multiplication dimensions
    (M, K for a; K, N for b; M, N for result). The scale vectors also follow the
    same batch dimension structure.

    In lane level code, each lane from a subgroup holds a data fragment for A, B, Acc and the result,
    which are represented as 1D vectors.

    This operation serves as an anchor through which users assign a layout attribute
    to govern computation distribution.

    Arguments:

    - `a`: A vector value representing the left-hand-side matrix tile (A) participating in the
      matrix multiply. Can be 1D, 2D, 3D, or 4D where leading dimensions are batch dimensions.

    - `b`: A vector value representing the right-hand-side matrix tile (B). Can be 1D, 2D, 3D, or 4D
      where leading dimensions are batch dimensions.

    - `acc`: A vector value representing the accumulator matrix tile (C). The
      result is computed as `a * b + acc`. Must have the same batch dimensions as a and b.

    - `scale_a`: A floating point vector/scalar value used to scale `a` for
      matrix multiplication. When a vector, must have matching batch dimensions.

    - `scale_b`: A floating point vector/scalar value used to scale `b` for
      matrix multiplication. When a vector, must have matching batch dimensions.

    - `layout_a`, `layout_b`, `layout_cd`: [optional] Attributes that identify this
      operation as anchor for operands A, B, and the accumulator/result, enabling users to assign layouts
      that govern distribution at the subgroup and/or lane level. Only valid at workgroup and subgroup
      level.
"""
function dpas_mx(
    a::Value,
    b::Value,
    acc=nothing::Union{Nothing,Value};
    scale_a=nothing::Union{Nothing,Value},
    scale_b=nothing::Union{Nothing,Value},
    result::IR.Type,
    layout_a=nothing,
    layout_b=nothing,
    layout_cd=nothing,
    layout_a_scale=nothing,
    layout_b_scale=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[a, b]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(acc) && push!(operands, acc)
    !isnothing(scale_a) && push!(operands, scale_a)
    !isnothing(scale_b) && push!(operands, scale_b)
    push!(
        attributes,
        operandsegmentsizes([
            1, 1, Int(!isnothing(acc)), Int(!isnothing(scale_a)), Int(!isnothing(scale_b))
        ]),
    )
    !isnothing(layout_a) && push!(attributes, NamedAttribute("layout_a", layout_a))
    !isnothing(layout_b) && push!(attributes, NamedAttribute("layout_b", layout_b))
    !isnothing(layout_cd) && push!(attributes, NamedAttribute("layout_cd", layout_cd))
    !isnothing(layout_a_scale) &&
        push!(attributes, NamedAttribute("layout_a_scale", layout_a_scale))
    !isnothing(layout_b_scale) &&
        push!(attributes, NamedAttribute("layout_b_scale", layout_b_scale))

    return IR.create_operation(
        "xegpu.dpas_mx",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dpas`
DPAS performs matrix multiplication on matrix A of `mxk`
    size, B of `kxn` size, and accumulate on matrix C of `mxn` to the same size
    matrix.

    The operands can be 2D, 3D, or 4D vectors. When the vectors have more than 2
    dimensions, the leading dimensions are treated as **batch dimensions** that
    must match across all operands (lhs, rhs, acc, and result). The batch
    dimensions represent independent matrix multiplications that are executed in
    parallel. For example:
    - 2D: `A: vector<8x16xf16>`, `B: vector<16x16xf16>` -> `C: vector<8x16xf32>`
    - 3D: `A: vector<4x8x16xf16>`, `B: vector<4x16x16xf16>` -> `C: vector<4x8x16xf32>`
      (4 independent 8x16 matrix multiplications)
    - 4D: `A: vector<2x4x8x16xf16>`, `B: vector<2x4x16x16xf16>` -> `C: vector<2x4x8x16xf32>`
      (2x4=8 independent 8x16 matrix multiplications)

    The last 2 dimensions are always the core matrix multiplication dimensions
    (M, K for lhs; K, N for rhs; M, N for result).

    In lane level code, each lane from a subgroup holds a data fragment for A, B, C and the result,
    which are represented as 1D vectors. Please refer to [OpenCL Intel extentions]
    (https://registry.khronos.org/OpenCL/extensions/intel/cl_intel_subgroup_matrix_multiply_accumulate.html)
    for more details about the fragment distribution.

    This operation serves as an anchor through which users assign a layout attribute
    to govern computation distribution.

    Arguments:

    - `lhs`: A vector value representing the left-hand-side matrix tile (A) participating in the
      matrix multiply. Can be 1D, 2D, 3D, or 4D where leading dimensions are batch dimensions.

    - `rhs`: A vector value representing the right-hand-side matrix tile (B). Can be 1D, 2D, 3D, or 4D
      where leading dimensions are batch dimensions.

    - `acc`: [optional] A vector value representing the accumulator matrix tile (C). When present, the
      result is computed as `lhs * rhs + acc`; otherwise, the accumulator is implicitly assumed to be zero.
      Must have the same batch dimensions as lhs and rhs.

    - `layout_a`, `layout_b`, `layout_cd`: [optional] Attributes that identify this
      operation as anchor for operands A, B, and the accumulator/result, enabling users to assign layouts
      that govern distribution at the subgroup and/or lane level. Only valid at workgroup and subgroup
      level.

    Example 1 (Workgroup level, 2D):

    ```mlir
      %d = xegpu.dpas %a, %b, %c <{
          layout_a = #xegpu.layout<sg_layout = [4, 8], sg_data = [16, 128]>,
          layout_b = #xegpu.layout<sg_layout = [4, 8], sg_data = [128, 16]>,
          layout_cd = #xegpu.layout<sg_layout = [4, 8], sg_data = [16, 16]>}
          : vector<64x128xf16>, vector<128x128xf16>, vector<64x128xf32> -> vector<64x128xf32>
    ```

    Example 2 (Lane level, 1D):

    ```mlir
      %d = xegpu.dpas %a, %b, %c
            :  vector<8xf16>, vector<16xf16>, vector<8xf32> -> vector<8xf32>
    ```

    Example 3 (Workgroup level, 3D with batch):

    ```mlir
      // 4 independent 8x16 matrix multiplications
      %d = xegpu.dpas %a, %b, %c
          : vector<4x8x16xf16>, vector<4x16x16xf16>, vector<4x8x16xf32> -> vector<4x8x16xf32>
    ```
"""
function dpas(
    lhs::Value,
    rhs::Value,
    acc=nothing::Union{Nothing,Value};
    result::IR.Type,
    layout_a=nothing,
    layout_b=nothing,
    layout_cd=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(acc) && push!(operands, acc)
    !isnothing(layout_a) && push!(attributes, NamedAttribute("layout_a", layout_a))
    !isnothing(layout_b) && push!(attributes, NamedAttribute("layout_b", layout_b))
    !isnothing(layout_cd) && push!(attributes, NamedAttribute("layout_cd", layout_cd))

    return IR.create_operation(
        "xegpu.dpas",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`fence`
It synchronizes the memory access between
    write and following read or write.
    1. `Memory_kind` describes the memory kind. \"global\" means the global memory,
        \"slm\" means the share local memory.
    2. `Fence_scope` describes the scope of fence. \"Workgroup\" means that the scope would be
        within each workgroup. \"GPU\" means the scope would be across workgroups within the GPU.
"""
function fence(; memory_kind, fence_scope, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("memory_kind", memory_kind),
        NamedAttribute("fence_scope", fence_scope),
    ]

    return IR.create_operation(
        "xegpu.fence",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`init_nbarrier`
InitNbarrierOp assigns the named barrier with the specified
      barrier ID (0~31) to the current thread. Multiple threads may bind to the
      same named barrier, and the `participant_thread_num` specifies the total
      number of threads associated with the nbarrier. It returns an object of
      NbarrierType representing the barrier
"""
function init_nbarrier(
    nbarrier_id::Value, participant_thread_num::Value; result::IR.Type, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[nbarrier_id, participant_thread_num]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "xegpu.init_nbarrier",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`load`
 It (aka. load) load data per each lane. The output
   describes the data being loaded at the subgroup level, so its size is
   consistent with the number of lanes in a subgroup. When the chunk size
   is larger than 2, the output vector is a 2D vector, with dim-0 correspoding
   to lanes, and dim-1 corresponding to the chunk size loaded by each lane.
   The mask operand masks out memory access so that it is safe to pass out-of-boundary
   addresses/offsets as long as they are masked. Each mask element applies to one lane.

   In lane level, the result is a 1D vector that represents the data to be loaded by
   each lane. If size is not 1, size should be equal to the chunk size.

   This operation serves as an anchor through which users assign a layout attribute
   to govern computation distribution.

   Arguments:

   - `source`: represents the memory region to be loaded from, which can be either a
       1D memref or pointer (ui64, ui32, i64 or i32).

   - `offsets`: represents offsets from source.
       offsets is a vector of `index` type and vector length is either the subgroup size
       or 1 at lane level. scalar offset is also valid for lane level.

   - `mask`: is a vector of `i1` type, which is used to mask out the memory access.
       mask is a vector of size equal to the subgroup size, or 1 at lane level.
       scalar mask is also valid for lane level.

   - `chunk_size`: [optional] represents contiguous number of elements to load from per work item.

   - `l1_hint`, `l2_hint`, `l3_hint`: [optional] cache hints for each level of cache.

   - `layout`: [optional] Describes the expected layout of the `tensor_desc` operand or the result
     of load. Only valid at workgroup and subgroup levels.

   Results:
   - `res`: represents loaded data

 Example 1 (Subgroup level):
 A variant accepts memref as base pointer or the source operand
 could be a raw pointer (ui64, ui32, i64, i32).
 ```mlir
   %a = memref.alloc() : memref<1024xf32>
   %offsets = vector.step : vector<16xindex>
   %mask = vector.constant_mask [16]: vector<16xi1>
   %val = xegpu.load %a[%offsets], %mask {l1_hint = #xegpu.cache_hint<cached>,
                          l2_hint = #xegpu.cache_hint<cached>,
                          l3_hint = #xegpu.cache_hint<cached>,
                          layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}
     : memref<1024xf32>, vector<16xi1>, vector<16xindex> -> vector<16xf32>
 ```

 Example 2 (lane level):
 lane level only accepts the offsets variant. chunk_size can be inferred from result
 type. In this example, chunk_size is 8.
 ```mlir
   %2 = xegpu.load %1[%2], %0 <{l1_hint = #xegpu.cache_hint<cached>,
                            l2_hint = #xegpu.cache_hint<uncached>,
                            l3_hint = #xegpu.cache_hint<uncached>}>
         : memref<128xf32>, vector<1xindex>, vector<1xi1> -> vector<8xf32>
 ```
"""
function load(
    source::Value,
    offsets::Value,
    mask::Value;
    value::IR.Type,
    chunk_size=nothing,
    l1_hint=nothing,
    l2_hint=nothing,
    l3_hint=nothing,
    layout=nothing,
    contiguity=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[value,]
    operands = Value[source, offsets, mask]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(chunk_size) && push!(attributes, NamedAttribute("chunk_size", chunk_size))
    !isnothing(l1_hint) && push!(attributes, NamedAttribute("l1_hint", l1_hint))
    !isnothing(l2_hint) && push!(attributes, NamedAttribute("l2_hint", l2_hint))
    !isnothing(l3_hint) && push!(attributes, NamedAttribute("l3_hint", l3_hint))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))
    !isnothing(contiguity) && push!(attributes, NamedAttribute("contiguity", contiguity))

    return IR.create_operation(
        "xegpu.load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`load_matrix`

This operation loads a block of data from shared local memory (SLM) as specified
by the provided `mem_desc`. Memory descriptors of any rank (1D or higher) are supported.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:
 - `mem_desc`: the memory descriptor identifying the SLM region.
 - `offsets`: the coordinates within the memory descriptor to read from.
 - `subgroup_block_io`: [optional] An attribute indicating that the operation can be lowered
    to a subgroup block load. When this attribute is present, the offsets are subgroup-uniform
    across all lanes. Only used on subgroup and lane level.
 - `layout`: [optional] Describes the expected layout of the `mem_desc` operand as well as
  the result of load (they are identical).
    Only valid at workgroup and subgroup levels.

Results:
 - `res`: the elements loaded from SLM.

Example (1D):
```mlir
    %1 = xegpu.load_matrix %0[%c0] : !xegpu.mem_desc<64xf16>, index -> vector<16xf16>
```

Example (Workgroup level, 2D):
```mlir
    %c0 = arith.constant 0 : index
    %1 = xegpu.load_matrix %0[%c0, %c0] <{
            layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 16]> }>
      : !xegpu.mem_desc<128x128xf16, #xegpu.mem_layout<stride = [1, 128], block = [16, 16]>>
      , index, index -> vector<128x128xf16>
```
"""
function load_matrix(
    mem_desc::Value,
    offsets::Vector{Value};
    res::IR.Type,
    const_offsets,
    subgroup_block_io=nothing,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[mem_desc, offsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("const_offsets", const_offsets),]
    !isnothing(subgroup_block_io) &&
        push!(attributes, NamedAttribute("subgroup_block_io", subgroup_block_io))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.load_matrix",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`load_nd`

LoadNdOp essentially mimics the hardware block read instruction to read
a block of data from memory to register. It takes a set of optional cache
hints for each level of cache, L1, L2 and L3. If hardware does not have a
correspoding cache, Corresponding cache hint attribute will be masked.

The tensor descriptor can be 1D, 2D, 3D, or higher dimensional. When the
tensor descriptor has more than 2 dimensions, the leading dimensions are
treated as **batch dimensions** that are unrolled to unit dimensions during
lowering. At the subgroup level, the load_nd operation executes at 2D
granularity to match the 2D block IO hardware support. The result vector
has the same shape as the tensor descriptor. The number of offset indices
must match the rank of the tensor descriptor.

On Intel GPUs, hardware-supported packing rearranges data elements during
the load of the B operand when the element bit-width is less than 32 bits
(for example, fp16). The transpose feature reorders data during the load
when the element type is fp32 or fp64. These two features are mutually
exclusive and shall not be enabled simultaneously. Both features support only
2D blocked tensor_desc.

At lane level, result vector represents the data to be loaded by each lane.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:

- `TensorDesc`: A tensor descriptor specifying the base nd-region of memory
  and the tensor tile to be loaded. Can be 1D, 2D, 3D, or higher dimensional
  where leading dimensions are batch dimensions.

- `offsets`: Index values representing per-dimension offsets from the base position
  encoded in `TensorDesc`. They are encoded via `offsets` and `const_offsets`.
  The number of offsets must match the tensor descriptor rank.

- `packed`: [optional] A unit attribute indicating that packing is applied
  during the load when supported by the hardware. Only valid at lane level.

- `transpose`: [optional] An attribute describing a hardware-supported transpose
  to be applied during the load. Only valid at Lane level.

- `l1_hint`, `l2_hint`, `l3_hint`: [optional] Cache-hint attributes indicating the
  desired behavior at the L1, L2, and L3 cache levels.

- `layout`: [optional] Describes the expected layout of the `tensor_desc` operand as well as the result of the load (they are identical). Only valid at workgroup and subgroup levels.

Example 1 (Workgroup level, 2D):
```mlir
  xegpu.load_nd %1 {transpose = [1, 0],
                    l1_hint = #xegpu.cache_hint<cached>,
                    l2_hint = #xegpu.cache_hint<uncached>,
                    l3_hint = #xegpu.cache_hint<streaming>,
                    layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [8, 32]>}
          : !xegpu.tensor_desc<32x256xf32> -> vector<32x256xf32>
```

Example 2 (lane level, 2D):
```mlir
  xegpu.load_nd %1 {l1_hint = #xegpu.cache_hint<cached>,
                    l2_hint = #xegpu.cache_hint<uncached>}>
    : !xegpu.tensor_desc<8x16xf32> -> vector<8xf32>
```

Example 3 (3D with batch dimension):
```mlir
  // Load 4 independent 8x16 blocks
  %result = xegpu.load_nd %tdesc[0, 0, 0] <{l1_hint = #xegpu.cache_hint<cached>}>
    : !xegpu.tensor_desc<4x8x16xf16> -> vector<4x8x16xf16>
```
"""
function load_nd(
    TensorDesc::Value,
    offsets::Vector{Value};
    value::IR.Type,
    const_offsets,
    packed=nothing,
    transpose=nothing,
    l1_hint=nothing,
    l2_hint=nothing,
    l3_hint=nothing,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[value,]
    operands = Value[TensorDesc, offsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("const_offsets", const_offsets),]
    !isnothing(packed) && push!(attributes, NamedAttribute("packed", packed))
    !isnothing(transpose) && push!(attributes, NamedAttribute("transpose", transpose))
    !isnothing(l1_hint) && push!(attributes, NamedAttribute("l1_hint", l1_hint))
    !isnothing(l2_hint) && push!(attributes, NamedAttribute("l2_hint", l2_hint))
    !isnothing(l3_hint) && push!(attributes, NamedAttribute("l3_hint", l3_hint))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.load_nd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`nbarrier_arrive`
NbarrierArriveOp signals the hardware (or other threads)
    that the current thread has produced its data for the consumer threads. When
    the hardware signalled by `participant_thread_num` threads for the named barrier,
    it will notify the threads waiting for the named barrier to continue their work.
"""
function nbarrier_arrive(nbarrier::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[nbarrier,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "xegpu.nbarrier_arrive",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`nbarrier_wait`
NbarrierWaitOp signals the hardware which named barrier
    the current thread is waiting for, such that it can get notified when the
    named barrier is completed.
"""
function nbarrier_wait(nbarrier::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[nbarrier,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "xegpu.nbarrier_wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`prefetch_nd`

It issues an instruction to prefetch a block of data from continuous
memory regions to each level of the cache based on their cache policy.

The tensor descriptor can be n-dimensional. When the
tensor descriptor has more than 2 dimensions, the leading dimensions are
treated as **batch dimensions** that are unrolled to unit dimensions during
lowering. At the subgroup level, the prefetch_nd operation executes at 2D
granularity to match the 2D block IO hardware support. The number of offset
indices must match the rank of the tensor descriptor.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:
- `TensorDesc`: A tensor descriptor specifying the base nd-region of
  memory and tensor tile to be prefetched. Can be 1D, 2D, 3D, or higher
  dimensional where leading dimensions are batch dimensions.

- `offsets`: index values representing per-dimension offsets from the
  base position encoded in `TensorDesc`. It is encoded via \"offsets\"
  and \"const_offsets\". The number of offsets must match the tensor descriptor rank.

- `l1_hint`, `l2_hint`, `l3_hint`: [optional] An cache-hint attribute
  indicating the desired behavior at the L1, L2, and L3 cache levels.

- `layout`: [optional] Describes the expected layout of the `tensor_desc` operand.
   Only valid at the workgroup and subgroup levels.

Example 1 (Workgroup level, 2D):
```mlir
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  xegpu.prefetch_nd %tdesc[%c0, %c1] {l1_hint = #xegpu.cache_hint<cached>,
                            l2_hint = #xegpu.cache_hint<cached>,
                            l3_hint = #xegpu.cache_hint<cached>,
                            layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [8, 32]> }
    : !xegpu.tensor_desc<32x256xf16>
```

Example 2 (3D with batch dimension):
```mlir
  // Prefetch 4 independent 8x16 blocks
  xegpu.prefetch_nd %tdesc[0, 0, 0] <{l1_hint = #xegpu.cache_hint<cached>}>
    : !xegpu.tensor_desc<4x8x16xf16>
```
"""
function prefetch_nd(
    TensorDesc::Value,
    offsets::Vector{Value};
    const_offsets,
    l1_hint=nothing,
    l2_hint=nothing,
    l3_hint=nothing,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[TensorDesc, offsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("const_offsets", const_offsets),]
    !isnothing(l1_hint) && push!(attributes, NamedAttribute("l1_hint", l1_hint))
    !isnothing(l2_hint) && push!(attributes, NamedAttribute("l2_hint", l2_hint))
    !isnothing(l3_hint) && push!(attributes, NamedAttribute("l3_hint", l3_hint))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.prefetch_nd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`prefetch`

It issues instructions to prefetch a set of scattered data points
from memory to each level of the cache based on their cache policy.
As compared to prefetch_nd, which works on non-scattered TensorDesc,
it works on scattered TensorDesc instead.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:

- `source`: represents the memory region to be loaded from, which can be either a
    1D memref or pointer (ui64, ui32, i64 or i32).

- `offsets`: represents offsets from source.
    offsets is a vector of `index` type and vector length is either the subgroup size
    or 1 at lane level. scalar offset is also valid for lane level.

- `l1_hint`, `l2_hint`, `l3_hint`: [optional] cache hints for each level of cache.

- `offset_align_byte`: [optional] required if `source` is a pointer. If `source` is not a pointer,
    it is not allowed. Represents the alignment in bytes of each offset in offsets.

- `layout`: [optional] Describes the expected layout of the `tensor_desc` or `offsets`
  operand. Only valid at workgroup and subgroup levels.

Example 1 (Workgroup level):
```mlir
  %a = memref.alloc() : memref<256xf16>
  %offsets = arith.constant dense<[0, 1, ..., 255]> : vector<256xindex>
  xegpu.prefetch %a[%offsets] {l1_hint = #xegpu.cache_hint<cached>,
                         l2_hint = #xegpu.cache_hint<cached>,
                         l3_hint = #xegpu.cache_hint<cached>,
                         layout = #xegpu.layout<sg_layout = [8], sg_data = [32]>
                         }
    : memref<256xf16>, vector<256xindex>
```

Example 2 (lane level):
A variant accepts memref or integer (raw pointer) as base and offsets directly.
The source operand could be a raw pointer (ui64, ui32, i64, i32).
```mlir
  %a = memref.alloc() : memref<1024xf32>
  %0 = arith.constant dense<[0, 16, 32, 64]> : vector<4xindex>
  xegpu.prefetch %a[%0] {l1_hint = #xegpu.cache_hint<cached>,
                         l2_hint = #xegpu.cache_hint<cached>,
                         l3_hint = #xegpu.cache_hint<cached>}
    : memref<1024xf32>, vector<4xindex>
```

Example 3 (lane level):
lane level only accepts the offsets variant.
```mlir
  xegpu.prefetch %0[%1] {l1_hint = #xegpu.cache_hint<cached>,
                         l2_hint = #xegpu.cache_hint<cached>,
                         l3_hint = #xegpu.cache_hint<cached>}
    : memref<256xf32>, vector<1xindex>
```

Example 4 (lane level):
lane level only accepts the offsets variant.
```mlir
  xegpu.prefetch %0[%1] {l1_hint = #xegpu.cache_hint<cached>,
                         l2_hint = #xegpu.cache_hint<cached>,
                         l3_hint = #xegpu.cache_hint<cached>,
                         offset_align_byte = 2}
    : i64, vector<1xindex>
```
"""
function prefetch(
    source::Value,
    offsets::Value;
    l1_hint=nothing,
    l2_hint=nothing,
    l3_hint=nothing,
    offset_align_byte=nothing,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[source, offsets]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(l1_hint) && push!(attributes, NamedAttribute("l1_hint", l1_hint))
    !isnothing(l2_hint) && push!(attributes, NamedAttribute("l2_hint", l2_hint))
    !isnothing(l3_hint) && push!(attributes, NamedAttribute("l3_hint", l3_hint))
    !isnothing(offset_align_byte) &&
        push!(attributes, NamedAttribute("offset_align_byte", offset_align_byte))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.prefetch",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`store_matrix`

This operation stores a `data` fragment into the shared local memory region
specified by a `mem_desc`. Memory descriptors of any rank (1D or higher) are supported.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:
 - `mem_desc`: the memory descriptor specifying the SLM region.
 - `offsets`: the coordinates within the memory descriptor where the data will be written.
 - `data`: the values to be stored.
 - `subgroup_block_io`: [optional] An attribute indicating that the operation can be lowered
    to a subgroup block store. When this attribute is present, the offsets are subgroup-uniform
    across all lanes. Only used on subgroup and lane level.
 - `layout`: [optional] Describes the expected layout of the `mem_desc` operand as well as
    the value to be stored (they are identical). Only valid at workgroup and subgroup levels.

Example (1D):
```mlir
    xegpu.store_matrix %1, %0[%c0] : vector<16xf16>, !xegpu.mem_desc<64xf16>, index
```

Example (Workgroup level, 2D):
```mlir
    %c0 = arith.constant 0 : index
    xegpu.store_matrix %1, %0[%c0, %c0] <{
            layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [32, 16]> }>
      : vector<128x128xf16>, !xegpu.mem_desc<128x128xf16>>, index, index
```
"""
function store_matrix(
    data::Value,
    mem_desc::Value,
    offsets::Vector{Value};
    const_offsets,
    subgroup_block_io=nothing,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[data, mem_desc, offsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("const_offsets", const_offsets),]
    !isnothing(subgroup_block_io) &&
        push!(attributes, NamedAttribute("subgroup_block_io", subgroup_block_io))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.store_matrix",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`store_nd`

StoreNdOp essentially mimics the hardware block write instruction io
write a block of data from register into the memory region as described
by the TensorDesc. It takes a set of optional cache hints for each level
of cache, L1, L2 and L3. If hardware does not have a correspoding cache,
Corresponding cache hint attribute will be masked.

The tensor descriptor can be 1D, 2D, 3D, or higher dimensional. When the
tensor descriptor has more than 2 dimensions, the leading dimensions are
treated as **batch dimensions** that are unrolled to unit dimensions during
lowering. At the subgroup level, the store_nd operation executes at 2D
granularity to match the 2D block IO hardware support. The value vector
must have the same shape as the tensor descriptor. The number of offset
indices must match the rank of the tensor descriptor.

At lane level, the input vector represents the data to be stored by each lane.

This operation serves as an anchor through which users assign a layout attribute
to govern computation distribution.

Arguments:

- `value`: A vector value representing the tensor tile to be stored. Can be
  1D, 2D, 3D, or higher dimensional where leading dimensions are batch dimensions.

- `TensorDesc`: A tensor descriptor specifying the base nd-region of memory and
  the tensor tile to be stored. Can be 1D, 2D, 3D, or higher dimensional
  where leading dimensions are batch dimensions.

- `offsets`: Index values representing per-dimension offsets from the base position
  encoded in `TensorDesc`. They are encoded via `offsets` and `const_offsets`.
  The number of offsets must match the tensor descriptor rank.

- `l1_hint`, `l2_hint`, `l3_hint`: [optional] Cache-hint attributes indicating the
  desired behavior at the L1, L2, and L3 cache levels.

- `layout`: [optional] Describes the expected layout of the `tensor_desc` operand as well as
  the value to be stored (they are identical). Only valid at workgroup and subgroup levels.

Example 1 (Workgroup level, 2D):
```mlir
  xegpu.store_nd %3, %2 {l1_hint = #xegpu.cache_hint<uncached>,
                         l2_hint = #xegpu.cache_hint<write_back>,
                         l3_hint = #xegpu.cache_hint<write_through>,
                         layout = #xegpu.layout<sg_layout = [4, 8], sg_data = [8, 32]>}
                         : vector<32x256xf16>, !xegpu.tensor_desc<32x256xf16>
```

Example 2 (lane level, 2D):
```mlir
  xegpu.store_nd %3, %2 {l1_hint = #xegpu.cache_hint<uncached>,
                         l2_hint = #xegpu.cache_hint<write_back>,
                         l3_hint = #xegpu.cache_hint<write_through>}
                         : vector<8xf16>, !xegpu.tensor_desc<8x16xf16>
```

Example 3 (3D with batch dimension):
```mlir
  // Store 4 independent 8x16 blocks
  xegpu.store_nd %value, %tdesc[0, 0, 0] <{l1_hint = #xegpu.cache_hint<write_back>}>
    : vector<4x8x16xf16>, !xegpu.tensor_desc<4x8x16xf16>
```
"""
function store_nd(
    value::Value,
    TensorDesc::Value,
    offsets::Vector{Value};
    const_offsets,
    l1_hint=nothing,
    l2_hint=nothing,
    l3_hint=nothing,
    layout=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, TensorDesc, offsets...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("const_offsets", const_offsets),]
    !isnothing(l1_hint) && push!(attributes, NamedAttribute("l1_hint", l1_hint))
    !isnothing(l2_hint) && push!(attributes, NamedAttribute("l2_hint", l2_hint))
    !isnothing(l3_hint) && push!(attributes, NamedAttribute("l3_hint", l3_hint))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))

    return IR.create_operation(
        "xegpu.store_nd",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`store`
 It (aka. store) stores data to scattered memory locations. The value is
 typically a 1D vector. But when the chunk size of the TensorDesc is larger than 1, it will be
 a 2D vector instead. For the later case, dim-1 of the value correspods to the simd lanes
 and the dim-0 of the value corresponds to the chunk size stored per lane. So `store_scatter`
 has transpose effect, which is similar to `load_gather`. Therefore, a transpose attribute is
 introduced on purpose, making sure users are aware of this implicit transformation.

 In lane level, the result is a 1D vector that represents the data to be stored by
 each lane. If size is not 1, size should be equal to the chunk size.

 This operation serves as an anchor through which users assign a layout attribute
 to govern computation distribution.

   Arguments:

   - `value`: represents the data to be stored.

   - `dest`: represents the memory region to be stored to, which can be either a
       1D memref or pointer (ui64, ui32, i64 or i32).

   - `offsets`: represents offsets from dest.
       offsets is a vector of `index` type and vector length is either the subgroup size
       or 1 at lane level. scalar offset is also valid for lane level.

   - `mask`: is a vector of `i1` type, which is used to mask out the memory access.
       mask is a vector of size equal to the subgroup size, or 1 at lane level.
       scalar mask is also valid for lane level.

   - `chunk_size`: [optional] represents contiguous number of elements to store to per work item.

   - `l1_hint`, `l2_hint`, `l3_hint`: [optional] cache hints for each level of cache.

   - `layout`: [optional] Describes the expected layout of the `tensor_desc` operand or the value
     to be stored. Only valid at workgroup and subgroup levels.


 Example 1 (Subgroup level):
 A variant accepts memref as base pointer and an offset.
 The dest operand could be a raw pointer (uint64_t).
 ```mlir
   %a = memref.alloc() : memref<1024xf32>
   %val = arith.constant dense<0.0> : vector<16xf32>
   %offsets = vector.step : vector<16xindex>
   %mask = vector.constant_mask [16]: vector<16xi1>
   xegpu.store %val, %a[%offsets], %mask {l1_hint = #xegpu.cache_hint<cached>,
                          l2_hint = #xegpu.cache_hint<cached>,
                          l3_hint = #xegpu.cache_hint<cached>,
                          layout = #xegpu.layout<lane_layout = [16], lane_data = [1]>}
     : vector<16xf32>, memref<1024xf32>, vector<16xi1>, vector<16xindex>
 ```

 Example 2 (Lane level):
 Lane level IR only accepts the offsets variant. chunk_size can be inferred from value
 type. In this example, chunk_size is 8.
 ```mlir
   xegpu.store %0, %1[%2], %3 <{l1_hint = #xegpu.cache_hint<uncached>,
                            l2_hint = #xegpu.cache_hint<write_back>,
                            l3_hint = #xegpu.cache_hint<write_through>}>
         : vector<8xf32>, memref<256xf32>, vector<1xindex>, vector<1xi1>
 ```
"""
function store(
    value::Value,
    dest::Value,
    offsets::Value,
    mask::Value;
    chunk_size=nothing,
    l1_hint=nothing,
    l2_hint=nothing,
    l3_hint=nothing,
    layout=nothing,
    contiguity=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[value, dest, offsets, mask]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(chunk_size) && push!(attributes, NamedAttribute("chunk_size", chunk_size))
    !isnothing(l1_hint) && push!(attributes, NamedAttribute("l1_hint", l1_hint))
    !isnothing(l2_hint) && push!(attributes, NamedAttribute("l2_hint", l2_hint))
    !isnothing(l3_hint) && push!(attributes, NamedAttribute("l3_hint", l3_hint))
    !isnothing(layout) && push!(attributes, NamedAttribute("layout", layout))
    !isnothing(contiguity) && push!(attributes, NamedAttribute("contiguity", contiguity))

    return IR.create_operation(
        "xegpu.store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`truncf`
The `xegpu.truncf` operation truncates floating point values from a higher
    precision type to a lower precision type.
    Converts `f16` and `bf16` to microscaling float types.
    Rounding mode defaults to round to nearest even.

    Example:
    ```mlir
      %res = xegpu.truncf %src : vector<16xf16> -> vector<16xf8E5M2>
    ```
"""
function truncf(source::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "xegpu.truncf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end
end # xegpu
