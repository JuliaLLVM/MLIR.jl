module amx

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`tile_load`

Loads a tile from memory defined by a `base` and `indices`, with the
shape defined by the 2-dim vector type of the result.
The tile\'s rows are populated by reading contiguous elements starting
at the `base`. For each tile row, the `base` is incremented by `stride`
number of elements.

The tile is loaded using the following indexing scheme:

```
for row in enumerate(tile_rows):
  mem_row = base[i0, i1, ..., iN + row * stride]
  for col in enumerate(tile_cols):
    tile[row, col] = mem_row[col]
```

If the `stride` is not provided, then the `base` buffer must be at least
2-dimensional, and the `stride` is automatically inferred and corresponds
to the stride of the buffer\'s second innermost dimension.

The operation is eventually lowered into the \"tileloadd\" instruction
with the corresponding tile configuration.

With the write memory effect, each `amx.tile_load` operation serves as
a compilation hint to use a separate tile register.

# Example

```mlir
  // Tile load from a 2-D memref with implicit stride.
  %0 = amx.tile_load %arg0[%c0, %c0] : memref<?x?xi8> into !amx.tile<16x64xi8>

  // Tile load from a 1-D memref with explicit stride.
  %0 = amx.tile_load %arg0[%c0], %stride : memref<?xi8> into !amx.tile<16x64xi8>
```
"""
function tile_load(
    base::Value,
    indices::Vector{Value},
    stride=nothing::Union{Nothing,Value};
    res::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[base, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(stride) && push!(operands, stride)
    push!(attributes, operandsegmentsizes([1, length(indices), Int(!isnothing(stride))]))

    return IR.create_operation(
        "amx.tile_load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tile_mulf`

Multiplies a \"m x k\" tile with a \"k x n\" tile and accumulates the results
into a \"m x n\" destination tile. Supports \"f32 <- bf16 x bf16\" (with
pairs of \"bf16\").

The operation is eventually lowered into the \"tdpbf16ps\" instruction with
the corresponding tile configuration.

# Example

```mlir
  %0 = amx.tile_mulf %a, %b, %c
    : !amx.tile<16x32xbf16>, !amx.tile<16x32xbf16>, !amx.tile<16x16xf32>
```
"""
function tile_mulf(lhs::Value, rhs::Value, acc::Value; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[lhs, rhs, acc]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "amx.tile_mulf",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tile_muli`

Multiplies a \"m x k\" tile with a \"k x n\" tile and accumulates the results
into a \"m x n\" destination tile. Supports all \"si32 <- s/ui8 x s/ui8\"
combinations (4 bytes packed into dwords in the columns of both the
source operand tiles; the zero or sign extension is specified with
the attributes and default to sign extended).

The operation is eventually lowered into one of the \"tdpbssd\",
\"tdpbsud\", \"tdpbusd\", or \"tdpbuud\" instructions with the corresponding
tile configuration.

# Example

```mlir
  %0 = amx.tile_muli %a zext, %b zext, %c
    : !amx.tile<16x64xi8>, !amx.tile<16x64xi8>, !amx.tile<16x16xi32>
```
"""
function tile_muli(
    lhs::Value,
    rhs::Value,
    acc::Value;
    res::IR.Type,
    isZextLhs=nothing,
    isZextRhs=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[res,]
    operands = Value[lhs, rhs, acc]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(isZextLhs) && push!(attributes, NamedAttribute("isZextLhs", isZextLhs))
    !isnothing(isZextRhs) && push!(attributes, NamedAttribute("isZextRhs", isZextRhs))

    return IR.create_operation(
        "amx.tile_muli",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tile_store`

Stores a tile to memory defined by a `base` and `indices`, with the
shape defined by the 2-dim vector type of the value.
The tile\'s rows are written contiguously to the buffer starting at
the `base`. For each tile row, the `base` is incremented by `stride`
number of elements.

The tile is stored using the following indexing scheme:

```
for row in enumerate(tile_rows):
  mem_row = base[i0, i1, ..., iN + row * stride]
  for col in enumerate(tile_cols):
    mem_row[col] = tile[row, col]
```

If the `stride` is not provided, then the `base` buffer must be at least
2-dimensional, and the `stride` is automatically inferred and corresponds
to the stride of the buffer\'s second innermost dimension.

The operation is eventually lowered into the \"tilestored\" instruction
with the corresponding tile configuration.

# Example

```mlir
  // Tile store to a 2-D memref with implicit stride.
  amx.tile_store %arg1[%c0, %c0], %0 : memref<?x?xi8>, !amx.tile<16x64xi8>

  // Tile store to a 1-D memref with explicit stride.
  amx.tile_store %arg1[%c0], %0, %stride : memref<?xi8>, !amx.tile<16x64xi8>
```
"""
function tile_store(
    base::Value,
    indices::Vector{Value},
    val::Value,
    stride=nothing::Union{Nothing,Value};
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[base, indices..., val]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(stride) && push!(operands, stride)
    push!(attributes, operandsegmentsizes([1, length(indices), 1, Int(!isnothing(stride))]))

    return IR.create_operation(
        "amx.tile_store",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`tile_zero`

Zeroes the destination tile, with the shape defined by the 2-dim
vector type of the result.

The operation is eventually lowered into the \"tilezero\" instruction
with the corresponding tile configuration.

With the write memory effect, each `amx.tile_zero` operation serves as
a compilation hint to use a separate tile register.

# Example

```mlir
  %0 = amx.tile_zero : !amx.tile<16x16xbf16>
```
"""
function tile_zero(; res::IR.Type, location=Location())
    op_ty_results = IR.Type[res,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "amx.tile_zero",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end
end # amx
