module shard

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`all_gather`

Concatenates all tensor slices from a device group defined by `grid_axes` along
the tensor dimension `gather_axis` and replicates the result across all devices
in the group.

# Example
```mlir
shard.grid @grid0(shape = 2x2)
...
%1 = shard.all_gather %0 on @grid0 grid_axes = [1] gather_axis = 1
  : tensor<2x2xi8> -> tensor<2x4xi8>
```
Input:
```
                 +-------+-------+
device (0, 0) -> |  1  2 |  5  6 | <- device (0, 1)
                 |  3  4 |  7  8 |
                 +-------+-------+
device (1, 0) -> |  9 10 | 13 14 | <- device (1, 1)
                 | 11 12 | 15 16 |
                 +-------+-------+
```
Result:
```
gather tensor
axis 1
------------>
+-------------+
|  1  2  5  6 | <- devices (0, 0) and (0, 1)
|  3  4  7  8 |
+-------------+
|  9 10 13 14 | <- devices (1, 0) and (1, 1)
| 11 12 15 16 |
+-------------+
```
"""
function all_gather(
    input::Value; result::IR.Type, grid, grid_axes=nothing, gather_axis, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("gather_axis", gather_axis)
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.all_gather",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`all_reduce`

Reduces the input tensor across all devices within the groups defined by
`grid_axes`, using the specified reduction method. The operation performs an
element-wise reduction over the tensor slices from all devices in each group.
Each device in a group receives a replicated copy of the reduction result.
The accumulation element type is determined by the result type and does not
need to match the input element type. Before performing the reduction, each
input element is converted to the result element type.

Attributes:
`reduction`: Indicates the reduction method.

# Example
```
%1 = shard.all_reduce %0 on @grid0 grid_axes = [1, 0] reduction = <max>
  : tensor<3x4xf32> -> tensor<3x4xf64>
```
"""
function all_reduce(
    input::Value;
    result::IR.Type,
    grid,
    grid_axes=nothing,
    reduction=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid),]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))
    !isnothing(reduction) && push!(attributes, NamedAttribute("reduction", reduction))

    return IR.create_operation(
        "shard.all_reduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`all_slice`

Within each device group defined by `grid_axes`, slices the input tensor along
the `slice_axis` dimension. It can be viewed as the inverse of an all-gather if
the input data is replicated along the `slice_axis`.
Each process simply crops its local data to the slice corresponding to its
in-group device index.
Notice: `AllSliceOp` does not involve any communication between devices and
        devices within a group may not have replicated input data.

# Example
```mlir
shard.grid @grid0(shape = 2x2)
...
%1 = shard.all_slice %0 on @grid0 grid_axes = [1] slice_axis = 1
  : tensor<2x4xi8> -> tensor<2x2xi8>
```
Input:
```
+-------------+
|  1  2  5  6 | <- devices (0, 0) and (0, 1)
|  3  4  7  8 |
+-------------+
|  9 10 13 14 | <- devices (1, 0) and (1, 1)
| 11 12 15 16 |
+-------------+
```
Result:
```
slice tensor
axis 1
------------>
                 +-------+-------+
device (0, 0) -> |  1  2 |  5  6 | <- device (0, 1)
                 |  3  4 |  7  8 |
                 +-------+-------+
device (1, 0) -> |  9 10 | 13 14 | <- device (1, 1)
                 | 11 12 | 15 16 |
                 +-------+-------+
```
"""
function all_slice(
    input::Value; result::IR.Type, grid, grid_axes=nothing, slice_axis, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("slice_axis", slice_axis)
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.all_slice",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`all_to_all`

Each participant logically splits its input along split_axis,
then scatters the resulting pieces across the group defined by `grid_axes`.
After receiving data pieces from other participants\' scatters,
it concatenates them along concat_axis to produce the final result.

# Example
```
shard.grid @grid0(shape = 3)
...
%1 = shard.all_to_all %0 on @grid0 grid_axes = [0]
  split_axis = 0 concat_axis = 0
  : tensor<3x2xi8> -> tensor<3x2xi8>
```
Input:
```
 device  device  device
 (0)     (1)     (2)
+-------+-------+-------+  | split and concat along
| 11 12 | 21 22 | 31 32 |  | tensor axis 0
| 13 14 | 23 24 | 33 34 |  ↓
| 15 16 | 25 26 | 35 36 |
+-------+-------+-------+
```
Result:
```
 device  device  device
 (0)     (1)     (2)
+-------+-------+-------+
| 11 12 | 13 14 | 15 16 |
| 21 22 | 23 24 | 25 26 |
| 31 32 | 33 34 | 35 36 |
+-------+-------+-------+
```
"""
function all_to_all(
    input::Value;
    result::IR.Type,
    grid,
    grid_axes=nothing,
    split_axis,
    concat_axis,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid),
        NamedAttribute("split_axis", split_axis),
        NamedAttribute("concat_axis", concat_axis),
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.all_to_all",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`broadcast`

Copies the input tensor on `root` to all devices in each group defined by
`grid_axes`. The `root` device is defined by its in-group multi-index.
The contents of input tensors on non-root devices are ignored.

# Example
```
shard.grid @grid0(shape = 2x2)

%1 = shard.broadcast %0 on @grid0
  grid_axes = [0]
  root = [0]
  : (tensor<2xi8>) -> tensor<2xi8>
```

Input:
```
                 +-------+-------+                   | broadcast
device (0, 0) -> |  1  2 |  3  4 | <- device (0, 1)  | along axis 0
                 +-------+-------+                   ↓
device (1, 0) -> |  *  * |  *  * | <- device (1, 1)
                 +-------+-------+
```

Output:
```
                 +-------+-------+
device (0, 0) -> |  1  2 |  3  4 | <- device (0, 1)
                 +-------+-------+
device (1, 0) -> |  1  2 |  3  4 | <- device (1, 1)
                 +-------+-------+
```
"""
function broadcast(
    input::Value,
    root_dynamic::Vector{Value};
    result::IR.Type,
    grid,
    grid_axes=nothing,
    root,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input, root_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid), NamedAttribute("root", root)]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.broadcast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`gather`

Concatenates all tensor slices from a device group defined by `grid_axes` along
the tensor dimension `gather_axis` and returns the resulting tensor on each
`root` device. The result on all other (non-root) devices is undefined.
The `root` device is defined by its in-group multi-index.

# Example
```mlir
shard.grid @grid0(shape = 2x2)
...
%1 = shard.gather %0 on @grid0 grid_axes = [1]
  gather_axis = 1 root = [1]
  : (tensor<2x2xi8>) -> tensor<2x4xi8>
```
Input:
```
                  gather tensor
                  axis 1
                  ------------>
                 +-------+-------+
device (0, 0) -> |  1  2 |  5  6 | <- device (0, 1)
                 |  3  4 |  7  8 |
                 +-------+-------+
device (1, 0) -> |  9 10 | 13 14 | <- device (1, 1)
                 | 11 12 | 15 16 |
                 +-------+-------+
```
Result:
```
+-------------+
|  1  2  5  6 | <- devices (0, 1)
|  3  4  7  8 |
+-------------+
|  9 10 13 14 | <- devices (1, 1)
| 11 12 15 16 |
+-------------+
```
Devices `(0, 0)` and `(1, 0)` have undefined result.
"""
function gather(
    input::Value,
    root_dynamic::Vector{Value};
    result::IR.Type,
    grid,
    grid_axes=nothing,
    gather_axis,
    root,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input, root_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid),
        NamedAttribute("gather_axis", gather_axis),
        NamedAttribute("root", root),
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.gather",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`get_sharding`

This operation returns the sharding of the given tensor as a Sharding.
"""
function get_sharding(
    source::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "shard.get_sharding",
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
`grid`

The shard.grid operation is a symbol operation that identifies a specific
grid. The operation has three attributes:

1. `sym_name`: This attribute uniquely identifies the name of the grid.
This name serves as a symbolic reference to the grid throughout
the MLIR module, allowing for consistent referencing and easier debugging.

2. `shape`: This attribute represents the shape of the device grid.
It uses the same notation as a tensor shape. Also allowing for dynamic
dimensions.
This flexibility allows for dynamic device assignment or configurations
where the exact number of devices might not be determined during compile
time.
For example `2x?x4`.

# Example
```
// A device grid with 3 axes, the total device number is 4 * 8 * 12
// The dimension sizes are 4, 8, 12 
shard.grid @grid0(shape = 4x8x12)

// A device grid with 2 axes, the total device number is unknown
// The first dimension size is 4 and the second is unknown
shard.grid @grid1(shape = 4x?)

// A device grid with 2 axes, the total device number is unknown
// The first dimension size is unknown and the second is 4
shard.grid @grid2(shape = ?x4)

// A device grid with 2 axes, the number of devices along both axes
// is unknown
shard.grid @grid3(shape = ?x?)
```
"""
function grid(; sym_name, shape, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("shape", shape)
    ]

    return IR.create_operation(
        "shard.grid",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

function grid_shape(; result::Vector{IR.Type}, grid, axes=nothing, location=Location())
    op_ty_results = IR.Type[result...,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid),]
    !isnothing(axes) && push!(attributes, NamedAttribute("axes", axes))

    return IR.create_operation(
        "shard.grid_shape",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`neighbors_linear_indices`

# Example
```
shard.grid @grid0(shape = 10x20x30)
%c1 = arith.constant 1 : index
%c2 = arith.constant 2 : index
%c3 = arith.constant 3 : index
%idx = shard.neighbors_linear_indices on @grid[%c1, %c2, %c3] split_axes = [1] : index
```
The above returns two indices, `633` and `693`, which correspond to the
index of the previous process `(1, 1, 3)`, and the next process 
`(1, 3, 3)` along the split axis `1`.

A negative value is returned if there is no neighbor in the respective
direction along the given `split_axes`.
"""
function neighbors_linear_indices(
    device::Vector{Value};
    neighbor_down=nothing::Union{Nothing,IR.Type},
    neighbor_up=nothing::Union{Nothing,IR.Type},
    grid,
    split_axes,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[device...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("split_axes", split_axes)
    ]
    !isnothing(neighbor_down) && push!(op_ty_results, neighbor_down)
    !isnothing(neighbor_up) && push!(op_ty_results, neighbor_up)

    return IR.create_operation(
        "shard.neighbors_linear_indices",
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
`process_linear_index`

# Example
```
%idx = shard.process_linear_index on @grid : index
```
if `@grid` has shape `(10, 20, 30)`, a device with multi
index `(1, 2, 3)` will have linear index `3 + 30*2 + 20*30*1`.
"""
function process_linear_index(;
    result=nothing::Union{Nothing,IR.Type}, grid, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid),]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "shard.process_linear_index",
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
`process_multi_index`

It is used in the SPMD format of IR.
The `axes` mush be non-negative and less than the total number of grid axes.
If the axes are empty then get the index along all axes.
"""
function process_multi_index(;
    result::Vector{IR.Type}, grid, axes=nothing, location=Location()
)
    op_ty_results = IR.Type[result...,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid),]
    !isnothing(axes) && push!(attributes, NamedAttribute("axes", axes))

    return IR.create_operation(
        "shard.process_multi_index",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`recv`

Receive tensor from device `source`, which is defined by its in-group
multi-index. The groups are defined by `grid_axes`.
The content of input tensor is ignored.
"""
function recv(
    input::Value,
    source_dynamic::Vector{Value};
    result::IR.Type,
    grid,
    grid_axes=nothing,
    source=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input, source_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid),]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))
    !isnothing(source) && push!(attributes, NamedAttribute("source", source))

    return IR.create_operation(
        "shard.recv",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduce`

Reduces the input tensor across all devices within the groups defined by
`grid_axes`, using the specified reduction method. The operation performs an
element-wise reduction over the tensor slices from all devices in each group.
The reduction result will be returned on the `root` device of each group.
It is undefined on all other (non-root) devices.
The `root` device is defined by its in-group multi-index.
The accumulation element type is determined by the result type and does not
need to match the input element type. Before performing the reduction, each
input element is converted to the result element type.

Attributes:
`reduction`: Indicates the reduction method.

# Example
```
%1 = shard.reduce %0 on @grid0 grid_axes = [1, 0]
  reduction = <max> root = [2, 3]
  : (tensor<3x4xf32>) -> tensor<3x4xf64>
```
"""
function reduce(
    input::Value,
    root_dynamic::Vector{Value};
    result::IR.Type,
    grid,
    grid_axes=nothing,
    reduction=nothing,
    root,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input, root_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("grid", grid), NamedAttribute("root", root)]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))
    !isnothing(reduction) && push!(attributes, NamedAttribute("reduction", reduction))

    return IR.create_operation(
        "shard.reduce",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduce_scatter`

Reduces the input tensor across all devices within the groups defined by
`grid_axes` using the specified reduction method. The reduction is performed
element-wise across the tensor pieces from all devices in the group.
After reduction, the reduction result is scattered (split and distributed)
across the device group along `scatter_axis`.
# Example
```
shard.grid @grid0(shape = 2x2)
...
%1 = shard.reduce_scatter %0 on @grid0 grid_axes = [1]
  reduction = <max> scatter_axis = 0
  : tensor<2x2xf32> -> tensor<1x2xf64>
```
Input:
```
                          device
                          (0, 1)
                             ↓
                 +-------+-------+  | scatter tensor
device (0, 0) -> |  1  2 |  5  6 |  | axis 0
                 |  3  4 |  7  8 |  ↓
                 +-------+-------+
device (1, 0) -> |  9 10 | 13 14 |
                 | 11 12 | 15 16 |
                 +-------+-------+
                            ↑
                          device
                          (1, 1)
```
Result:
```
+-------+
|  5  6 | <- devices (0, 0)
+-------+
|  7  8 | <- devices (0, 1)
+-------+
| 13 14 | <- devices (1, 0)
+-------+
| 15 16 | <- devices (1, 1)
+-------+
```
"""
function reduce_scatter(
    input::Value;
    result::IR.Type,
    grid,
    grid_axes=nothing,
    reduction=nothing,
    scatter_axis,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("scatter_axis", scatter_axis)
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))
    !isnothing(reduction) && push!(attributes, NamedAttribute("reduction", reduction))

    return IR.create_operation(
        "shard.reduce_scatter",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`scatter`

For each device group defined by `grid_axes`, the input tensor on the `root`
device is split along axis `scatter_axis` and distributed across the group.
The content of the input on all other (non-root) devices is ignored.
The `root` device is defined by its in-group multi-index.

# Example
```
shard.grid @grid0(shape = 2x2)
%1 = shard.scatter %0 on @grid0 grid_axes = [0]
  scatter_axis = 0
  root = [1]
  : (tensor<2x2xi8>) -> tensor<1x2xi8>
```

Input:
```
                          device
                          (0, 1)
                             ↓
                 +-------+-------+  | scatter tensor
device (0, 0) -> |  *  * |  *  * |  | axis 0
                 |  *  * |  *  * |  ↓
                 +-------+-------+
device (1, 0) -> |  1  2 |  5  6 |
                 |  3  4 |  7  8 |
                 +-------+-------+
                            ↑
                          device
                          (1, 1)
```

Result:
```
                          device
                          (0, 1)
                             ↓
                 +-------+-------+
device (0, 0) -> |  1  2 |  5  6 |
                 +-------+-------+ 
device (1, 0) -> |  3  4 |  7  8 |
                 +-------+-------+
                            ↑
                          device
                          (1, 1)
```
"""
function scatter(
    input::Value,
    root_dynamic::Vector{Value};
    result::IR.Type,
    grid,
    grid_axes=nothing,
    scatter_axis,
    root,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input, root_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid),
        NamedAttribute("scatter_axis", scatter_axis),
        NamedAttribute("root", root),
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.scatter",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`send`

Send input tensor to device `destination`, which is defined by its in-group
multi-index. The groups are defined by `grid_axes`.
"""
function send(
    input::Value,
    destination_dynamic::Vector{Value};
    result::IR.Type,
    grid,
    grid_axes=nothing,
    destination,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input, destination_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("destination", destination)
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))

    return IR.create_operation(
        "shard.send",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`shard_`

The shard.shard operation is designed to specify and guide the sharding
behavior of a tensor value across a grid topology. This operation has two
operands and two optional attributes:

1. `input`: This operand represents the tensor value that needs to be
annotated for sharding.

2. `sharding`: This attribute is type of `ShardingType`, which is the core data
structure to represent distribution of a tensor on a shard. it is typically defined
by an `shard.sharding` operation.

3. `annotate_for_users`: A unit attribute addressing the scenario when a
tensor\'s sharding annotation differs based on its context of use (either as
a result or an operand). If specified, the sharding pertains to specific
users of the tensor value, indicating how it should be considered when used
as an operand in subsequent operations. If not, the sharding applies to the
operation that defines the tensor value.

# Example
```
  func.func @only_result_annotated(%arg0 : tensor<4x8xf32>) -> () {
  %sharding = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding : tensor<4x8xf32>
  ...
}

func.func @only_operand_annotated(%arg0 : tensor<4x8xf32>) -> () {
  %sharding = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding annotate_for_users : tensor<4x8xf32>
  ...
}

func.func @two_operands_annotated(%arg0 : tensor<4x8xf32>, %arg1 : tensor<16x8xf32>) -> () {
  %sharding = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding annotate_for_users : tensor<4x8xf32>
  %1 = shard.shard %arg1 to %sharding annotate_for_users : tensor<16x8xf32>
  ...
}

// The first shard.shard op applies to %arg0, the second shard.shard op
// applies for the operand of op0, the third shard.shard op applies for the
// operand of op2
func.func @both_result_and_multi_operands_annotated(
    %arg0 : tensor<4x8xf32>) -> () {
  %sharding = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding : tensor<4x8xf32>
  %sharding1 = shard.sharding @grid0 split_axes = [[1]] : !shard.sharding
  %1 = shard.shard %0 to %sharding1 annotate_for_users : tensor<4x8xf32>
  %sharding2 = shard.sharding @grid0 split_axes = [[2]] : !shard.sharding
  %2 = shard.shard %0 to %sharding2 annotate_for_users : tensor<4x8xf32>
  \"op0\"(%1) : ...
  \"op1\"(%2) : ...
  ...
}
```

The following usages are undefined:
```
func.func @annotate_on_same_result_with_different_sharding(
    %arg0 : tensor<4x8xf32>) -> () {
  %sharding1 = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %sharding2 = shard.sharding @grid0 split_axes = [[1]] : !shard.sharding
  %0 = shard.shard %arg0 to \$sharding1 : tensor<4x8xf32>
  %1 = shard.shard %0 to sharding2 : tensor<4x8xf32>
  ...
}

func.func @annotate_on_same_result_same_value_with_different_sharding(
    %arg0 : tensor<4x8xf32>) -> () {
  %sharding1 = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %sharding2 = shard.sharding @grid0 split_axes = [[1]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding1 : tensor<4x8xf32>
  %1 = shard.shard %arg0 to %sharding2 : tensor<4x8xf32>
  ...
}

func.func @annotate_on_same_operand_with_different_sharding(
    %arg0 : tensor<4x8xf32>) -> () {
  %sharding1 = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %sharding2 = shard.sharding @grid0 split_axes = [[1]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding1 annotate_for_users : tensor<4x8xf32>
  %1 = shard.shard %0 to %sharding2 annotate_for_users : tensor<4x8xf32>
  ...
}

func.func @result_annotated_after_operand(
    %arg0 : tensor<4x8xf32>) -> () {
  %sharding1 = shard.sharding @grid0 split_axes = [[0]] : !shard.sharding
  %sharding2 = shard.sharding @grid0 split_axes = [[1]] : !shard.sharding
  %0 = shard.shard %arg0 to %sharding1 annotate_for_users : tensor<4x8xf32>
  %1 = shard.shard %0 to %sharding2 : tensor<4x8xf32>
  ...
}
```
"""
function shard_(
    src::Value,
    sharding::Value;
    result=nothing::Union{Nothing,IR.Type},
    annotate_for_users=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[src, sharding]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(annotate_for_users) &&
        push!(attributes, NamedAttribute("annotate_for_users", annotate_for_users))

    return IR.create_operation(
        "shard.shard",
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
`shard_shape`

The device/process id is a multi-index of the device/process in the shard.
This operation might be used during partition when the shard shape depends
on (non-constant) values used in `shard.sharding`.
"""
function shard_shape(
    dims_dynamic::Vector{Value},
    sharding::Value,
    device_dynamic::Vector{Value};
    result::Vector{IR.Type},
    dims,
    device,
    location=Location(),
)
    op_ty_results = IR.Type[result...,]
    operands = Value[dims_dynamic..., sharding, device_dynamic...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("dims", dims), NamedAttribute("device", device)
    ]
    push!(
        attributes, operandsegmentsizes([length(dims_dynamic), 1, length(device_dynamic)])
    )

    return IR.create_operation(
        "shard.shard_shape",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sharding`

The Sharding specifies how a tensor is sharded and distributed across the
process shard. It is typically used in a `shard.shard` operation.
The operation has the following attributes and operands:

1. `grid`: this attribute is a FlatSymbolRefAttr that refers to the device
grid where the distributed tensor is placed. The symbol must resolve to a
`shard.grid` operation.

2. `split_axes`: is an array composed of int64_t sub-arrays. The outer array\'s
maximum size is the `rank` of the related tensor. For the i-th sub-array, if
its value is [x, y], it indicates that the tensor\'s i-th dimension is splitted
along the x and y axes of the device grid.

3. [Optional] Sizes of halos to be added for each sharded tensor dimension.
`halo_sizes` is provided as a flattened 1d array of i64s, 2 values for each
sharded dimension. `halo_sizes = [1, 2]` means that the first sharded dimension
gets an additional halo of size 1 at the start of the first dimension and a halo
size is 2 at its end. `halo_sizes = [1, 2, 2, 3]` defines halos for the first 2
sharded dimensions e.g. the first sharded dimension gets `[1,2]` halos and the
seconds gets `[2,3]` halos. `?` indicates dynamic halo sizes.

4. [Optional] Offsets for each shard and sharded tensor dimension.
`sharded_dims_offsets` is provided as a flattened 1d array of i64s. For each
sharded tensor dimension the offsets (starting index) of all shards in that
dimension and an additional value for the end of the last shard are provided.
For a 1d sharding this means that position `i` has the exclusive prefix sum for
shard `i`, and since only contiguous sharding is supported, its inclusive prefix
sum is at position \'i+1\'.

Assuming a 3d-tensor of shape 32x32x32 with the first 2 dimensions being sharded,
`sharded_dims_offsets` = [0, 24, 32, 0, 20, 32] means that the first device of
the device-grid will get a shard of shape 24x20x32 and the second device will get
a shard of shape 8x12x32. `?` indicates dynamic shard dimensions.

`halo_sizes` and `sharded_dims_offsets` are mutually exclusive.

Examples:

```
shard.grid @grid0(shape = 2x2x4)
shard.grid @grid1d_4(shape = 4)

// The tensor is fully replicated on @grid0.
// Currently, there must be at least one sub-array present in axes, even
// if it\'s empty. Otherwise, a parsing error will occur.
%sharding0 = shard.sharding @grid0 split_axes = [[]]

// The tensor is sharded on the first dimension along axis 0 of @grid0
%sharding1 = shard.sharding @grid0 split_axes = [[0]]

// Could be used for a shard.shard op
%sharded0 = shard.shard %arg0 to %sharding3 : tensor<4x8xf32>

// The tensor is sharded on its first dimension along axis 0 of @grid0 and
// and it has halo-sizes of 1 and 2 on the sharded dim.
%halo_sharding = shard.sharding @grid0 split_axes = [[0]] halo_sizes = [1, 2]
%sharded1 = shard.shard %arg0 to %halo_sharding : tensor<4x8xf32>

// The tensor is sharded on its second dimension along axis 0 of @grid1d_4
// and it has pre-defined shard sizes. The shards of the devices will have
// the following shapes: [4x2, 4x3, 4x4, 4x5]
%sharding4 = shard.sharding @grid1d_4 split_axes = [[], [0]] sharded_dims_offsets = [0, 2, 5, 9, 14]
%sharded2 = shard.shard %arg0 to %sharding4 : tensor<4x14xf32>
```
"""
function sharding(
    dynamic_sharded_dims_offsets::Vector{Value},
    dynamic_halo_sizes::Vector{Value};
    result=nothing::Union{Nothing,IR.Type},
    grid,
    split_axes,
    static_sharded_dims_offsets=nothing,
    static_halo_sizes=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dynamic_sharded_dims_offsets..., dynamic_halo_sizes...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("split_axes", split_axes)
    ]
    push!(
        attributes,
        operandsegmentsizes([
            length(dynamic_sharded_dims_offsets), length(dynamic_halo_sizes)
        ]),
    )
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(static_sharded_dims_offsets) && push!(
        attributes,
        NamedAttribute("static_sharded_dims_offsets", static_sharded_dims_offsets),
    )
    !isnothing(static_halo_sizes) &&
        push!(attributes, NamedAttribute("static_halo_sizes", static_halo_sizes))

    return IR.create_operation(
        "shard.sharding",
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
`shift`

Within each device group defined by `grid_axes`, shifts input tensors along the
device grid\'s axis `shift_axis` by the specified offset. The `shift_axis` must
be one of the `grid_axes`. If the `rotate` attribute is set, the shift is circular.
That is, the offset wraps around according to the group size along `shift_axis`.
Otherwise, the results on devices without a corresponding source are undefined.

# Example
```
shard.grid @grid0(shape = 2x4)
%1 = shard.shift on @grid0 grid_axes = [1]
  shift_axis = 1 offset = 2 rotate
  : tensor<2xi8> -> tensor<2xi8>
```

Input:
```
grid axis 1
----------->

+----+----+----+----+
|  1 |  2 |  3 |  4 |
+----+----+----+----+
|  5 |  6 |  7 |  8 |
+----+----+----+----+
```

Result:
```
+----+----+----+----+
|  3 |  4 |  1 |  2 |
+----+----+----+----+
|  7 |  8 |  5 |  6 |
+----+----+----+----+
```
"""
function shift(
    input::Value;
    result::IR.Type,
    grid,
    grid_axes=nothing,
    shift_axis,
    offset,
    rotate=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[input,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid),
        NamedAttribute("shift_axis", shift_axis),
        NamedAttribute("offset", offset),
    ]
    !isnothing(grid_axes) && push!(attributes, NamedAttribute("grid_axes", grid_axes))
    !isnothing(rotate) && push!(attributes, NamedAttribute("rotate", rotate))

    return IR.create_operation(
        "shard.shift",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`update_halo`

This operation updates halo regions of shards, e.g. if their sharding
specified halos and the actual tensor/memref data might have changed
on the remote devices. Changes might be caused by mutating operations
and/or if the new halo regions are larger than the existing ones.

Destination is supposed to be initialized with the local data (not halos).

Assumes all devices hold tensors with same-sized halo data as specified
by `source_halo_sizes/static_source_halo_sizes` and
`destination_halo_sizes/static_destination_halo_sizes` in source shard
and destination/result shard.

`split_axes` specifies for each tensor axis along which grid axes its halo
data is updated.
"""
function update_halo(
    destination::Value,
    halo_sizes::Vector{Value};
    result::IR.Type,
    grid,
    split_axes,
    static_halo_sizes=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[destination, halo_sizes...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("grid", grid), NamedAttribute("split_axes", split_axes)
    ]
    !isnothing(static_halo_sizes) &&
        push!(attributes, NamedAttribute("static_halo_sizes", static_halo_sizes))

    return IR.create_operation(
        "shard.update_halo",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end
end # shard
