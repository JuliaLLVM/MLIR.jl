module acc

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`atomic_capture`

This operation performs an atomic capture.

The region has the following allowed forms:

```
  acc.atomic.capture {
    acc.atomic.update ...
    acc.atomic.read ...
    acc.terminator
  }

  acc.atomic.capture {
    acc.atomic.read ...
    acc.atomic.update ...
    acc.terminator
  }

  acc.atomic.capture {
    acc.atomic.read ...
    acc.atomic.write ...
    acc.terminator
  }
```
"""
function atomic_capture(
    ifCond=nothing::Union{Nothing,Value}; region::Region, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)

    return IR.create_operation(
        "acc.atomic.capture",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`atomic_read`

This operation performs an atomic read.

The operand `x` is the address from where the value is atomically read.
The operand `v` is the address where the value is stored after reading.
"""
function atomic_read(
    x::Value,
    v::Value,
    ifCond=nothing::Union{Nothing,Value};
    element_type,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[x, v]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("element_type", element_type),]
    !isnothing(ifCond) && push!(operands, ifCond)

    return IR.create_operation(
        "acc.atomic.read",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`atomic_update`

This operation performs an atomic update.

The operand `x` is exactly the same as the operand `x` in the OpenACC
Standard (OpenACC 3.3, section 2.12). It is the address of the variable
that is being updated. `x` is atomically read/written.

The region describes how to update the value of `x`. It takes the value at
`x` as an input and must yield the updated value. Only the update to `x` is
atomic. Generally the region must have only one instruction, but can
potentially have more than one instructions too. The update is sematically
similar to a compare-exchange loop based atomic update.

The syntax of atomic update operation is different from atomic read and
atomic write operations. This is because only the host dialect knows how to
appropriately update a value. For example, while generating LLVM IR, if
there are no special `atomicrmw` instructions for the operation-type
combination in atomic update, a compare-exchange loop is generated, where
the core update operation is directly translated like regular operations by
the host dialect. The front-end must handle semantic checks for allowed
operations.
"""
function atomic_update(
    x::Value, ifCond=nothing::Union{Nothing,Value}; region::Region, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[x,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)

    return IR.create_operation(
        "acc.atomic.update",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`atomic_write`

This operation performs an atomic write.

The operand `x` is the address to where the `expr` is atomically
written w.r.t. multiple threads. The evaluation of `expr` need not be
atomic w.r.t. the write to address. In general, the type(x) must
dereference to type(expr).
"""
function atomic_write(
    x::Value, expr::Value, ifCond=nothing::Union{Nothing,Value}; location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[x, expr]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)

    return IR.create_operation(
        "acc.atomic.write",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`attach`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function attach(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.attach",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cache`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function cache(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.cache",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`compute_region`

The `acc.compute_region` operation wraps a region of code that will be
compiled and executed on a GPU. It is typically produced by lowering
OpenACC compute constructs (`acc.parallel`, `acc.kernels`, `acc.serial`)
but can also be targeted directly by other frontends or lowered from
other constructs that benefit from the automatic parallelization and data
mapping facilities that the `acc` dialect provides. It serves as the
bridge between the high-level representation and the `gpu.launch`
operation.

The operation is `IsolatedFromAbove`: all values used inside the
region must be explicitly captured. Values are captured in two ways:

- Launch arguments (`launch`): Results of `acc.par_width`
  operations that define the parallel launch configuration. These
  become `index`-typed block arguments representing the parallel
  width for each dimension.

- Input arguments (`ins`): Arbitrary values captured from outside
  the region (data pointers, scalars, etc.). These become block
  arguments with their original types.

The `origin` attribute records which construct produced this compute
region (e.g., `\"acc.parallel\"`, `\"acc.kernels\"`). This is intended to
be solely informational.

Canonicalization may simplify `ins` captures: duplicate `ins` operands
(same SSA value threaded more than once) are merged by reusing the first
block argument, and unused `ins` operands (block arguments with no uses)
are removed. `launch` operands are never merged or dropped.

# Example

```mlir
%w0 = acc.par_width %c128 {par_dim = #acc.par_dim<thread_x>}
%w1 = acc.par_width %c8 {par_dim = #acc.par_dim<block_x>}
acc.compute_region launch(%arg0 = %w0, %arg1 = %w1)
    ins(%arg2 = %data) : (memref<1024xf32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c1024 = arith.constant 1024 : index
  scf.parallel (%iv) = (%c0) to (%c1024) step (%c1) {
    %v = memref.load %arg2[%iv] : memref<1024xf32>
    scf.reduce
  } {acc.par_dims = #acc<par_dims[thread_x]>}
  acc.yield
} {origin = \"acc.parallel\"}
```
"""
function compute_region(
    launchArgs::Vector{Value},
    inputArgs::Vector{Value},
    stream=nothing::Union{Nothing,Value};
    results::Vector{IR.Type},
    origin,
    kernel_func_name=nothing,
    kernel_module_name=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[results...,]
    operands = Value[launchArgs..., inputArgs...]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("origin", origin),]
    !isnothing(stream) && push!(operands, stream)
    push!(
        attributes,
        operandsegmentsizes([
            length(launchArgs), length(inputArgs), Int(!isnothing(stream))
        ]),
    )
    !isnothing(kernel_func_name) &&
        push!(attributes, NamedAttribute("kernel_func_name", kernel_func_name))
    !isnothing(kernel_module_name) &&
        push!(attributes, NamedAttribute("kernel_module_name", kernel_module_name))

    return IR.create_operation(
        "acc.compute_region",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`copyin`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function copyin(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.copyin",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`copyout`
- `varPtr`: The address of variable to copy back to.
    - `accVar`: The acc variable. This is the link from the data-entry
    operation used.
    - `bounds`: Used when copying just slice of array or array\'s bounds are not
    encoded in type. They are in rank order where rank 0 is inner-most dimension.
    - `asyncOperands` and `asyncOperandsDeviceType`:
    pair-wise lists of the async clause values associated with device_type\'s.
    - `asyncOnly`: a list of device_type\'s for which async clause
    does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
    - `dataClause`: Keeps track of the data clause the user used. This is because
    the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
    `acc.copyin` and `acc.copyout` operations, but both have dataClause that
    specifies `acc_copy` in this field.
    - `structured`: Flag to note whether this is associated with structured region
    (parallel, kernels, data) or unstructured (enter data, exit data). This is
    important due to spec specifically calling out structured and dynamic reference
    counters (2.6.7).
    - `implicit`: Whether this is an implicitly generated operation, such as copies
    done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
    - `modifiers`: Keeps track of the data clause modifiers (eg zero, always, etc)
    - `name`: Holds the name of variable as specified in user clause (including bounds).

    The async values attached to the data exit operation imply that the data
    action applies to all device types specified by the device_type clauses
    using the activity queues on these devices as defined by the async values.
"""
function copyout(
    accVar::Value,
    var::Value,
    bounds::Vector{Value},
    asyncOperands::Vector{Value};
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[accVar, var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    push!(attributes, operandsegmentsizes([1, 1, length(bounds), length(asyncOperands)]))
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))

    return IR.create_operation(
        "acc.copyout",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`create`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function create(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.create",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bounds`

This operation is used to record bounds used in acc data clause in a
normalized fashion (zero-based). This works well with the `PointerLikeType`
requirement in data clauses - since a `lowerbound` of 0 means looking
at data at the zero offset from pointer.

The operation must have an `upperbound` or `extent` (or both are allowed -
but not checked for consistency). When the source language\'s arrays are
not zero-based, the `startIdx` must specify the zero-position index.

The `stride` represents the distance between consecutive elements. For
multi-dimensional arrays, the `stride` for each outer dimension must account
for the complete size of all inner dimensions.

The `strideInBytes` flag indicates that the `stride` is specified in bytes
rather than the number of elements.

Examples below show copying a slice of 10-element array except first element.
Note that the examples use extent in data clause for C++ and upperbound
for Fortran (as per 2.7.1). To simplify examples, the constants are used
directly in the acc.bounds operands - this is not the syntax of operation.

C++:
```
int array[10];
#pragma acc copy(array[1:9])
```
=>
```mlir
acc.bounds lb(1) ub(9) extent(9) startIdx(0) stride(1)
```

Fortran:
```
integer :: array(1:10)
!\$acc copy(array(2:10))
```
=>
```mlir
acc.bounds lb(1) ub(9) extent(9) startIdx(1) stride(1)
```
"""
function bounds(
    lowerbound=nothing::Union{Nothing,Value};
    upperbound=nothing::Union{Nothing,Value},
    extent=nothing::Union{Nothing,Value},
    stride=nothing::Union{Nothing,Value},
    startIdx=nothing::Union{Nothing,Value},
    result=nothing::Union{Nothing,IR.Type},
    strideInBytes=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(lowerbound) && push!(operands, lowerbound)
    !isnothing(upperbound) && push!(operands, upperbound)
    !isnothing(extent) && push!(operands, extent)
    !isnothing(stride) && push!(operands, stride)
    !isnothing(startIdx) && push!(operands, startIdx)
    push!(
        attributes,
        operandsegmentsizes([
            Int(!isnothing(lowerbound)),
            Int(!isnothing(upperbound)),
            Int(!isnothing(extent)),
            Int(!isnothing(stride)),
            Int(!isnothing(startIdx)),
        ]),
    )
    !isnothing(result) && push!(op_ty_results, result)
    !isnothing(strideInBytes) &&
        push!(attributes, NamedAttribute("strideInBytes", strideInBytes))

    return IR.create_operation(
        "acc.bounds",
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
`data`

The \"acc.data\" operation represents a data construct. It defines vars to
be allocated in the current device memory for the duration of the region,
whether data should be copied from local memory to the current device
memory upon region entry , and copied from device memory to local memory
upon region exit.

# Example

```mlir
acc.data present(%a: memref<10x10xf32>, %b: memref<10x10xf32>,
    %c: memref<10xf32>, %d: memref<10xf32>) {
  // data region
}
```

`async` and `wait` operands are supported with `device_type` information.
They should only be accessed by the extra provided getters. If modified,
the corresponding `device_type` attributes must be modified as well.
"""
function data(
    ifCond=nothing::Union{Nothing,Value};
    asyncOperands::Vector{Value},
    waitOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    waitOperandsSegments=nothing,
    waitOperandsDeviceType=nothing,
    hasWaitDevnum=nothing,
    waitOnly=nothing,
    defaultAttr=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[asyncOperands..., waitOperands..., dataClauseOperands...]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([
            Int(!isnothing(ifCond)),
            length(asyncOperands),
            length(waitOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(waitOperandsSegments) &&
        push!(attributes, NamedAttribute("waitOperandsSegments", waitOperandsSegments))
    !isnothing(waitOperandsDeviceType) &&
        push!(attributes, NamedAttribute("waitOperandsDeviceType", waitOperandsDeviceType))
    !isnothing(hasWaitDevnum) &&
        push!(attributes, NamedAttribute("hasWaitDevnum", hasWaitDevnum))
    !isnothing(waitOnly) && push!(attributes, NamedAttribute("waitOnly", waitOnly))
    !isnothing(defaultAttr) && push!(attributes, NamedAttribute("defaultAttr", defaultAttr))

    return IR.create_operation(
        "acc.data",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`declare_device_resident`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function declare_device_resident(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.declare_device_resident",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`declare_enter`

The \"acc.declare_enter\" operation represents the OpenACC declare directive
and captures the entry semantics to the implicit data region.
This operation is modeled similarly to \"acc.enter_data\".

Example showing `acc declare create(a)`:

```mlir
%0 = acc.create varPtr(%a : !llvm.ptr) -> !llvm.ptr
acc.declare_enter dataOperands(%0 : !llvm.ptr)
```
"""
function declare_enter(
    dataClauseOperands::Vector{Value};
    token=nothing::Union{Nothing,IR.Type},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dataClauseOperands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(token) && push!(op_ty_results, token)

    return IR.create_operation(
        "acc.declare_enter",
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
`declare_exit`

The \"acc.declare_exit\" operation represents the OpenACC declare directive
and captures the exit semantics from the implicit data region.
This operation is modeled similarly to \"acc.exit_data\".

Example showing `acc declare device_resident(a)`:

```mlir
%0 = acc.getdeviceptr varPtr(%a : !llvm.ptr) -> !llvm.ptr {dataClause = #acc<data_clause declare_device_resident>}
acc.declare_exit dataOperands(%0 : !llvm.ptr)
acc.delete accPtr(%0 : !llvm.ptr) {dataClause = #acc<data_clause declare_device_resident>}
```
"""
function declare_exit(
    token=nothing::Union{Nothing,Value};
    dataClauseOperands::Vector{Value},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dataClauseOperands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(token) && push!(operands, token)
    push!(
        attributes,
        operandsegmentsizes([Int(!isnothing(token)), length(dataClauseOperands)]),
    )

    return IR.create_operation(
        "acc.declare_exit",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`declare_link`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function declare_link(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.declare_link",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`declare`

The \"acc.declare\" operation represents an implicit declare region in
function (and subroutine in Fortran).

# Example

```mlir
%pa = acc.present varPtr(%a : memref<10x10xf32>) -> memref<10x10xf32>
acc.declare dataOperands(%pa: memref<10x10xf32>) {
  // implicit region
}
```
"""
function declare(dataClauseOperands::Vector{Value}; region::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[dataClauseOperands...,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.declare",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`delete`

- `accVar`: The acc variable. This is the link from the data-entry
operation used.
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, always, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data exit operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function delete(
    accVar::Value,
    bounds::Vector{Value},
    asyncOperands::Vector{Value};
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[accVar, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(attributes, operandsegmentsizes([1, length(bounds), length(asyncOperands)]))
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))

    return IR.create_operation(
        "acc.delete",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`detach`

- `accVar`: The acc variable. This is the link from the data-entry
operation used.
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, always, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data exit operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function detach(
    accVar::Value,
    bounds::Vector{Value},
    asyncOperands::Vector{Value};
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[accVar, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(attributes, operandsegmentsizes([1, length(bounds), length(asyncOperands)]))
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))

    return IR.create_operation(
        "acc.detach",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`deviceptr`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function deviceptr(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.deviceptr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`enter_data`

The \"acc.enter_data\" operation represents the OpenACC enter data directive.

# Example

```mlir
acc.enter_data create(%d1 : memref<10xf32>) attributes {async}
```
"""
function enter_data(
    ifCond=nothing::Union{Nothing,Value};
    asyncOperand=nothing::Union{Nothing,Value},
    waitDevnum=nothing::Union{Nothing,Value},
    waitOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    async=nothing,
    wait=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[waitOperands..., dataClauseOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    !isnothing(asyncOperand) && push!(operands, asyncOperand)
    !isnothing(waitDevnum) && push!(operands, waitDevnum)
    push!(
        attributes,
        operandsegmentsizes([
            Int(!isnothing(ifCond)),
            Int(!isnothing(asyncOperand)),
            Int(!isnothing(waitDevnum)),
            length(waitOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(async) && push!(attributes, NamedAttribute("async", async))
    !isnothing(wait) && push!(attributes, NamedAttribute("wait", wait))

    return IR.create_operation(
        "acc.enter_data",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`exit_data`

The \"acc.exit_data\" operation represents the OpenACC exit data directive.

# Example

```mlir
acc.exit_data delete(%d1 : memref<10xf32>) attributes {async}
```
"""
function exit_data(
    ifCond=nothing::Union{Nothing,Value};
    asyncOperand=nothing::Union{Nothing,Value},
    waitDevnum=nothing::Union{Nothing,Value},
    waitOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    async=nothing,
    wait=nothing,
    finalize=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[waitOperands..., dataClauseOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    !isnothing(asyncOperand) && push!(operands, asyncOperand)
    !isnothing(waitDevnum) && push!(operands, waitDevnum)
    push!(
        attributes,
        operandsegmentsizes([
            Int(!isnothing(ifCond)),
            Int(!isnothing(asyncOperand)),
            Int(!isnothing(waitDevnum)),
            length(waitOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(async) && push!(attributes, NamedAttribute("async", async))
    !isnothing(wait) && push!(attributes, NamedAttribute("wait", wait))
    !isnothing(finalize) && push!(attributes, NamedAttribute("finalize", finalize))

    return IR.create_operation(
        "acc.exit_data",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`firstprivate_map`

The `acc.firstprivate_map` operation is an intermediate representation
used during the decomposition of `acc.firstprivate` operations. It
represents the mapping of the initial value from the host to the device,
which is then used to initialize per-thread private copies.

This operation is distinct from `acc.copyin` because:
- `acc.copyin` includes present counter updates, but private variables
  do not impact reference counters
- The mapped value is used to initialize private copies rather than
  being accessed directly
"""
function firstprivate_map(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.firstprivate_map",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`firstprivate`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function firstprivate(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.firstprivate",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`firstprivate_recipe`

Declares an OpenACC privatization recipe with copy of the initial value.
The operation requires two mandatory regions and one optional.

  1. The initializer region specifies how to allocate and initialize a new
     private value. For example in Fortran, a derived-type might have a
     default initialization. The region has an argument that contains the
     original value that needs to be privatized, followed by bounds arguments
     (if any) in order from innermost to outermost dimension. The region must
     yield the privatized copy.
  2. The copy region specifies how to copy the initial value to the newly
     created private value. It takes the original value, the privatized
     value, followed by bounds arguments (if any) in the same order.
  3. The destroy region specifies how to destruct the value when it reaches
     its end of life. It takes the original value, the privatized value, and
     bounds arguments (if any) in the same order. It is optional.

A single privatization recipe can be used for multiple operand if they have
the same type and do not require a specific default initialization.

# Example

```mlir
acc.firstprivate.recipe @firstprivate_memref : memref<10x20xf32> init {
^bb0(%original: memref<10x20xf32>):
  // init region contains a sequence of operations to create and
  // initialize the copy. It yields the privatized copy.
  %alloca = memref.alloca() : memref<10x20xf32>
  acc.yield %alloca : memref<10x20xf32>
} copy {
^bb0(%original: memref<10x20xf32>, %privatized: memref<10x20xf32>):
  // copy region contains a sequence of operations to copy the initial value
  // of the firstprivate value to the newly created value.
  memref.copy %original, %privatized : memref<10x20xf32> to memref<10x20xf32>
  acc.terminator
} destroy {
^bb0(%original: memref<10x20xf32>, %privatized: memref<10x20xf32>):
  // destroy region is empty since alloca is automatically cleaned up
  acc.terminator
}

// Example with bounds for array slicing:
acc.firstprivate.recipe @firstprivate_slice : memref<10x20xf32> init {
^bb0(%original: memref<10x20xf32>, %bounds_inner: !acc.data_bounds_ty, %bounds_outer: !acc.data_bounds_ty):
  // Extract bounds and create appropriately sized allocation
  %extent_inner = acc.get_extent %bounds_inner : (!acc.data_bounds_ty) -> index
  %extent_outer = acc.get_extent %bounds_outer : (!acc.data_bounds_ty) -> index
  %slice_alloc = memref.alloca(%extent_outer, %extent_inner) : memref<?x?xf32>
  // ... base pointer adjustment logic ...
  acc.yield %result : memref<10x20xf32>
} copy {
^bb0(%original: memref<10x20xf32>, %privatized: memref<10x20xf32>, %bounds_inner: !acc.data_bounds_ty, %bounds_outer: !acc.data_bounds_ty):
  // Copy the slice portion from original to privatized
  %lb_inner = acc.get_lowerbound %bounds_inner : (!acc.data_bounds_ty) -> index
  %lb_outer = acc.get_lowerbound %bounds_outer : (!acc.data_bounds_ty) -> index
  %extent_inner = acc.get_extent %bounds_inner : (!acc.data_bounds_ty) -> index
  %extent_outer = acc.get_extent %bounds_outer : (!acc.data_bounds_ty) -> index
  %subview = memref.subview %original[%lb_outer, %lb_inner][%extent_outer, %extent_inner][1, 1]
    : memref<10x20xf32> to memref<?x?xf32, strided<[20, 1], offset: ?>>
  // Copy subview to privatized...
  acc.terminator
}

// The privatization symbol is then used in the corresponding operation.
acc.parallel firstprivate(@firstprivate_memref -> %a : memref<10x20xf32>) {
}
```
"""
function firstprivate_recipe(;
    sym_name,
    type,
    initRegion::Region,
    copyRegion::Region,
    destroyRegion::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[initRegion, copyRegion, destroyRegion]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("type", type)
    ]

    return IR.create_operation(
        "acc.firstprivate.recipe",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`gpu_shared_memory`

Represents a GPU workgroup-memory allocation in a compute region.
The result is a typed `memref` view into a byte slab which is later
replaced by `memref.view` into a dynamic shared-memory blob at the
byte offset within the workgroup allocation.

Each operation occupies a distinct slot in that collective allocation.
`static_upper_bound_bytes` is the conservative byte-size upper bound for
the slot. `dynamic_sizes` supply values for dynamic memref result
dimensions. The in-kernel layout of the slot is given by
`static_upper_bound_bytes` and `dynamic_sizes`.

Optional `dynamic_shared_memory_scaling_bytes` and
`dynamic_shared_memory_fixed_bytes` parameterize
`dynamic_shared_memory_size` when the slot footprint depends on launch
geometry. They must be specified together. When present:

  dynamic_shared_memory_size =
      dynamic_shared_memory_scaling_bytes * W
      + dynamic_shared_memory_fixed_bytes

where `W` is the launch width that scales the allocation.

This linear model arises for `acc.cache` regions with dynamic bounds: one
cache dimension grows with the thread-parallel launch width, while
`dynamic_shared_memory_fixed_bytes` covers bytes that do not scale (for
example overlap cells at cache tile boundaries so threads can read
neighboring source elements without extra global memory traffic).
For a 1D dynamic cache with stencil extent `E`:

  dynamic_shared_memory_fixed_bytes =
      (E - 1) * dynamic_shared_memory_scaling_bytes

```
Global array:  ... | a | b | c | d | e | f | ...
                      [---- cached tile ----]
Thread 0 primary:     a       (reads neighbor b)
Thread 1 primary:         b   (reads neighbors a, c)
...
Scaling portion:  dynamic_shared_memory_scaling_bytes * W
Fixed portion:    dynamic_shared_memory_fixed_bytes  ((E - 1) cells)
```

The scaling attributes affect only `dynamic_shared_memory_size`, not
the slot layout. For purely static allocations both are omitted and
`dynamic_shared_memory_size` is the sum of aligned
`static_upper_bound_bytes` across all slots.

# Example

```mlir
%sz = arith.constant 128 : index
%cache = acc.gpu_shared_memory(%sz)
    {num_copies = 1 : i64,
     static_upper_bound_bytes = 1560 : i64,
     dynamic_shared_memory_scaling_bytes = 12 : i64,
     dynamic_shared_memory_fixed_bytes = 24 : i64}
    : (index) -> memref<?xf32, #gpu.address_space<workgroup>>
```
"""
function gpu_shared_memory(
    dynamic_sizes::Vector{Value};
    result::IR.Type,
    num_copies,
    static_upper_bound_bytes,
    dynamic_shared_memory_scaling_bytes=nothing,
    dynamic_shared_memory_fixed_bytes=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[dynamic_sizes...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("num_copies", num_copies),
        NamedAttribute("static_upper_bound_bytes", static_upper_bound_bytes),
    ]
    !isnothing(dynamic_shared_memory_scaling_bytes) && push!(
        attributes,
        NamedAttribute(
            "dynamic_shared_memory_scaling_bytes", dynamic_shared_memory_scaling_bytes
        ),
    )
    !isnothing(dynamic_shared_memory_fixed_bytes) && push!(
        attributes,
        NamedAttribute(
            "dynamic_shared_memory_fixed_bytes", dynamic_shared_memory_fixed_bytes
        ),
    )

    return IR.create_operation(
        "acc.gpu_shared_memory",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`getdeviceptr`

This operation is used to get the `accPtr` for a variable. This is often
used in conjunction with data exit operations when the data entry
operation is not visible. This operation can have a `dataClause` argument
that is any of the valid `mlir::acc::DataClause` entries.
\\
    
    Description of arguments:
    - `var`: The variable to copy. Must be either `MappableType` or
    `PointerLikeType`.
    - `varType`: The type of the variable that is being copied. When `var` is
    a `MappableType`, this matches the type of `var`. When `var` is a
    `PointerLikeType`, this type holds information about the target of the
    pointer.
    - `varPtrPtr`: Specifies the address of the address of `var` - only used
    when the variable copied is a field in a struct. This is important for
    OpenACC due to implicit attach semantics on data clauses (2.6.4).
    - `bounds`: Used when copying just slice of array or array\'s bounds are not
    encoded in type. They are in rank order where rank 0 is inner-most dimension.
    - `asyncOperands` and `asyncOperandsDeviceType`:
    pair-wise lists of the async clause values associated with device_type\'s.
    - `asyncOnly`: a list of device_type\'s for which async clause
    does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
    - `dataClause`: Keeps track of the data clause the user used. This is because
    the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
    `acc.copyin` and `acc.copyout` operations, but both have dataClause that
    specifies `acc_copy` in this field.
    - `structured`: Flag to note whether this is associated with structured region
    (parallel, kernels, data) or unstructured (enter data, exit data). This is
    important due to spec specifically calling out structured and dynamic reference
    counters (2.6.7).
    - `implicit`: Whether this is an implicitly generated operation, such as copies
    done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
    - `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
    - `name`: Holds the name of variable as specified in user clause (including bounds).

    The async values attached to the data entry operation imply that the data
    action applies to all device types specified by the device_type clauses
    using the activity queues on these devices as defined by the async values.
"""
function getdeviceptr(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.getdeviceptr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`get_extent`

This operation extracts the extent value from an `acc.bounds` value.
If the data bounds does not have an extent specified, it is computed
from the upperbound.

# Example
```mlir
%extent = acc.get_extent %bounds : (!acc.data_bounds_ty) -> index
```
"""
function get_extent(
    bounds::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[bounds,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "acc.get_extent",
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
`get_lowerbound`

This operation extracts the lowerbound value from an `acc.bounds` value.
If the data bounds does not have a lowerbound specified, it means it is zero.

# Example
```mlir
%lb = acc.get_lowerbound %bounds : (!acc.data_bounds_ty) -> index
```
"""
function get_lowerbound(
    bounds::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[bounds,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "acc.get_lowerbound",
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
`get_stride`

This operation extracts the stride value from an `acc.bounds` value.
If the data bounds does not have a stride specified, it defaults to 1.

# Example
```mlir
%stride = acc.get_stride %bounds : (!acc.data_bounds_ty) -> index
```
"""
function get_stride(
    bounds::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[bounds,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "acc.get_stride",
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
`get_upperbound`

This operation extracts the upperbound value from an `acc.bounds` value.
If the data bounds does not have an upperbound specified, this operation
uses the extent to compute it.

# Example
```mlir
%ub = acc.get_upperbound %bounds : (!acc.data_bounds_ty) -> index
```
"""
function get_upperbound(
    bounds::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[bounds,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "acc.get_upperbound",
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
`global_ctor`

The \"acc.global_ctor\" operation is used to capture OpenACC actions to apply
on globals (such as `acc declare`) at the entry to the implicit data region.
This operation is isolated and intended to be used in a module.

Example showing `declare create` of global:

```mlir
llvm.mlir.global external @globalvar() : i32 {
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
}
acc.global_ctor @acc_constructor {
  %0 = llvm.mlir.addressof @globalvar : !llvm.ptr
  %1 = acc.create varPtr(%0 : !llvm.ptr) -> !llvm.ptr
  acc.declare_enter dataOperands(%1 : !llvm.ptr)
}
```
"""
function global_ctor(; sym_name, region::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sym_name", sym_name),]

    return IR.create_operation(
        "acc.global_ctor",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_dtor`

The \"acc.global_dtor\" operation is used to capture OpenACC actions to apply
on globals (such as `acc declare`) at the exit from the implicit data
region. This operation is isolated and intended to be used in a module.

Example showing delete associated with `declare create` of global:

```mlir
llvm.mlir.global external @globalvar() : i32 {
  %0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %0 : i32
}
acc.global_dtor @acc_destructor {
  %0 = llvm.mlir.addressof @globalvar : !llvm.ptr
  %1 = acc.getdeviceptr varPtr(%0 : !llvm.ptr) -> !llvm.ptr {dataClause = #acc<data_clause create>}
  acc.declare_exit dataOperands(%1 : !llvm.ptr)
  acc.delete accPtr(%1 : !llvm.ptr) {dataClause = #acc<data_clause create>}
}
```
"""
function global_dtor(; sym_name, region::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sym_name", sym_name),]

    return IR.create_operation(
        "acc.global_dtor",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`host_data`

The \"acc.host_data\" operation represents the OpenACC host_data construct.

# Example

```mlir
%0 = acc.use_device varPtr(%a : !llvm.ptr) -> !llvm.ptr
acc.host_data dataOperands(%0 : !llvm.ptr) {

}
```
"""
function host_data(
    ifCond=nothing::Union{Nothing,Value};
    dataClauseOperands::Vector{Value},
    ifPresent=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dataClauseOperands...,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([Int(!isnothing(ifCond)), length(dataClauseOperands)]),
    )
    !isnothing(ifPresent) && push!(attributes, NamedAttribute("ifPresent", ifPresent))

    return IR.create_operation(
        "acc.host_data",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`init`

The \"acc.init\" operation represents the OpenACC init executable
directive.

# Example

```mlir
acc.init
acc.init device_num(%dev1 : i32)
```
"""
function init(
    deviceNum=nothing::Union{Nothing,Value};
    ifCond=nothing::Union{Nothing,Value},
    device_types=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(deviceNum) && push!(operands, deviceNum)
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([Int(!isnothing(deviceNum)), Int(!isnothing(ifCond))]),
    )
    !isnothing(device_types) &&
        push!(attributes, NamedAttribute("device_types", device_types))

    return IR.create_operation(
        "acc.init",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`kernel_environment`

The `acc.kernel_environment` operation represents a decomposition of
any OpenACC compute construct (acc.kernels, acc.parallel, or
acc.serial) that captures data mapping and asynchronous behavior:
- data clause operands
- async clause operands
- wait clause operands

This allows kernel execution parallelism and privatization to be
handled separately, facilitating eventual lowering to GPU dialect where
kernel launching and compute offloading are handled separately.
"""
function kernel_environment(
    dataClauseOperands::Vector{Value},
    asyncOperand=nothing::Union{Nothing,Value};
    waitDevnum=nothing::Union{Nothing,Value},
    waitOperands::Vector{Value},
    asyncOnly=nothing,
    waitOnly=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[dataClauseOperands..., waitOperands...]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(asyncOperand) && push!(operands, asyncOperand)
    !isnothing(waitDevnum) && push!(operands, waitDevnum)
    push!(
        attributes,
        operandsegmentsizes([
            length(dataClauseOperands),
            Int(!isnothing(asyncOperand)),
            Int(!isnothing(waitDevnum)),
            length(waitOperands),
        ]),
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(waitOnly) && push!(attributes, NamedAttribute("waitOnly", waitOnly))

    return IR.create_operation(
        "acc.kernel_environment",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`kernels`

The \"acc.kernels\" operation represents a kernels construct block. It has
one region to be compiled into a sequence of kernels for execution on the
current device.

# Example

```mlir
acc.kernels num_gangs(%c10) num_workers(%c10)
    private(%c : memref<10xf32>) {
  // kernels region
}
```

`collapse`, `gang`, `worker`, `vector`, `seq`, `independent`, `auto` and
`tile` operands are supported with `device_type` information. They should
only be accessed by the extra provided getters. If modified, the
corresponding `device_type` attributes must be modified as well.
"""
function kernels(
    asyncOperands::Vector{Value},
    waitOperands::Vector{Value},
    numGangs::Vector{Value},
    numWorkers::Vector{Value},
    vectorLength::Vector{Value},
    ifCond=nothing::Union{Nothing,Value};
    selfCond=nothing::Union{Nothing,Value},
    reductionOperands::Vector{Value},
    privateOperands::Vector{Value},
    firstprivateOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    waitOperandsSegments=nothing,
    waitOperandsDeviceType=nothing,
    hasWaitDevnum=nothing,
    waitOnly=nothing,
    numGangsSegments=nothing,
    numGangsDeviceType=nothing,
    numWorkersDeviceType=nothing,
    vectorLengthDeviceType=nothing,
    selfAttr=nothing,
    defaultAttr=nothing,
    combined=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        asyncOperands...,
        waitOperands...,
        numGangs...,
        numWorkers...,
        vectorLength...,
        reductionOperands...,
        privateOperands...,
        firstprivateOperands...,
        dataClauseOperands...,
    ]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    !isnothing(selfCond) && push!(operands, selfCond)
    push!(
        attributes,
        operandsegmentsizes([
            length(asyncOperands),
            length(waitOperands),
            length(numGangs),
            length(numWorkers),
            length(vectorLength),
            Int(!isnothing(ifCond)),
            Int(!isnothing(selfCond)),
            length(reductionOperands),
            length(privateOperands),
            length(firstprivateOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(waitOperandsSegments) &&
        push!(attributes, NamedAttribute("waitOperandsSegments", waitOperandsSegments))
    !isnothing(waitOperandsDeviceType) &&
        push!(attributes, NamedAttribute("waitOperandsDeviceType", waitOperandsDeviceType))
    !isnothing(hasWaitDevnum) &&
        push!(attributes, NamedAttribute("hasWaitDevnum", hasWaitDevnum))
    !isnothing(waitOnly) && push!(attributes, NamedAttribute("waitOnly", waitOnly))
    !isnothing(numGangsSegments) &&
        push!(attributes, NamedAttribute("numGangsSegments", numGangsSegments))
    !isnothing(numGangsDeviceType) &&
        push!(attributes, NamedAttribute("numGangsDeviceType", numGangsDeviceType))
    !isnothing(numWorkersDeviceType) &&
        push!(attributes, NamedAttribute("numWorkersDeviceType", numWorkersDeviceType))
    !isnothing(vectorLengthDeviceType) &&
        push!(attributes, NamedAttribute("vectorLengthDeviceType", vectorLengthDeviceType))
    !isnothing(selfAttr) && push!(attributes, NamedAttribute("selfAttr", selfAttr))
    !isnothing(defaultAttr) && push!(attributes, NamedAttribute("defaultAttr", defaultAttr))
    !isnothing(combined) && push!(attributes, NamedAttribute("combined", combined))

    return IR.create_operation(
        "acc.kernels",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`loop`

The `acc.loop` operation represents the OpenACC loop construct and when
bounds are included, the associated source language loop iterators. The
lower and upper bounds specify a half-open range: the range includes the
lower bound but does not include the upper bound. If the `inclusive`
attribute is set then the upper bound is included.

In cases where the OpenACC loop directive needs to capture multiple
source language loops, such as in the case of `collapse` or `tile`,
the multiple induction arguments are used to capture each case. Having
such a representation makes sure no intermediate transformation such
as Loop Invariant Code Motion breaks the property requested by the
clause on the loop constructs.

Each `acc.loop` holds private and reduction operands which are the
ssa values from the corresponding `acc.private` or `acc.reduction`
operations. Additionally, firstprivate operands are supported to
represent cases where privatization is needed with initialization
from an original value. While the OpenACC specification does not
explicitly support firstprivate on loop constructs, this extension
enables representing privatization scenarios that arise from an
optimization and codegen pipeline operating on acc dialect.

The operation supports capturing information that it comes combined
constructs (e.g., `parallel loop`, `kernels loop`, `serial loop`)
through the `combined` attribute despite requiring the `acc.loop`
to be decomposed from the compute operation representing compute
construct.

# Example

```mlir
acc.loop gang() vector() (%arg3 : index, %arg4 : index, %arg5 : index) =
    (%c0, %c0, %c0 : index, index, index) to 
    (%c10, %c10, %c10 : index, index, index) step 
    (%c1, %c1, %c1 : index, index, index) {
  // Loop body
  acc.yield
} attributes { collapse = [3] }
```

`collapse`, `gang`, `worker`, `vector`, `seq`, `independent`, `auto`,
`cache`, and `tile` operands are supported with `device_type`
information. These clauses should only be accessed through the provided
device-type-aware getter methods. When modifying these operands, the
corresponding `device_type` attributes must be updated to maintain
consistency between operands and their target device types.

The `unstructured` attribute indicates that the loops inside the OpenACC
construct contain early exits and cannot be lowered to structured MLIR
operations. When this flag is set, the acc.loop should have no induction
variables and the loop must be implemented via explicit control flow
inside its body.
"""
function loop(
    lowerbound::Vector{Value},
    upperbound::Vector{Value},
    step::Vector{Value},
    gangOperands::Vector{Value},
    workerNumOperands::Vector{Value},
    vectorOperands::Vector{Value},
    tileOperands::Vector{Value},
    cacheOperands::Vector{Value},
    privateOperands::Vector{Value},
    firstprivateOperands::Vector{Value},
    reductionOperands::Vector{Value};
    results::Vector{IR.Type},
    inclusiveUpperbound=nothing,
    collapse=nothing,
    collapseDeviceType=nothing,
    gangOperandsArgType=nothing,
    gangOperandsSegments=nothing,
    gangOperandsDeviceType=nothing,
    workerNumOperandsDeviceType=nothing,
    vectorOperandsDeviceType=nothing,
    seq=nothing,
    independent=nothing,
    auto_=nothing,
    gang=nothing,
    worker=nothing,
    vector=nothing,
    tileOperandsSegments=nothing,
    tileOperandsDeviceType=nothing,
    combined=nothing,
    unstructured=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[results...,]
    operands = Value[
        lowerbound...,
        upperbound...,
        step...,
        gangOperands...,
        workerNumOperands...,
        vectorOperands...,
        tileOperands...,
        cacheOperands...,
        privateOperands...,
        firstprivateOperands...,
        reductionOperands...,
    ]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    push!(
        attributes,
        operandsegmentsizes([
            length(lowerbound),
            length(upperbound),
            length(step),
            length(gangOperands),
            length(workerNumOperands),
            length(vectorOperands),
            length(tileOperands),
            length(cacheOperands),
            length(privateOperands),
            length(firstprivateOperands),
            length(reductionOperands),
        ]),
    )
    !isnothing(inclusiveUpperbound) &&
        push!(attributes, NamedAttribute("inclusiveUpperbound", inclusiveUpperbound))
    !isnothing(collapse) && push!(attributes, NamedAttribute("collapse", collapse))
    !isnothing(collapseDeviceType) &&
        push!(attributes, NamedAttribute("collapseDeviceType", collapseDeviceType))
    !isnothing(gangOperandsArgType) &&
        push!(attributes, NamedAttribute("gangOperandsArgType", gangOperandsArgType))
    !isnothing(gangOperandsSegments) &&
        push!(attributes, NamedAttribute("gangOperandsSegments", gangOperandsSegments))
    !isnothing(gangOperandsDeviceType) &&
        push!(attributes, NamedAttribute("gangOperandsDeviceType", gangOperandsDeviceType))
    !isnothing(workerNumOperandsDeviceType) && push!(
        attributes,
        NamedAttribute("workerNumOperandsDeviceType", workerNumOperandsDeviceType),
    )
    !isnothing(vectorOperandsDeviceType) && push!(
        attributes, NamedAttribute("vectorOperandsDeviceType", vectorOperandsDeviceType)
    )
    !isnothing(seq) && push!(attributes, NamedAttribute("seq", seq))
    !isnothing(independent) && push!(attributes, NamedAttribute("independent", independent))
    !isnothing(auto_) && push!(attributes, NamedAttribute("auto_", auto_))
    !isnothing(gang) && push!(attributes, NamedAttribute("gang", gang))
    !isnothing(worker) && push!(attributes, NamedAttribute("worker", worker))
    !isnothing(vector) && push!(attributes, NamedAttribute("vector", vector))
    !isnothing(tileOperandsSegments) &&
        push!(attributes, NamedAttribute("tileOperandsSegments", tileOperandsSegments))
    !isnothing(tileOperandsDeviceType) &&
        push!(attributes, NamedAttribute("tileOperandsDeviceType", tileOperandsDeviceType))
    !isnothing(combined) && push!(attributes, NamedAttribute("combined", combined))
    !isnothing(unstructured) &&
        push!(attributes, NamedAttribute("unstructured", unstructured))

    return IR.create_operation(
        "acc.loop",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`nocreate`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function nocreate(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.nocreate",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`on_device`

Represents a call to the OpenACC `acc_on_device` runtime function.
Returns whether the current thread is executing on the given device type.

# Example

```mlir
%host = arith.constant 1 : i32
%on_host = acc.on_device %host : i32 -> i1
```
"""
function on_device(
    deviceType::Value; result=nothing::Union{Nothing,IR.Type}, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[deviceType,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "acc.on_device",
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
`par_width`

The `acc.par_width` operation specifies the parallel width for a
given GPU parallel dimension. It is used as an input to
`acc.compute_region` to define the launch configuration.

The optional `launchArg` operand provides a known width value. When
absent, the width is unknown and must be determined later (either at
compile time by analysis or at runtime).

Examples:

```mlir
// Known width from SSA value
%w1 = acc.par_width %vector_len {par_dim = #acc.par_dim<thread_x>}

// Unknown width (to be computed later)
%w2 = acc.par_width {par_dim = #acc.par_dim<block_x>}
```
"""
function par_width(
    launchArg=nothing::Union{Nothing,Value};
    output=nothing::Union{Nothing,IR.Type},
    par_dim,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("par_dim", par_dim),]
    !isnothing(launchArg) && push!(operands, launchArg)
    !isnothing(output) && push!(op_ty_results, output)

    return IR.create_operation(
        "acc.par_width",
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
`parallel`

The \"acc.parallel\" operation represents a parallel construct block. It has
one region to be executed in parallel on the current device.

# Example

```mlir
acc.parallel num_gangs(%c10) num_workers(%c10)
    private(%c : memref<10xf32>) {
  // parallel region
}
```

`async`, `wait`, `num_gangs`, `num_workers` and `vector_length` operands are
supported with `device_type` information. They should only be accessed by
the extra provided getters. If modified, the corresponding `device_type`
attributes must be modified as well.
"""
function parallel(
    asyncOperands::Vector{Value},
    waitOperands::Vector{Value},
    numGangs::Vector{Value},
    numWorkers::Vector{Value},
    vectorLength::Vector{Value},
    ifCond=nothing::Union{Nothing,Value};
    selfCond=nothing::Union{Nothing,Value},
    reductionOperands::Vector{Value},
    privateOperands::Vector{Value},
    firstprivateOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    waitOperandsSegments=nothing,
    waitOperandsDeviceType=nothing,
    hasWaitDevnum=nothing,
    waitOnly=nothing,
    numGangsSegments=nothing,
    numGangsDeviceType=nothing,
    numWorkersDeviceType=nothing,
    vectorLengthDeviceType=nothing,
    selfAttr=nothing,
    defaultAttr=nothing,
    combined=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        asyncOperands...,
        waitOperands...,
        numGangs...,
        numWorkers...,
        vectorLength...,
        reductionOperands...,
        privateOperands...,
        firstprivateOperands...,
        dataClauseOperands...,
    ]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    !isnothing(selfCond) && push!(operands, selfCond)
    push!(
        attributes,
        operandsegmentsizes([
            length(asyncOperands),
            length(waitOperands),
            length(numGangs),
            length(numWorkers),
            length(vectorLength),
            Int(!isnothing(ifCond)),
            Int(!isnothing(selfCond)),
            length(reductionOperands),
            length(privateOperands),
            length(firstprivateOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(waitOperandsSegments) &&
        push!(attributes, NamedAttribute("waitOperandsSegments", waitOperandsSegments))
    !isnothing(waitOperandsDeviceType) &&
        push!(attributes, NamedAttribute("waitOperandsDeviceType", waitOperandsDeviceType))
    !isnothing(hasWaitDevnum) &&
        push!(attributes, NamedAttribute("hasWaitDevnum", hasWaitDevnum))
    !isnothing(waitOnly) && push!(attributes, NamedAttribute("waitOnly", waitOnly))
    !isnothing(numGangsSegments) &&
        push!(attributes, NamedAttribute("numGangsSegments", numGangsSegments))
    !isnothing(numGangsDeviceType) &&
        push!(attributes, NamedAttribute("numGangsDeviceType", numGangsDeviceType))
    !isnothing(numWorkersDeviceType) &&
        push!(attributes, NamedAttribute("numWorkersDeviceType", numWorkersDeviceType))
    !isnothing(vectorLengthDeviceType) &&
        push!(attributes, NamedAttribute("vectorLengthDeviceType", vectorLengthDeviceType))
    !isnothing(selfAttr) && push!(attributes, NamedAttribute("selfAttr", selfAttr))
    !isnothing(defaultAttr) && push!(attributes, NamedAttribute("defaultAttr", defaultAttr))
    !isnothing(combined) && push!(attributes, NamedAttribute("combined", combined))

    return IR.create_operation(
        "acc.parallel",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`predicate_region`

Groups statements within an `acc.compute_region` that sit at an
intermediate point in a loop nest (outside a partitioned loop body,
between or around nested loops). This grouping marks code whose execution
scope differs from that of surrounding partitioned loops, so predication
and synchronization can be applied correctly during lowering. Corresponds
to OpenACC single or redundant execution at nest transitions.

# Example
```mlir
// !\$acc parallel num_gangs(NG) vector_length(VL)
// !\$acc loop gang
//   !\$acc atomic update
//   !\$acc loop vector
//     !\$acc atomic update
%w_gang = acc.par_width %cNG {par_dim = #acc.par_dim<block_x>}
%w_vector = acc.par_width %cVL {par_dim = #acc.par_dim<thread_x>}
acc.compute_region launch(%ng = %w_gang, %vl = %w_vector)
    ins(%arg_c1 = %c1, %arg_c2 = %c2) : (memref<i32>, memref<i32>) {
  scf.parallel (%i) = (%c1) to (%cN) step (%c1) {
    acc.predicate_region {
      acc.atomic.update %arg_c1 : memref<i32> {
      ^bb0(%old: i32):
        %one = arith.constant 1 : i32
        %sum = arith.addi %old, %one : i32
        acc.yield %sum : i32
      }
    }
    scf.parallel (%j) = (%c1) to (%cN) step (%c1) {
      acc.atomic.update %arg_c2 : memref<i32> {
      ^bb0(%old: i32):
        %one = arith.constant 1 : i32
        %sum = arith.addi %old, %one : i32
        acc.yield %sum : i32
      }
      scf.reduce
    } {acc.par_dims = #acc<par_dims[thread_x]>}
    scf.reduce
  } {acc.par_dims = #acc<par_dims[block_x]>}
  acc.yield
} {origin = \"acc.parallel\"}
```
"""
function predicate_region(; region::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.predicate_region",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`present`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function present(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.present",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`private_local`

Given a value of type `acc.private_type<T>`, materializes the underlying
storage (typically a `memref`) for the current thread / iteration. Which
slice of the privatized allocation is selected is determined by surrounding
parallelism assigned in the context.

The result type is usually `T` (often a `memref` that matches the logical
storage type). The result may instead use a different surface type that
still aliases the same underlying storage as `T`; in that case passes that
consume this operation must treat the handle type and the result type as
describing the same storage layout.
"""
function private_local(privatized::Value; output::IR.Type, location=Location())
    op_ty_results = IR.Type[output,]
    operands = Value[privatized,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.private_local",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`private`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function private(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.private",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`private_recipe`

Declares an OpenACC privatization recipe. The operation requires one
mandatory and one optional region.

  1. The initializer region specifies how to allocate and initialize a new
     private value. For example in Fortran, a derived-type might have a
     default initialization. The region has an argument that contains the
     original value that needs to be privatized, followed by bounds arguments
     (if any) in order from innermost to outermost dimension. The region
     must yield the privatized copy.
  2. The destroy region specifies how to destruct the value when it reaches
     its end of life. It takes the original value, the privatized value, and
     bounds arguments (if any) in the same order as the init region.

A single privatization recipe can be used for multiple operand if they have
the same type and do not require a specific default initialization.

# Example

```mlir
acc.private.recipe @privatization_memref : memref<10x20xf32> init {
^bb0(%original: memref<10x20xf32>):
  // init region contains a sequence of operations to create and
  // initialize the copy. It yields the privatized copy.
  %alloca = memref.alloca() : memref<10x20xf32>
  acc.yield %alloca : memref<10x20xf32>
} destroy {
^bb0(%original: memref<10x20xf32>, %privatized: memref<10x20xf32>):
  // destroy region is empty since alloca is automatically cleaned up
  acc.terminator
}

// Example with bounds for array slicing:
acc.private.recipe @privatization_slice : memref<10x20xf32> init {
^bb0(%original: memref<10x20xf32>, %bounds_inner: !acc.data_bounds_ty, %bounds_outer: !acc.data_bounds_ty):
  // Extract bounds and create appropriately sized allocation
  %extent_inner = acc.get_extent %bounds_inner : (!acc.data_bounds_ty) -> index
  %extent_outer = acc.get_extent %bounds_outer : (!acc.data_bounds_ty) -> index
  %slice_alloc = memref.alloca(%extent_outer, %extent_inner) : memref<?x?xf32>
  // ... base pointer adjustment logic ...
  acc.yield %result : memref<10x20xf32>
} destroy {
^bb0(%original: memref<10x20xf32>, %privatized: memref<10x20xf32>, %bounds_inner: !acc.data_bounds_ty, %bounds_outer: !acc.data_bounds_ty):
  // Cleanup is automatic for alloca-based allocations
  acc.terminator
}

// The privatization symbol is then used in the corresponding operation.
acc.parallel private(@privatization_memref -> %a : memref<10x20xf32>) {
}
```
"""
function private_recipe(;
    sym_name, type, initRegion::Region, destroyRegion::Region, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[initRegion, destroyRegion]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("type", type)
    ]

    return IR.create_operation(
        "acc.private.recipe",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`privatize`

Introduces a privatization handle for storage that varies across the active
parallel dimensions (for example OpenACC `private` / `firstprivate` after
recipe materialization). The handle type is `acc.private_type<T>` where
`T` is the logical storage type (commonly a `memref`).

Optional `index` operands supply dynamic sizes when the privatized shape
depends on SSA values (for example `memref<?xi32>` row lengths).

The optional `acc.par_dims` attribute records which GPU parallel dimensions
participate in the privatization.
"""
function privatize(
    dynamicSizes::Vector{Value}; result::IR.Type, par_dims=nothing, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[dynamicSizes...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(par_dims) && push!(attributes, NamedAttribute("par_dims", par_dims))

    return IR.create_operation(
        "acc.privatize",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduction_accumulate_array`

Accumulates elements of an array across the specified parallel dimension 
given an acc.bounds op.
"""
function reduction_accumulate_array(
    memref::Value, bounds::Value; reductionOperator, par_dims, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[memref, bounds]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("reductionOperator", reductionOperator),
        NamedAttribute("par_dims", par_dims),
    ]

    return IR.create_operation(
        "acc.reduction_accumulate_array",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduction_accumulate`

Accumulates a scalar SSA value into a pointer-like reduction variable.

# Example
```mlir
%private = memref.alloca() {acc.par_dims = #acc<par_dims[thread_x]>} : memref<i32>
memref.store %c0, %private[] : memref<i32>
%partial = scf.parallel (%iv) = (%c0) to (%cN) step (%c1) init (%c0) -> i32 {
  %v = memref.load %data[%iv] : memref<Nxi32>
  scf.reduce(%v : i32) {
  ^bb0(%lhs: i32, %rhs: i32):
    %sum = arith.addi %lhs, %rhs : i32
    scf.reduce.return %sum : i32
  }
} {acc.par_dims = #acc<par_dims[thread_x]>}
acc.reduction_accumulate %partial to %private <add>
    : i32 -> memref<i32> {par_dims = #acc<par_dims[thread_x]>}
acc.reduction_combine %private into %shared <add> : memref<i32>
    {acc.par_dims = #acc<par_dims[thread_x]>}
```
"""
function reduction_accumulate(
    value::Value, memref::Value; reductionOperator, par_dims, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[value, memref]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("reductionOperator", reductionOperator),
        NamedAttribute("par_dims", par_dims),
    ]

    return IR.create_operation(
        "acc.reduction_accumulate",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduction_combine`

This operation is a composite to do a typical update of a reduction
variable. The intention of this operator is to facilitate codegen
decisions (such as generate an atomic update). E.g.

```
  acc.reduction_combine %src into %dest <addi> : memref<i32>
```

Might lower to something similar to

```
  %loadSrc = memref.load %src[] : memref<i32>
  %loadDest = memref.load %dest[] : memref<i32>
  %combine = arith.addi %loadSrc, %loadDest : i32
  memref.store %combine, %dest[] : memref<i32>
```

The \$destMemref operand is a \"pointer\" to the original reduction 
variable (typically shared). The \$srcMemref operand is a \"pointer\"
to the partial sum of the reduction (typically private).

The \$kind is the OpenACC reduction operator that determines how to 
accumulate the two values.
"""
function reduction_combine(
    destMemref::Value, srcMemref::Value; reductionOperator, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[destMemref, srcMemref]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("reductionOperator", reductionOperator),]

    return IR.create_operation(
        "acc.reduction_combine",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduction_combine_region`

This operation provides materialized reduction combine code from an
OpenACC reduction recipe. The region takes the partially reduced value(s)
from the private reduction variable and combines them with the current
value(s) in the original/shared reduction variable. The region is
terminated by `acc.yield` with no operands.

The destVar operand is the original/shared reduction variable.
The srcVar operand is typically the result of acc.reduction_init.
"""
function reduction_combine_region(
    destVar::Value, srcVar::Value; region::Region, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[destVar, srcVar]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.reduction_combine_region",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduction_init`

This operation provides materialized allocation and initialization for a
private reduction variable from an OpenACC reduction recipe. The region
contains the recipe\'s init code and must yield a single value (the private
reduction storage) via `acc.yield`.

The var operand is the original/shared reduction variable. The
reduction_operator specifies the reduction kind (e.g. add, mul).
"""
function reduction_init(
    var::Value;
    result=nothing::Union{Nothing,IR.Type},
    reductionOperator,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[var,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("reductionOperator", reductionOperator),]
    !isnothing(result) && push!(op_ty_results, result)

    return IR.create_operation(
        "acc.reduction_init",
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
`reduction`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function reduction(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.reduction",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`reduction_recipe`

Declares an OpenACC reduction recipe. The operation requires two
mandatory regions and one optional region.

  1. The initializer region specifies how to initialize the local reduction
     value. The region has a first argument that contains the original value
     that needs to be reduced, followed by bounds arguments (if any) in order
     from innermost to outermost dimension. It is expected to `acc.yield` the
     initialized reduction value.
  2. The combiner region contains a sequence of operations to combine two
     values of the reduction type into one. It has the first reduction value,
     the second reduction value, followed by bounds arguments (if any) in the
     same order. It is expected to `acc.yield` the combined value.
  3. The optional destroy region specifies how to destruct the value when it
     reaches its end of life. It takes the original value, the reduction value,
     and bounds arguments (if any) in the same order.

# Example

```mlir
acc.reduction.recipe @reduction_add_memref : memref<10x20xf32> reduction_operator<add> init {
^bb0(%original: memref<10x20xf32>):
  // init region contains a sequence of operations to initialize the local
  // reduction value as specified in 2.5.15
  %alloca = memref.alloca() : memref<10x20xf32>
  %cst = arith.constant 0.0 : f32
  linalg.fill ins(%cst : f32) outs(%alloca : memref<10x20xf32>)
  acc.yield %alloca : memref<10x20xf32>
} combiner {
^bb0(%lhs: memref<10x20xf32>, %rhs: memref<10x20xf32>):
  // combiner region contains a sequence of operations to combine
  // two values into one.
  linalg.add ins(%lhs, %rhs : memref<10x20xf32>, memref<10x20xf32>)
             outs(%lhs : memref<10x20xf32>)
  acc.yield %lhs : memref<10x20xf32>
} destroy {
^bb0(%original: memref<10x20xf32>, %reduction: memref<10x20xf32>):
  // destroy region is empty since alloca is automatically cleaned up
  acc.terminator
}

// Example with bounds for array slicing:
acc.reduction.recipe @reduction_add_slice : memref<10x20xf32> reduction_operator<add> init {
^bb0(%original: memref<10x20xf32>, %bounds_inner: !acc.data_bounds_ty, %bounds_outer: !acc.data_bounds_ty):
  // Extract bounds and create appropriately sized allocation
  %extent_inner = acc.get_extent %bounds_inner : (!acc.data_bounds_ty) -> index
  %extent_outer = acc.get_extent %bounds_outer : (!acc.data_bounds_ty) -> index
  %slice_alloc = memref.alloca(%extent_outer, %extent_inner) : memref<?x?xf32>
  %cst = arith.constant 0.0 : f32
  linalg.fill ins(%cst : f32) outs(%slice_alloc : memref<?x?xf32>)
  // ... base pointer adjustment logic ...
  acc.yield %result : memref<10x20xf32>
} combiner {
^bb0(%lhs: memref<10x20xf32>, %rhs: memref<10x20xf32>, %bounds_inner: !acc.data_bounds_ty, %bounds_outer: !acc.data_bounds_ty):
  // Extract bounds to operate only on the slice portion
  %lb_inner = acc.get_lowerbound %bounds_inner : (!acc.data_bounds_ty) -> index
  %lb_outer = acc.get_lowerbound %bounds_outer : (!acc.data_bounds_ty) -> index
  %extent_inner = acc.get_extent %bounds_inner : (!acc.data_bounds_ty) -> index
  %extent_outer = acc.get_extent %bounds_outer : (!acc.data_bounds_ty) -> index

  // Create subviews to access only the slice portions
  %lhs_slice = memref.subview %lhs[%lb_outer, %lb_inner][%extent_outer, %extent_inner][1, 1]
    : memref<10x20xf32> to memref<?x?xf32, strided<[20, 1], offset: ?>>
  %rhs_slice = memref.subview %rhs[%lb_outer, %lb_inner][%extent_outer, %extent_inner][1, 1]
    : memref<10x20xf32> to memref<?x?xf32, strided<[20, 1], offset: ?>>

  // Combine only the slice portions
  linalg.add ins(%lhs_slice, %rhs_slice : memref<?x?xf32, strided<[20, 1], offset: ?>>, memref<?x?xf32, strided<[20, 1], offset: ?>>)
             outs(%lhs_slice : memref<?x?xf32, strided<[20, 1], offset: ?>>)
  acc.yield %lhs : memref<10x20xf32>
}

// The reduction symbol is then used in the corresponding operation.
acc.parallel reduction(@reduction_add_memref -> %a : memref<10x20xf32>) {
}
```

The following table lists the valid operators and the initialization values
according to OpenACC 3.3:

|------------------------------------------------|
|        C/C++          |        Fortran         |
|-----------------------|------------------------|
| operator | init value | operator | init value  |
|     +    |      0     |     +    |      0      |
|     *    |      1     |     *    |      1      |
|    max   |    least   |    max   |    least    |
|    min   |   largest  |    min   |   largest   |
|     &    |     ~0     |   iand   | all bits on |
|     |    |      0     |    ior   |      0      |
|     ^    |      0     |   ieor   |      0      |
|    &&    |      1     |   .and.  |    .true.   |
|    ||    |      0     |    .or.  |   .false.   |
|          |            |   .eqv.  |    .true.   |
|          |            |  .neqv.  |   .false.   |
-------------------------------------------------|
"""
function reduction_recipe(;
    sym_name,
    type,
    reductionOperator,
    initRegion::Region,
    combinerRegion::Region,
    destroyRegion::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[initRegion, combinerRegion, destroyRegion]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name),
        NamedAttribute("type", type),
        NamedAttribute("reductionOperator", reductionOperator),
    ]

    return IR.create_operation(
        "acc.reduction.recipe",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`routine`

The `acc.routine` operation is used to capture the clauses of acc
routine directive, including the associated function name. The associated
function keeps track of its corresponding routine declaration through
the `RoutineInfoAttr`.

# Example

```mlir
func.func @acc_func(%a : i64) -> () attributes 
    {acc.routine_info = #acc.routine_info<[@acc_func_rout1]>} {
  return
}
acc.routine @acc_func_rout1 func(@acc_func) gang
```

`bind`, `gang`, `worker`, `vector` and `seq` operands are supported with
`device_type` information. They should only be accessed by the extra
provided getters. If modified, the corresponding `device_type` attributes
must be modified as well.
"""
function routine(;
    sym_name,
    func_name,
    bindIdName=nothing,
    bindStrName=nothing,
    bindIdNameDeviceType=nothing,
    bindStrNameDeviceType=nothing,
    worker=nothing,
    vector=nothing,
    seq=nothing,
    nohost=nothing,
    implicit=nothing,
    gang=nothing,
    gangDim=nothing,
    gangDimDeviceType=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("func_name", func_name)
    ]
    !isnothing(bindIdName) && push!(attributes, NamedAttribute("bindIdName", bindIdName))
    !isnothing(bindStrName) && push!(attributes, NamedAttribute("bindStrName", bindStrName))
    !isnothing(bindIdNameDeviceType) &&
        push!(attributes, NamedAttribute("bindIdNameDeviceType", bindIdNameDeviceType))
    !isnothing(bindStrNameDeviceType) &&
        push!(attributes, NamedAttribute("bindStrNameDeviceType", bindStrNameDeviceType))
    !isnothing(worker) && push!(attributes, NamedAttribute("worker", worker))
    !isnothing(vector) && push!(attributes, NamedAttribute("vector", vector))
    !isnothing(seq) && push!(attributes, NamedAttribute("seq", seq))
    !isnothing(nohost) && push!(attributes, NamedAttribute("nohost", nohost))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(gang) && push!(attributes, NamedAttribute("gang", gang))
    !isnothing(gangDim) && push!(attributes, NamedAttribute("gangDim", gangDim))
    !isnothing(gangDimDeviceType) &&
        push!(attributes, NamedAttribute("gangDimDeviceType", gangDimDeviceType))

    return IR.create_operation(
        "acc.routine",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`serial`

The \"acc.serial\" operation represents a serial construct block. It has
one region to be executed in serial on the current device.

# Example

```mlir
acc.serial private(%c : memref<10xf32>) {
  // serial region
}
```

`async` and `wait` operands are supported with `device_type` information.
They should only be accessed by the extra provided getters. If modified,
the corresponding `device_type` attributes must be modified as well.
"""
function serial(
    asyncOperands::Vector{Value},
    waitOperands::Vector{Value},
    ifCond=nothing::Union{Nothing,Value};
    selfCond=nothing::Union{Nothing,Value},
    reductionOperands::Vector{Value},
    privateOperands::Vector{Value},
    firstprivateOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    waitOperandsSegments=nothing,
    waitOperandsDeviceType=nothing,
    hasWaitDevnum=nothing,
    waitOnly=nothing,
    selfAttr=nothing,
    defaultAttr=nothing,
    combined=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[
        asyncOperands...,
        waitOperands...,
        reductionOperands...,
        privateOperands...,
        firstprivateOperands...,
        dataClauseOperands...,
    ]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    !isnothing(selfCond) && push!(operands, selfCond)
    push!(
        attributes,
        operandsegmentsizes([
            length(asyncOperands),
            length(waitOperands),
            Int(!isnothing(ifCond)),
            Int(!isnothing(selfCond)),
            length(reductionOperands),
            length(privateOperands),
            length(firstprivateOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(waitOperandsSegments) &&
        push!(attributes, NamedAttribute("waitOperandsSegments", waitOperandsSegments))
    !isnothing(waitOperandsDeviceType) &&
        push!(attributes, NamedAttribute("waitOperandsDeviceType", waitOperandsDeviceType))
    !isnothing(hasWaitDevnum) &&
        push!(attributes, NamedAttribute("hasWaitDevnum", hasWaitDevnum))
    !isnothing(waitOnly) && push!(attributes, NamedAttribute("waitOnly", waitOnly))
    !isnothing(selfAttr) && push!(attributes, NamedAttribute("selfAttr", selfAttr))
    !isnothing(defaultAttr) && push!(attributes, NamedAttribute("defaultAttr", defaultAttr))
    !isnothing(combined) && push!(attributes, NamedAttribute("combined", combined))

    return IR.create_operation(
        "acc.serial",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`set`

The \"acc.set\" operation represents the OpenACC set directive.

# Example

```mlir
acc.set device_num(%dev1 : i32)
```
"""
function set(
    defaultAsync=nothing::Union{Nothing,Value};
    deviceNum=nothing::Union{Nothing,Value},
    ifCond=nothing::Union{Nothing,Value},
    device_type=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(defaultAsync) && push!(operands, defaultAsync)
    !isnothing(deviceNum) && push!(operands, deviceNum)
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([
            Int(!isnothing(defaultAsync)),
            Int(!isnothing(deviceNum)),
            Int(!isnothing(ifCond)),
        ]),
    )
    !isnothing(device_type) && push!(attributes, NamedAttribute("device_type", device_type))

    return IR.create_operation(
        "acc.set",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`shutdown`

The \"acc.shutdown\" operation represents the OpenACC shutdown executable
directive.

# Example

```mlir
acc.shutdown
acc.shutdown device_num(%dev1 : i32)
```
"""
function shutdown(
    deviceNum=nothing::Union{Nothing,Value};
    ifCond=nothing::Union{Nothing,Value},
    device_types=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(deviceNum) && push!(operands, deviceNum)
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([Int(!isnothing(deviceNum)), Int(!isnothing(ifCond))]),
    )
    !isnothing(device_types) &&
        push!(attributes, NamedAttribute("device_types", device_types))

    return IR.create_operation(
        "acc.shutdown",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`terminator`

A terminator operation for regions that appear in the body of OpenACC
operation. Generic OpenACC construct regions are not expected to return any
value so the terminator takes no operands. The terminator op returns control
to the enclosing op.
"""
function terminator(; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.terminator",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`unwrap_private`

Converts a privatization handle (`acc.private_type<T>`) to a pointer-like
view of the underlying private storage.
"""
function unwrap_private(handle::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[handle,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.unwrap_private",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`update_device`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function update_device(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.update_device",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`update_host`
- `varPtr`: The address of variable to copy back to.
    - `accVar`: The acc variable. This is the link from the data-entry
    operation used.
    - `bounds`: Used when copying just slice of array or array\'s bounds are not
    encoded in type. They are in rank order where rank 0 is inner-most dimension.
    - `asyncOperands` and `asyncOperandsDeviceType`:
    pair-wise lists of the async clause values associated with device_type\'s.
    - `asyncOnly`: a list of device_type\'s for which async clause
    does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
    - `dataClause`: Keeps track of the data clause the user used. This is because
    the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
    `acc.copyin` and `acc.copyout` operations, but both have dataClause that
    specifies `acc_copy` in this field.
    - `structured`: Flag to note whether this is associated with structured region
    (parallel, kernels, data) or unstructured (enter data, exit data). This is
    important due to spec specifically calling out structured and dynamic reference
    counters (2.6.7).
    - `implicit`: Whether this is an implicitly generated operation, such as copies
    done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
    - `modifiers`: Keeps track of the data clause modifiers (eg zero, always, etc)
    - `name`: Holds the name of variable as specified in user clause (including bounds).

    The async values attached to the data exit operation imply that the data
    action applies to all device types specified by the device_type clauses
    using the activity queues on these devices as defined by the async values.
"""
function update_host(
    accVar::Value,
    var::Value,
    bounds::Vector{Value},
    asyncOperands::Vector{Value};
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[accVar, var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    push!(attributes, operandsegmentsizes([1, 1, length(bounds), length(asyncOperands)]))
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))

    return IR.create_operation(
        "acc.update_host",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`update`

The `acc.update` operation represents the OpenACC update executable
directive.
As host and self clauses are synonyms, any operands for host and self are
add to \$hostOperands.

# Example

```mlir
acc.update device(%d1 : memref<10xf32>) attributes {async}
```

`async` and `wait` operands are supported with `device_type` information.
They should only be accessed by the extra provided getters. If modified,
the corresponding `device_type` attributes must be modified as well.
"""
function update(
    ifCond=nothing::Union{Nothing,Value};
    asyncOperands::Vector{Value},
    waitOperands::Vector{Value},
    dataClauseOperands::Vector{Value},
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    waitOperandsSegments=nothing,
    waitOperandsDeviceType=nothing,
    hasWaitDevnum=nothing,
    waitOnly=nothing,
    ifPresent=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[asyncOperands..., waitOperands..., dataClauseOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([
            Int(!isnothing(ifCond)),
            length(asyncOperands),
            length(waitOperands),
            length(dataClauseOperands),
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(waitOperandsSegments) &&
        push!(attributes, NamedAttribute("waitOperandsSegments", waitOperandsSegments))
    !isnothing(waitOperandsDeviceType) &&
        push!(attributes, NamedAttribute("waitOperandsDeviceType", waitOperandsDeviceType))
    !isnothing(hasWaitDevnum) &&
        push!(attributes, NamedAttribute("hasWaitDevnum", hasWaitDevnum))
    !isnothing(waitOnly) && push!(attributes, NamedAttribute("waitOnly", waitOnly))
    !isnothing(ifPresent) && push!(attributes, NamedAttribute("ifPresent", ifPresent))

    return IR.create_operation(
        "acc.update",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`use_device`

Description of arguments:
- `var`: The variable to copy. Must be either `MappableType` or
`PointerLikeType`.
- `varType`: The type of the variable that is being copied. When `var` is
a `MappableType`, this matches the type of `var`. When `var` is a
`PointerLikeType`, this type holds information about the target of the
pointer.
- `varPtrPtr`: Specifies the address of the address of `var` - only used
when the variable copied is a field in a struct. This is important for
OpenACC due to implicit attach semantics on data clauses (2.6.4).
- `bounds`: Used when copying just slice of array or array\'s bounds are not
encoded in type. They are in rank order where rank 0 is inner-most dimension.
- `asyncOperands` and `asyncOperandsDeviceType`:
pair-wise lists of the async clause values associated with device_type\'s.
- `asyncOnly`: a list of device_type\'s for which async clause
does not specify a value (default is acc_async_noval - OpenACC 3.3 2.16.1).
- `dataClause`: Keeps track of the data clause the user used. This is because
the acc operations are decomposed. So a \'copy\' clause is decomposed to both 
`acc.copyin` and `acc.copyout` operations, but both have dataClause that
specifies `acc_copy` in this field.
- `structured`: Flag to note whether this is associated with structured region
(parallel, kernels, data) or unstructured (enter data, exit data). This is
important due to spec specifically calling out structured and dynamic reference
counters (2.6.7).
- `implicit`: Whether this is an implicitly generated operation, such as copies
done to satisfy \"Variables with Implicitly Determined Data Attributes\" in 2.6.2.
- `modifiers`: Keeps track of the data clause modifiers (eg zero, readonly, etc)
- `name`: Holds the name of variable as specified in user clause (including bounds).

The async values attached to the data entry operation imply that the data
action applies to all device types specified by the device_type clauses
using the activity queues on these devices as defined by the async values.
"""
function use_device(
    var::Value,
    varPtrPtr=nothing::Union{Nothing,Value};
    bounds::Vector{Value},
    asyncOperands::Vector{Value},
    accVar::IR.Type,
    varType,
    asyncOperandsDeviceType=nothing,
    asyncOnly=nothing,
    dataClause=nothing,
    structured=nothing,
    implicit=nothing,
    modifiers=nothing,
    name=nothing,
    recipe=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[accVar,]
    operands = Value[var, bounds..., asyncOperands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("varType", varType),]
    !isnothing(varPtrPtr) && push!(operands, varPtrPtr)
    push!(
        attributes,
        operandsegmentsizes([
            1, Int(!isnothing(varPtrPtr)), length(bounds), length(asyncOperands)
        ]),
    )
    !isnothing(asyncOperandsDeviceType) && push!(
        attributes, NamedAttribute("asyncOperandsDeviceType", asyncOperandsDeviceType)
    )
    !isnothing(asyncOnly) && push!(attributes, NamedAttribute("asyncOnly", asyncOnly))
    !isnothing(dataClause) && push!(attributes, NamedAttribute("dataClause", dataClause))
    !isnothing(structured) && push!(attributes, NamedAttribute("structured", structured))
    !isnothing(implicit) && push!(attributes, NamedAttribute("implicit", implicit))
    !isnothing(modifiers) && push!(attributes, NamedAttribute("modifiers", modifiers))
    !isnothing(name) && push!(attributes, NamedAttribute("name", name))
    !isnothing(recipe) && push!(attributes, NamedAttribute("recipe", recipe))

    return IR.create_operation(
        "acc.use_device",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`wait`

The \"acc.wait\" operation represents the OpenACC wait executable
directive.

# Example

```mlir
acc.wait(%value1: index)
acc.wait() async(%async1: i32)
```

acc.wait does not implement MemoryEffects interface,
so it affects all the resources. This is conservatively
correct. More precise modelling of the memory effects
seems to be impossible without the whole program analysis.
"""
function wait(
    waitOperands::Vector{Value},
    asyncOperand=nothing::Union{Nothing,Value};
    waitDevnum=nothing::Union{Nothing,Value},
    ifCond=nothing::Union{Nothing,Value},
    async=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[waitOperands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(asyncOperand) && push!(operands, asyncOperand)
    !isnothing(waitDevnum) && push!(operands, waitDevnum)
    !isnothing(ifCond) && push!(operands, ifCond)
    push!(
        attributes,
        operandsegmentsizes([
            length(waitOperands),
            Int(!isnothing(asyncOperand)),
            Int(!isnothing(waitDevnum)),
            Int(!isnothing(ifCond)),
        ]),
    )
    !isnothing(async) && push!(attributes, NamedAttribute("async", async))

    return IR.create_operation(
        "acc.wait",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`yield`

`acc.yield` is a special terminator operation for block inside regions in
various acc ops (including parallel, loop, atomic.update). It returns values
to the immediately enclosing acc op.
"""
function yield(operands::Vector{Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[operands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "acc.yield",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end
end # acc
