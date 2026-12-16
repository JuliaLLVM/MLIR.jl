module emitc

import ...IR:
    IR, NamedAttribute, Value, Location, Block, Region, Attribute, context, IndexType
import ..Dialects: operandsegmentsizes, resultsegmentsizes

"""
`add`

With the `emitc.add` operation the arithmetic operator + (addition) can
be applied.

# Example

```mlir
// Custom form of the addition operation.
%0 = emitc.add %arg0, %arg1 : (i32, i32) -> i32
%1 = emitc.add %arg2, %arg3 : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
```
```c++
// Code emitted for the operations above.
int32_t v5 = v1 + v2;
float* v6 = v3 + v4;
```
"""
function add(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.add",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`address_of`

This operation models the C & (address of) operator for a single operand,
which must be an emitc.lvalue, and returns an emitc pointer to its location.

# Example

```mlir
// Custom form of applying the & operator.
%0 = emitc.address_of %arg0 : (!emitc.lvalue<i32>) -> !emitc.ptr<i32>
```
"""
function address_of(reference::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[reference,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.address_of",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`assign`

The `emitc.assign` operation stores an SSA value to the location designated by an
EmitC variable. This operation doesn\'t return any value. The assigned value
must be of the same type as the variable being assigned. The operation is
emitted as a C/C++ \'=\' operator.

# Example

```mlir
// Integer variable
%0 = \"emitc.variable\"(){value = 42 : i32} : () -> !emitc.lvalue<i32>
%1 = emitc.call_opaque \"foo\"() : () -> (i32)

// Assign emitted as `... = ...;`
\"emitc.assign\"(%0, %1) : (!emitc.lvalue<i32>, i32) -> ()
```
"""
function assign(var::Value, value::Value; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[var, value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.assign",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bitwise_and`

With the `emitc.bitwise_and` operation the bitwise operator & (and) can
be applied.

# Example

```mlir
%0 = emitc.bitwise_and %arg0, %arg1 : (i32, i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v3 = v1 & v2;
```
"""
function bitwise_and(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.bitwise_and",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bitwise_left_shift`

With the `emitc.bitwise_left_shift` operation the bitwise operator <<
(left shift) can be applied.

# Example

```mlir
%0 = emitc.bitwise_left_shift %arg0, %arg1 : (i32, i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v3 = v1 << v2;
```
"""
function bitwise_left_shift(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.bitwise_left_shift",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bitwise_not`

With the `emitc.bitwise_not` operation the bitwise operator ~ (not) can
be applied.

# Example

```mlir
%0 = emitc.bitwise_not %arg0 : (i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v2 = ~v1;
```
"""
function bitwise_not(operand_0::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.bitwise_not",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bitwise_or`

With the `emitc.bitwise_or` operation the bitwise operator | (or)
can be applied.

# Example

```mlir
%0 = emitc.bitwise_or %arg0, %arg1 : (i32, i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v3 = v1 | v2;
```
"""
function bitwise_or(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.bitwise_or",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bitwise_right_shift`

With the `emitc.bitwise_right_shift` operation the bitwise operator >>
(right shift) can be applied.

# Example

```mlir
%0 = emitc.bitwise_right_shift %arg0, %arg1 : (i32, i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v3 = v1 >> v2;
```
"""
function bitwise_right_shift(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.bitwise_right_shift",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`bitwise_xor`

With the `emitc.bitwise_xor` operation the bitwise operator ^ (xor)
can be applied.

# Example

```mlir
%0 = emitc.bitwise_xor %arg0, %arg1 : (i32, i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v3 = v1 ^ v2;
```
"""
function bitwise_xor(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.bitwise_xor",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`call`

The `emitc.call` operation represents a direct call to an `emitc.func`
that is within the same symbol scope as the call. The operands and result type
of the call must match the specified function type. The callee is encoded as a
symbol reference attribute named \"callee\".

# Example

```mlir
%2 = emitc.call @my_add(%0, %1) : (f32, f32) -> f32
```
"""
function call(
    operands::Vector{Value};
    result_0::Vector{IR.Type},
    callee,
    arg_attrs=nothing,
    res_attrs=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[operands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("callee", callee),]
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))

    return IR.create_operation(
        "emitc.call",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`call_opaque`

The `emitc.call_opaque` operation represents a C++ function call. The callee
can be an arbitrary non-empty string. The call allows specifying order
of operands and attributes in the call as follows:

- integer value of index type refers to an operand;
- attribute which will get lowered to constant value in call;

# Example

```mlir
// Custom form defining a call to `foo()`.
%0 = emitc.call_opaque \"foo\" () : () -> i32

// Generic form of the same operation.
%0 = \"emitc.call_opaque\"() {callee = \"foo\"} : () -> i32
```
"""
function call_opaque(
    arg_operands::Vector{Value};
    result_0::Vector{IR.Type},
    callee,
    args=nothing,
    template_args=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[arg_operands...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("callee", callee),]
    !isnothing(args) && push!(attributes, NamedAttribute("args", args))
    !isnothing(template_args) &&
        push!(attributes, NamedAttribute("template_args", template_args))

    return IR.create_operation(
        "emitc.call_opaque",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cast`

The `emitc.cast` operation performs an explicit type conversion and is emitted
as a C-style cast expression. It can be applied to integer, float, index
and EmitC types.

# Example

```mlir
// Cast from `int32_t` to `float`
%0 = emitc.cast %arg0: i32 to f32

// Cast from `void` to `int32_t` pointer
%1 = emitc.cast %arg1 :
    !emitc.ptr<!emitc.opaque<\"void\">> to !emitc.ptr<i32>
```

In general, C++ cast expressions cannot always be assumed to be pure:
they may invoke user-defined conversions or be affected by floating-point
environment settings. However, in many practical cases, such as integer
casts without operator overloading, the cast is pure and can be treated as
speculatable and side-effect-free. For such cases, the `pure` attribute
may be used.

When `pure` attribute is set, `getSpeculatability()` returns `Speculatable`
and `getEffects()` reports no effects. It is UB if the `pure` attribute is
set and the actual conversion is not pure, e.g. when the user-defined
conversion has memory effects.
"""
function cast(source::Value; dest::IR.Type, pure=nothing, location=Location())
    op_ty_results = IR.Type[dest,]
    operands = Value[source,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(pure) && push!(attributes, NamedAttribute("pure", pure))

    return IR.create_operation(
        "emitc.cast",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`class`

The `emitc.class` operation defines a C++ class, acting as a container
for its data fields (`emitc.field`) and methods (`emitc.func`).
It creates a distinct scope, isolating its contents from the surrounding
MLIR region, similar to how C++ classes encapsulate their internals.

# Example

```mlir
emitc.class @modelClass {
  emitc.field @fieldName0 : !emitc.array<1xf32> = {emitc.opaque = \"input_tensor\"}
  emitc.func @execute() {
    %0 = \"emitc.constant\"() <{value = 0 : index}> : () -> !emitc.size_t
    %1 = get_field @fieldName0 : !emitc.array<1xf32>
    %2 = subscript %1[%0] : (!emitc.array<1xf32>, !emitc.size_t) -> !emitc.lvalue<f32>
    return
  }
}
// Class with a final specifer
emitc.class final @modelClass {
  emitc.field @fieldName0 : !emitc.array<1xf32> = {emitc.opaque = \"input_tensor\"}
  emitc.func @execute() {
    %0 = \"emitc.constant\"() <{value = 0 : index}> : () -> !emitc.size_t
    %1 = get_field @fieldName0 : !emitc.array<1xf32>
    %2 = subscript %1[%0] : (!emitc.array<1xf32>, !emitc.size_t) -> !emitc.lvalue<f32>
    return
  }
}
```
"""
function class(;
    sym_name, final_specifier=nothing, class_type=nothing, body::Region, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[body,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sym_name", sym_name),]
    !isnothing(final_specifier) &&
        push!(attributes, NamedAttribute("final_specifier", final_specifier))
    !isnothing(class_type) && push!(attributes, NamedAttribute("class_type", class_type))

    return IR.create_operation(
        "emitc.class",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`cmp`

With the `emitc.cmp` operation the comparison operators ==, !=, <, <=, >, >=, <=>
can be applied.

Its first argument is an attribute that defines the comparison operator:

- equal to (mnemonic: `\"eq\"`; integer value: `0`)
- not equal to (mnemonic: `\"ne\"`; integer value: `1`)
- less than (mnemonic: `\"lt\"`; integer value: `2`)
- less than or equal to (mnemonic: `\"le\"`; integer value: `3`)
- greater than (mnemonic: `\"gt\"`; integer value: `4`)
- greater than or equal to (mnemonic: `\"ge\"`; integer value: `5`)
- three-way-comparison (mnemonic: `\"three_way\"`; integer value: `6`)

# Example
```mlir
// Custom form of the cmp operation.
%0 = emitc.cmp eq, %arg0, %arg1 : (i32, i32) -> i1
%1 = emitc.cmp lt, %arg2, %arg3 :
    (
      !emitc.opaque<\"std::valarray<float>\">,
      !emitc.opaque<\"std::valarray<float>\">
    ) -> !emitc.opaque<\"std::valarray<bool>\">
```
```c++
// Code emitted for the operations above.
bool v5 = v1 == v2;
std::valarray<bool> v6 = v3 < v4;
```
"""
function cmp(lhs::Value, rhs::Value; result_0::IR.Type, predicate, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("predicate", predicate),]

    return IR.create_operation(
        "emitc.cmp",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`conditional`

With the `emitc.conditional` operation the ternary conditional operator can
be applied.

# Example

```mlir
%0 = emitc.cmp gt, %arg0, %arg1 : (i32, i32) -> i1

%c0 = \"emitc.constant\"() {value = 10 : i32} : () -> i32
%c1 = \"emitc.constant\"() {value = 11 : i32} : () -> i32

%1 = emitc.conditional %0, %c0, %c1 : i32
```
```c++
// Code emitted for the operations above.
bool v3 = v1 > v2;
int32_t v4 = 10;
int32_t v5 = 11;
int32_t v6 = v3 ? v4 : v5;
```
"""
function conditional(
    condition::Value,
    true_value::Value,
    false_value::Value;
    result::IR.Type,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[condition, true_value, false_value]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.conditional",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`constant`

The `emitc.constant` operation produces an SSA value equal to some constant
specified by an attribute. This can be used to form simple integer and
floating point constants, as well as more exotic things like tensor
constants. The `emitc.constant` operation also supports the EmitC opaque
attribute and the EmitC opaque type. Since folding is supported,
it should not be used with pointers.

# Example

```mlir
// Integer constant
%0 = \"emitc.constant\"(){value = 42 : i32} : () -> i32

// Constant emitted as `char = CHAR_MIN;`
%1 = \"emitc.constant\"() {value = #emitc.opaque<\"CHAR_MIN\">}
  : () -> !emitc.opaque<\"char\">
```
"""
function constant(; result_0::IR.Type, value, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("value", value),]

    return IR.create_operation(
        "emitc.constant",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`declare_func`

The `emitc.declare_func` operation allows to insert a function declaration for an
`emitc.func` at a specific position. The operation only requires the \"callee\"
of the `emitc.func` to be specified as an attribute.

# Example

```mlir
emitc.declare_func @bar
emitc.func @foo(%arg0: i32) -> i32 {
  %0 = emitc.call @bar(%arg0) : (i32) -> (i32)
  emitc.return %0 : i32
}

emitc.func @bar(%arg0: i32) -> i32 {
  emitc.return %arg0 : i32
}
```

```c++
// Code emitted for the operations above.
int32_t bar(int32_t v1);
int32_t foo(int32_t v1) {
  int32_t v2 = bar(v1);
  return v2;
}

int32_t bar(int32_t v1) {
  return v1;
}
```
"""
function declare_func(; sym_name, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("sym_name", sym_name),]

    return IR.create_operation(
        "emitc.declare_func",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`dereference`

This operation models the C * (dereference) operator, which must be of
!emitc.ptr<> type, returning an !emitc.lvalue<> the value pointed to by the
pointer.

# Example

```mlir
// Custom form of the dereference operator.
%0 = emitc.dereference %arg0 : (!emitc.ptr<i32>) -> !emitc.lvalue<i32>
```
"""
function dereference(pointer::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[pointer,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.dereference",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`div`

With the `emitc.div` operation the arithmetic operator / (division) can
be applied.

# Example

```mlir
// Custom form of the division operation.
%0 = emitc.div %arg0, %arg1 : (i32, i32) -> i32
%1 = emitc.div %arg2, %arg3 : (f32, f32) -> f32
```
```c++
// Code emitted for the operations above.
int32_t v5 = v1 / v2;
float v6 = v3 / v4;
```
"""
function div(operand_0::Value, operand_1::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0, operand_1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.div",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`do_`

The `emitc.do` operation represents a C/C++ do-while loop construct that
repeatedly executes a body region as long as a condition region evaluates to
true. The operation has two regions:

1. A body region that contains the loop body
2. A condition region that must yield a boolean value (i1)

The condition is evaluated before each iteration as follows:
- The condition region must contain exactly one block with:
  1. An `emitc.expression` operation producing an i1 value
  2. An `emitc.yield` passing through the expression result
- The expression\'s body contains the actual condition logic

The body region is executed before the first evaluation of the
condition. Thus, there is a guarantee that the loop will be executed
at least once. The loop terminates when the condition yields false.

The canonical structure of `emitc.do` is:

```mlir
emitc.do {
  // Body region (no terminator required).
  // Loop body operations...
} while {
  // Condition region (must yield i1)
  %condition = emitc.expression : () -> i1 {
    // Condition computation...
    %result = ... : i1  // Last operation must produce i1
    emitc.yield %result : i1
  }
  // Forward expression result
  emitc.yield %condition : i1
}
```

# Example

```mlir
emitc.func @do_example() {
  %counter = \"emitc.variable\"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
  %end = emitc.literal \"10\" : i32
  %step = emitc.literal \"1\" : i32

  emitc.do {
    // Print current value
    %val = emitc.load %counter : !emitc.lvalue<i32>
    emitc.verbatim \"printf(\\\"%d\\\\n\\\", {});\" args %val : i32

    // Increment counter
    %new_val = emitc.add %val, %step : (i32, i32) -> i32
    \"emitc.assign\"(%counter, %new_val) : (!emitc.lvalue<i32>, i32) -> ()
  } while {
    %condition = emitc.expression %counter, %end : (!emitc.lvalue<i32>, i32) -> i1 {
      %current = emitc.load %counter : !emitc.lvalue<i32>
      %cmp_res = emitc.cmp lt, %current, %end : (i32, i32) -> i1
      emitc.yield %cmp_res : i1
    }
    emitc.yield %condition : i1
  }
  return
}
```
```c++
// Code emitted for the operation above.
void do_example() {
  int32_t v1 = 0;
  do {
    int32_t v2 = v1;
    printf(\"%d\\n\", v2);
    int32_t v3 = v2 + 1;
    v1 = v3;
  } while (v1 < 10);
  return;
}
```
"""
function do_(; bodyRegion::Region, conditionRegion::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[bodyRegion, conditionRegion]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.do",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`expression`

The `emitc.expression` operation returns a single SSA value which is yielded by
its single-basic-block region. The operation takes zero or more input operands
that are passed as block arguments to the region.

As the operation is to be emitted as a C expression, the operations within
its body must form a single Def-Use tree, or a DAG trivially expandable to
one, i.e. a DAG where each operation with side effects is only reachable
once from the expression root.

Input operands can be of both value types (`EmitCType`) and lvalue types
(`EmitC_LValueType`).

# Example
```mlir
%r = emitc.expression %a, %b, %c : (i32, i32, i32) -> i32 {
  %0 = emitc.call_opaque \"foo\"(%a) : (i32) -> i32
  %1 = emitc.add %b, %c : (i32, i32) -> i32
  %2 = emitc.mul %0, %1 : (i32, i32) -> i32
  emitc.yield %2 : i32
}
```

May be emitted as:
```c++
int32_t v4 = foo(v1) * (v2 + v3);
```

When specified, the optional `noinline` indicates that the expression is
to be emitted as seen above, i.e. as the rhs of an EmitC SSA value
definition. Otherwise, the expression may be emitted inline, i.e. directly
at its use.
"""
function expression(
    defs::Vector{Value};
    result::IR.Type,
    do_not_inline=nothing,
    region::Region,
    location=Location(),
)
    op_ty_results = IR.Type[result,]
    operands = Value[defs...,]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(do_not_inline) &&
        push!(attributes, NamedAttribute("do_not_inline", do_not_inline))

    return IR.create_operation(
        "emitc.expression",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`field`

The `emitc.field` operation declares a named field within an `emitc.class`
operation. The field\'s type must be an EmitC type.

# Example

```mlir
// Example with an attribute:
emitc.field @fieldName0 : !emitc.array<1xf32>  {emitc.opaque = \"another_feature\"}
// Example with no attribute:
emitc.field @fieldName0 : !emitc.array<1xf32>
// Example with an initial value:
emitc.field @fieldName0 : !emitc.array<1xf32> = dense<0.0>
// Example with an initial value and attributes:
emitc.field @fieldName0 : !emitc.array<1xf32> = dense<0.0> {
  emitc.opaque = \"input_tensor\"}
```
"""
function field(; sym_name, type, initial_value=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("type", type)
    ]
    !isnothing(initial_value) &&
        push!(attributes, NamedAttribute("initial_value", initial_value))

    return IR.create_operation(
        "emitc.field",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`file`

A `file` represents a single C/C++ file.

`mlir-translate` ignores the body of all `emitc.file` ops
unless the `-file-id=id` flag is used. With that flag, all `emitc.file` ops
with matching id are emitted.

# Example

```mlir
emitc.file \"main\" {
  emitc.func @func_one() {
    emitc.return
  }
}
```
"""
function file(; id, bodyRegion::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[bodyRegion,]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("id", id),]

    return IR.create_operation(
        "emitc.file",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`for_`

The `emitc.for` operation represents a C loop of the following form:

```c++
for (T i = lb; i < ub; i += step) { /* ... */ } // where T is typeof(lb)
```

The operation takes 3 SSA values as operands that represent the lower bound,
upper bound and step respectively, and defines an SSA value for its
induction variable. It has one region capturing the loop body. The induction
variable is represented as an argument of this region. This SSA value is a
signless integer, or an index. The step is a value of same type.

This operation has no result. The body region must contain exactly one block
that terminates with `emitc.yield`. Calling ForOp::build will create such a
region and insert the terminator implicitly if none is defined, so will the
parsing even in cases when it is absent from the custom format. For example:

```mlir
// Index case.
emitc.for %iv = %lb to %ub step %step {
  ... // body
}
...
// Integer case.
emitc.for %iv_32 = %lb_32 to %ub_32 step %step_32 : i32 {
  ... // body
}
```
"""
function for_(
    lowerBound::Value, upperBound::Value, step::Value; region::Region, location=Location()
)
    op_ty_results = IR.Type[]
    operands = Value[lowerBound, upperBound, step]
    owned_regions = Region[region,]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.for",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`func`

Operations within the function cannot implicitly capture values defined
outside of the function, i.e. Functions are `IsolatedFromAbove`. All
external references must use function arguments or attributes that establish
a symbolic connection (e.g. symbols referenced by name via a string
attribute like SymbolRefAttr). While the MLIR textual form provides a nice
inline syntax for function arguments, they are internally represented as
“block arguments” to the first block in the region.

Only dialect attribute names may be specified in the attribute dictionaries
for function arguments, results, or the function itself.

# Example

```mlir
// A function with no results:
emitc.func @foo(%arg0 : i32) {
  emitc.call_opaque \"bar\" (%arg0) : (i32) -> ()
  emitc.return
}

// A function with its argument as single result:
emitc.func @foo(%arg0 : i32) -> i32 {
  emitc.return %arg0 : i32
}

// A function with specifiers attribute:
emitc.func @example_specifiers_fn_attr() -> i32
            attributes {specifiers = [\"static\",\"inline\"]} {
  %0 = emitc.call_opaque \"foo\" (): () -> i32
  emitc.return %0 : i32
}

// An external function definition:
emitc.func private @extern_func(i32)
                    attributes {specifiers = [\"extern\"]}
```
"""
function func(;
    sym_name,
    function_type,
    specifiers=nothing,
    arg_attrs=nothing,
    res_attrs=nothing,
    body::Region,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[body,]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("function_type", function_type)
    ]
    !isnothing(specifiers) && push!(attributes, NamedAttribute("specifiers", specifiers))
    !isnothing(arg_attrs) && push!(attributes, NamedAttribute("arg_attrs", arg_attrs))
    !isnothing(res_attrs) && push!(attributes, NamedAttribute("res_attrs", res_attrs))

    return IR.create_operation(
        "emitc.func",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`get_field`

The `emitc.get_field` operation retrieves the lvalue of a
named field from a given class instance.

# Example

```mlir
%0 = get_field @fieldName0 : !emitc.array<1xf32>
```
"""
function get_field(; result::IR.Type, field_name, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("field_name", field_name),]

    return IR.create_operation(
        "emitc.get_field",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`get_global`

The `emitc.get_global` operation retrieves the lvalue of a
named global variable. If the global variable is marked constant, assigning
to that lvalue is undefined.

# Example

```mlir
%x = emitc.get_global @foo : !emitc.array<2xf32>
%y = emitc.get_global @bar : !emitc.lvalue<i32>
```
"""
function get_global(; result::IR.Type, name, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("name", name),]

    return IR.create_operation(
        "emitc.get_global",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`global_`

The `emitc.global` operation declares or defines a named global variable.
The backing memory for the variable is allocated statically and described by
the variable\'s type, which must be an EmitC type.
Optionally, an `initial_value` can be provided.
Internal linkage can be specified using the `static_specifier` unit attribute
and external linkage can be specified using the `extern_specifier` unit attribute.
Note that the default linkage without those two keywords depends on whether
the target is C or C++ and whether the global variable is `const`.
The global variable can also be marked constant using the `const_specifier`
unit attribute. Writing to such constant global variables is
undefined.

The global variable can be accessed by using the `emitc.get_global` to
retrieve the value for the global variable.

# Example

```mlir
// Global variable with an initial value.
emitc.global @x : !emitc.array<2xf32> = dense<0.0>
// Global variable with an initial values.
emitc.global @x : !emitc.array<3xi32> = dense<[0, 1, 2]>
// Global variable with an opaque initial value.
emitc.global @x : !emitc.opaque<\"char\"> = #emitc.opaque<\"CHAR_MIN\">
// External global variable
emitc.global extern @x : !emitc.array<2xf32>
// Constant global variable with internal linkage
emitc.global static const @x : i32 = 0
```
"""
function global_(;
    sym_name,
    type,
    initial_value=nothing,
    extern_specifier=nothing,
    static_specifier=nothing,
    const_specifier=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[
        NamedAttribute("sym_name", sym_name), NamedAttribute("type", type)
    ]
    !isnothing(initial_value) &&
        push!(attributes, NamedAttribute("initial_value", initial_value))
    !isnothing(extern_specifier) &&
        push!(attributes, NamedAttribute("extern_specifier", extern_specifier))
    !isnothing(static_specifier) &&
        push!(attributes, NamedAttribute("static_specifier", static_specifier))
    !isnothing(const_specifier) &&
        push!(attributes, NamedAttribute("const_specifier", const_specifier))

    return IR.create_operation(
        "emitc.global",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`if_`

The `emitc.if` operation represents an if-then-else construct for
conditionally executing two regions of code. The operand to an if operation
is a boolean value. For example:

```mlir
emitc.if %b  {
  ...
} else {
  ...
}
```

The \"then\" region has exactly 1 block. The \"else\" region may have 0 or 1
blocks. The blocks are always terminated with `emitc.yield`, which can be
left out to be inserted implicitly. This operation doesn\'t produce any
results.
"""
function if_(condition::Value; thenRegion::Region, elseRegion::Region, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[condition,]
    owned_regions = Region[thenRegion, elseRegion]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.if",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`include_`

The `emitc.include` operation allows to define a source file inclusion via the
`#include` directive.

# Example

```mlir
// Custom form defining the inclusion of `<myheader>`.
emitc.include <\"myheader.h\">

// Generic form of the same operation.
\"emitc.include\" (){include = \"myheader.h\", is_standard_include} : () -> ()

// Custom form defining the inclusion of `\"myheader\"`.
emitc.include \"myheader.h\"

// Generic form of the same operation.
\"emitc.include\" (){include = \"myheader.h\"} : () -> ()
```
"""
function include_(; include_, is_standard_include=nothing, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("include", include_),]
    !isnothing(is_standard_include) &&
        push!(attributes, NamedAttribute("is_standard_include", is_standard_include))

    return IR.create_operation(
        "emitc.include",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`literal`

The `emitc.literal` operation produces an SSA value equal to some constant
specified by an attribute.

# Example

```mlir
%p0 = emitc.literal \"M_PI\" : f32
%1 = \"emitc.add\" (%arg0, %p0) : (f32, f32) -> f32
```
```c++
// Code emitted for the operation above.
float v2 = v1 + M_PI;
```
"""
function literal(; result::IR.Type, value, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("value", value),]

    return IR.create_operation(
        "emitc.literal",
        location;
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

This operation loads the content of a modifiable lvalue into an SSA value.
Modifications of the lvalue executed after the load are not observable on
the produced value.

# Example

```mlir
%1 = emitc.load %0 : !emitc.lvalue<i32>
```
```c++
// Code emitted for the operation above.
int32_t v2 = v1;
```
"""
function load(operand::Value; result::IR.Type, location=Location())
    op_ty_results = IR.Type[result,]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.load",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`logical_and`

With the `emitc.logical_and` operation the logical operator && (and) can
be applied.

# Example

```mlir
%0 = emitc.logical_and %arg0, %arg1 : i32, i32
```
```c++
// Code emitted for the operation above.
bool v3 = v1 && v2;
```
"""
function logical_and(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.logical_and",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`logical_not`

With the `emitc.logical_not` operation the logical operator ! (negation) can
be applied.

# Example

```mlir
%0 = emitc.logical_not %arg0 : i32
```
```c++
// Code emitted for the operation above.
bool v2 = !v1;
```
"""
function logical_not(operand_0::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.logical_not",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`logical_or`

With the `emitc.logical_or` operation the logical operator || (inclusive or)
can be applied.

# Example

```mlir
%0 = emitc.logical_or %arg0, %arg1 : i32, i32
```
```c++
// Code emitted for the operation above.
bool v3 = v1 || v2;
```
"""
function logical_or(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.logical_or",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`member_call_opaque`

The `emitc.member_call_opaque` operation represents a C++ member function
call. It takes a receiver operand, a callee string attribute (the method
name), and variadic operands for arguments.

The call allows specifying order of operands and attributes in the call as
follows:
- integer value of index type refers to an argument operand;
- attribute which will get lowered to constant value in call;

# Example

```mlir
%0 = emitc.member_call_opaque %receiver \"method\" (%arg0, %arg1) : !emitc.opaque<\"MyClass\">, (i32, i32) -> i32
```
"""
function member_call_opaque(
    receiver::Value,
    arg_operands::Vector{Value};
    result_0::Vector{IR.Type},
    callee,
    args=nothing,
    template_args=nothing,
    location=Location(),
)
    op_ty_results = IR.Type[result_0...,]
    operands = Value[receiver, arg_operands...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("callee", callee),]
    !isnothing(args) && push!(attributes, NamedAttribute("args", args))
    !isnothing(template_args) &&
        push!(attributes, NamedAttribute("template_args", template_args))

    return IR.create_operation(
        "emitc.member_call_opaque",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`member_of_ptr`

With the `emitc.member_of_ptr` operation the member access operator `->`
can be applied.

# Example

```mlir
%0 = \"emitc.member_of_ptr\" (%arg0) {member = \"a\"}
    : (!emitc.lvalue<!emitc.ptr<!emitc.opaque<\"mystruct\">>>)
    -> !emitc.lvalue<i32>
%1 = \"emitc.member_of_ptr\" (%arg0) {member = \"b\"}
    : (!emitc.lvalue<!emitc.ptr<!emitc.opaque<\"mystruct\">>>)
    -> !emitc.array<2xi32>
```
"""
function member_of_ptr(operand::Value; result_0::IR.Type, member, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("member", member),]

    return IR.create_operation(
        "emitc.member_of_ptr",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`member`

With the `emitc.member` operation the member access operator `.` can be
applied.

# Example

```mlir
%0 = \"emitc.member\" (%arg0) {member = \"a\"}
    : (!emitc.opaque<\"mystruct\">) -> i32
%0 = \"emitc.member\" (%arg0) {member = \"a\"}
    : (!emitc.lvalue<!emitc.opaque<\"mystruct\">>) -> !emitc.lvalue<i32>
%1 = \"emitc.member\" (%arg0) {member = \"b\"}
    : (!emitc.lvalue<!emitc.opaque<\"mystruct\">>) -> !emitc.array<2xi32>
```
"""
function member(operand::Value; result_0::IR.Type, member, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("member", member),]

    return IR.create_operation(
        "emitc.member",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`mul`

With the `emitc.mul` operation the arithmetic operator * (multiplication) can
be applied.

# Example

```mlir
// Custom form of the multiplication operation.
%0 = emitc.mul %arg0, %arg1 : (i32, i32) -> i32
%1 = emitc.mul %arg2, %arg3 : (f32, f32) -> f32
```
```c++
// Code emitted for the operations above.
int32_t v5 = v1 * v2;
float v6 = v3 * v4;
```
"""
function mul(operand_0::Value, operand_1::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0, operand_1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.mul",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`rem`

With the `emitc.rem` operation the arithmetic operator % (remainder) can
be applied.

# Example

```mlir
// Custom form of the remainder operation.
%0 = emitc.rem %arg0, %arg1 : (i32, i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v5 = v1 % v2;
```
"""
function rem(operand_0::Value, operand_1::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0, operand_1]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.rem",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`return_`

The `emitc.return` operation represents a return operation within a function.
The operation takes zero or exactly one operand and produces no results.
The operand number and type must match the signature of the function
that contains the operation.

# Example

```mlir
emitc.func @foo() -> (i32) {
  ...
  emitc.return %0 : i32
}
```
"""
function return_(operand=nothing::Union{Nothing,Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(operand) && push!(operands, operand)

    return IR.create_operation(
        "emitc.return",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`sub`

With the `emitc.sub` operation the arithmetic operator - (subtraction) can
be applied.

# Example

```mlir
// Custom form of the substraction operation.
%0 = emitc.sub %arg0, %arg1 : (i32, i32) -> i32
%1 = emitc.sub %arg2, %arg3 : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
%2 = emitc.sub %arg4, %arg5 : (!emitc.ptr<i32>, !emitc.ptr<i32>)
    -> !emitc.ptrdiff_t
```
```c++
// Code emitted for the operations above.
int32_t v7 = v1 - v2;
float* v8 = v3 - v4;
ptrdiff_t v9 = v5 - v6;
```
"""
function sub(lhs::Value, rhs::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[lhs, rhs]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.sub",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`subscript`

With the `emitc.subscript` operation the subscript operator `[]` can be applied
to variables or arguments of array, pointer and opaque type.

# Example

```mlir
%i = index.constant 1
%j = index.constant 7
%0 = emitc.subscript %arg0[%i, %j] : (!emitc.array<4x8xf32>, index, index)
       -> !emitc.lvalue<f32>
%1 = emitc.subscript %arg1[%i] : (!emitc.ptr<i32>, index)
       -> !emitc.lvalue<i32>
```
"""
function subscript(
    value::Value, indices::Vector{Value}; result::IR.Type, location=Location()
)
    op_ty_results = IR.Type[result,]
    operands = Value[value, indices...]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.subscript",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`switch`

The `emitc.switch` is a control-flow operation that branches to one of
the given regions based on the values of the argument and the cases.
The operand to a switch operation is a opaque, integral or pointer
wide types.

The operation always has a \"default\" region and any number of case regions
denoted by integer constants. Control-flow transfers to the case region
whose constant value equals the value of the argument. If the argument does
not equal any of the case values, control-flow transfer to the \"default\"
region.

The operation does not return any value. Moreover, case regions must be
explicitly terminated using the `emitc.yield` operation. Default region is
yielded implicitly.

# Example

```mlir
// Example:
emitc.switch %0 : i32
case 2 {
  %1 = emitc.call_opaque \"func_b\" () : () -> i32
  emitc.yield
}
case 5 {
  %2 = emitc.call_opaque \"func_a\" () : () -> i32
  emitc.yield
}
default {
  %3 = \"emitc.constant\"(){value = 42.0 : f32} : () -> f32
  emitc.call_opaque \"func2\" (%3) : (f32) -> ()
}
```
```c++
// Code emitted for the operations above.
switch (v1) {
case 2: {
  int32_t v2 = func_b();
  break;
}
case 5: {
  int32_t v3 = func_a();
  break;
}
default: {
  float v4 = 4.200000000e+01f;
  func2(v4);
  break;
}
}
```
"""
function switch(
    arg::Value;
    cases,
    defaultRegion::Region,
    caseRegions::Vector{Region},
    location=Location(),
)
    op_ty_results = IR.Type[]
    operands = Value[arg,]
    owned_regions = Region[defaultRegion, caseRegions...]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("cases", cases),]

    return IR.create_operation(
        "emitc.switch",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`unary_minus`

With the `emitc.unary_minus` operation the unary operator - (minus) can be
applied.

# Example

```mlir
%0 = emitc.unary_minus %arg0 : (i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v2 = -v1;
```
"""
function unary_minus(operand_0::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.unary_minus",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`unary_plus`

With the `emitc.unary_plus` operation the unary operator + (plus) can be
applied.

# Example

```mlir
%0 = emitc.unary_plus %arg0 : (i32) -> i32
```
```c++
// Code emitted for the operation above.
int32_t v2 = +v1;
```
"""
function unary_plus(operand_0::Value; result_0::IR.Type, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[operand_0,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]

    return IR.create_operation(
        "emitc.unary_plus",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`variable`

The `emitc.variable` operation produces an SSA value equal to some value
specified by an attribute. This can be used to form simple integer and
floating point variables, as well as more exotic things like tensor
variables. The `emitc.variable` operation also supports the EmitC opaque
attribute and the EmitC opaque type. If further supports the EmitC
pointer type, whereas folding is not supported.
The `emitc.variable` is emitted as a C/C++ local variable.

# Example

```mlir
// Integer variable
%0 = \"emitc.variable\"(){value = 42 : i32} : () -> !emitc.lvalue<i32>

// Variable emitted as `int32_t* = NULL;`
%1 = \"emitc.variable\"() {value = #emitc.opaque<\"NULL\">}
  : () -> !emitc.lvalue<!emitc.ptr<!emitc.opaque<\"int32_t\">>>
```

Since folding is not supported, it can be used with pointers.
As an example, it is valid to create pointers to `variable` operations
by using `address_of` operations and pass these to a `call` operation.
```mlir
%0 = \"emitc.variable\"() {value = 0 : i32} : () -> !emitc.lvalue<i32>
%1 = \"emitc.variable\"() {value = 0 : i32} : () -> !emitc.lvalue<i32>
%2 = emitc.address_of %0 : !emitc.lvalue<i32>
%3 = emitc.address_of %1 : !emitc.lvalue<i32>
emitc.call_opaque \"write\"(%2, %3)
  : (!emitc.ptr<i32>, !emitc.ptr<i32>) -> ()
```
"""
function variable(; result_0::IR.Type, value, location=Location())
    op_ty_results = IR.Type[result_0,]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("value", value),]

    return IR.create_operation(
        "emitc.variable",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end

"""
`verbatim`

The `emitc.verbatim` operation produces no results and the value is emitted as is
followed by a line break  (\'\\n\' character) during translation.

Note: Use with caution. This operation can have arbitrary effects on the
semantics of the emitted code. Use semantically more meaningful operations
whenever possible. Additionally this op is *NOT* intended to be used to
inject large snippets of code.

This operation can be used in situations where a more suitable operation is
not yet implemented in the dialect or where preprocessor directives
interfere with the structure of the code. One example of this is to declare
the linkage of external symbols to make the generated code usable in both C
and C++ contexts:

```c++
#ifdef __cplusplus
extern \"C\" {
#endif

...

#ifdef __cplusplus
}
#endif
```

If the `emitc.verbatim` op has operands, then the `value` is interpreted as
format string, where `{}` is a placeholder for an operand in their order.
For example, `emitc.verbatim \"#pragma my src={} dst={}\" %src, %dest : i32, i32`
would be emitted as `#pragma my src=a dst=b` if `%src` became `a` and
`%dest` became `b` in the C code.
`{{` in the format string is interpreted as a single `{` and doesn\'t introduce
a placeholder.

# Example

```mlir
emitc.verbatim \"typedef float f32;\"
emitc.verbatim \"#pragma my var={} property\" args %arg : f32
```
```c++
// Code emitted for the operation above.
typedef float f32;
#pragma my var=v1 property
```
"""
function verbatim(fmtArgs::Vector{Value}; value, location=Location())
    op_ty_results = IR.Type[]
    operands = Value[fmtArgs...,]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[NamedAttribute("value", value),]

    return IR.create_operation(
        "emitc.verbatim",
        location;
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

The `emitc.yield` terminates its parent EmitC op\'s region, optionally yielding
an SSA value. The semantics of how the values are yielded is defined by the
parent operation.
If `emitc.yield` has an operand, the operand must match the parent operation\'s
result. If the parent operation defines no values, then the `emitc.yield`
may be left out in the custom syntax and the builders will insert one
implicitly. Otherwise, it has to be present in the syntax to indicate which
value is yielded.
"""
function yield(result=nothing::Union{Nothing,Value}; location=Location())
    op_ty_results = IR.Type[]
    operands = Value[]
    owned_regions = Region[]
    successors = Block[]
    attributes = NamedAttribute[]
    !isnothing(result) && push!(operands, result)

    return IR.create_operation(
        "emitc.yield",
        location;
        operands,
        owned_regions,
        successors,
        attributes,
        results=op_ty_results,
        result_inference=false,
    )
end
end # emitc
