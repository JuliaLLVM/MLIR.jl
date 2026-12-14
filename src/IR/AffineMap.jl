@checked struct AffineMap
    ref::API.MlirAffineMap
end

"""
    AffineMap(; context=current_context())

Creates a zero result affine map with no dimensions or symbols in the context.
The affine map is owned by the context.
"""
function AffineMap(; session::Session=default_session(), context::Context=current_context())
    return AffineMap(API.mlirAffineMapEmptyGet(session, context))
end

Base.cconvert(::Core.Type{API.MlirAffineMap}, map::AffineMap) = map
Base.unsafe_convert(::Core.Type{API.MlirAffineMap}, map::AffineMap) = map.ref

"""
    ==(a, b)

Checks if two affine maps are equal.
"""
Base.:(==)(a::AffineMap, b::AffineMap; session::Session=default_session()) = API.mlirAffineMapEqual(session, a, b)

"""
    context(affineMap)

Gets the context that the given affine map was created with.
"""
context(map::AffineMap; session::Session=default_session()) = Context(API.mlirAffineMapGetContext(session, map))

function Base.show(io::IO, map::AffineMap; session::Session=default_session())
    print(io, "AffineMap(#= ")
    c_print_callback = @cfunction(print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    API.mlirAffineMapPrint(session, map, c_print_callback, ref)
    return print(io, " =#)")
end

"""
    compose(affineExpr, affineMap)

Composes the given map with the given expression.
"""
function compose(expr::AffineExpr, map::AffineMap; session::Session=default_session())
    return AffineExpr(API.mlirAffineExprCompose(session, expr, map))
end

"""
    AffineMap(ndims, nsymbols; context=current_context())

Creates a zero result affine map of the given dimensions and symbols in the context.
The affine map is owned by the context.
"""
function AffineMap(ndims, nsymbols; session::Session=default_session(), context::Context=current_context())
    return AffineMap(API.mlirAffineMapZeroResultGet(session, context, ndims, nsymbols))
end

"""
    AffineMap(ndims, nsymbols, affineExprs; context=current_context())

Creates an affine map with results defined by the given list of affine expressions.
The map resulting map also has the requested number of input dimensions and symbols, regardless of them being used in the results.
"""
function AffineMap(
    ndims, nsymbols, exprs::Vector{AffineExpr}; session::Session=default_session(), context::Context=current_context()
)
    return AffineMap(API.mlirAffineMapGet(session, context, ndims, nsymbols, length(exprs), exprs))
end

"""
    ConstantAffineMap(val; context=current_context())

Creates a single constant result affine map in the context. The affine map is owned by the context.
"""
function ConstantAffineMap(val; session::Session=default_session(), context::Context=current_context())
    return AffineMap(API.mlirAffineMapConstantGet(session, context, val))
end

"""
    IdentityAffineMap(ndims; context=current_context())

Creates an affine map with 'ndims' identity in the context. The affine map is owned by the context.
"""
function IdentityAffineMap(ndims; session::Session=default_session(), context::Context=current_context())
    return AffineMap(API.mlirAffineMapMultiDimIdentityGet(session, context, ndims))
end

"""
    MinorIdentityAffineMap(ndims, nresults; context=current_context())

Creates an identity affine map on the most minor dimensions in the context. The affine map is owned by the context.
The function asserts that the number of dimensions is greater or equal to the number of results.
"""
function MinorIdentityAffineMap(ndims, nresults; session::Session=default_session(), context::Context=current_context())
    @assert ndims >= nresults "number of dimensions must be greater or equal to the number of results"
    return AffineMap(API.mlirAffineMapMinorIdentityGet(session, context, ndims, nresults))
end

"""
    PermutationAffineMap(permutation; context=current_context())

Creates an affine map with a permutation expression and its size in the context.
The permutation expression is a non-empty vector of integers.
The elements of the permutation vector must be continuous from 0 and cannot be repeated (i.e. `[1,2,0]` is a valid permutation. `[2,0]` or `[1,1,2]` is an invalid invalid permutation).
The affine map is owned by the context.
"""
function PermutationAffineMap(permutation; session::Session=default_session(), context::Context=current_context())
    @assert Base.isperm(permutation) "$permutation must be a valid permutation"
    zero_perm = permutation .- 1
    return AffineMap(API.mlirAffineMapPermutationGet(session, context, length(zero_perm), zero_perm))
end

"""
    isidentity(affineMap)

Checks whether the given affine map is an identity affine map. The function asserts that the number of dimensions is greater or equal to the number of results.
"""
isidentity(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapIsIdentity(session, map)

"""
    isminoridentity(affineMap)

Checks whether the given affine map is a minor identity affine map.
"""
isminoridentity(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapIsMinorIdentity(session, map)

"""
    isempty(affineMap)

Checks whether the given affine map is an empty affine map.
"""
Base.isempty(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapIsEmpty(session, map)

"""
    issingleconstant(affineMap)

Checks whether the given affine map is a single result constant affine map.
"""
issingleconstant(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapIsSingleConstant(session, map)

"""
    result(affineMap)

Returns the constant result of the given affine map. The function asserts that the map has a single constant result.
"""
function result(map::AffineMap; session::Session=default_session())
    @assert issingleconstant(map; session) "affine map must have a single constant result"
    return API.mlirAffineMapGetSingleConstantResult(session, map)
end

"""
    ndims(affineMap)

Returns the number of dimensions of the given affine map.
"""
Base.ndims(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapGetNumDims(session, map)

"""
    nsymbols(affineMap)

Returns the number of symbols of the given affine map.
"""
nsymbols(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapGetNumSymbols(session, map)

"""
    nresults(affineMap)

Returns the number of results of the given affine map.
"""
nresults(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapGetNumResults(session, map)

"""
    result(affineMap, pos)

Returns the result at the given position.
"""
function result(map::AffineMap, pos; session::Session=default_session())
    return AffineExpr(API.mlirAffineMapGetResult(session, map, pos))
end

"""
    ninputs(affineMap)

Returns the number of inputs (dimensions + symbols) of the given affine map.
"""
ninputs(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapGetNumInputs(session, map)

"""
    isprojperm(affineMap)

Checks whether the given affine map represents a subset of a symbol-less permutation map.
"""
isprojperm(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapIsProjectedPermutation(session, map)

"""
    isperm(affineMap)

Checks whether the given affine map represents a symbol-less permutation map.
"""
Base.isperm(map::AffineMap; session::Session=default_session()) = API.mlirAffineMapIsPermutation(session, map)

"""
    submap(affineMap, positions)

Returns the affine map consisting of the `positions` subset.
"""
function submap(map::AffineMap, pos::Vector{Int}; session::Session=default_session())
    return AffineMap(API.mlirAffineMapGetSubMap(session, map, length(pos), pos))
end

"""
    majorsubmap(affineMap, nresults)

Returns the affine map consisting of the most major `nresults` results.
Returns the null AffineMap if the `nresults` is equal to zero.
Returns the `affineMap` if `nresults` is greater or equals to number of results of the given affine map.
"""
function majorsubmap(map::AffineMap, nresults; session::Session=default_session())
    return AffineMap(API.mlirAffineMapGetMajorSubMap(session, map, nresults))
end

"""
    minorsubmap(affineMap, nresults)

Returns the affine map consisting of the most minor `nresults` results. Returns the null AffineMap if the `nresults` is equal to zero.
Returns the `affineMap` if `nresults` is greater or equals to number of results of the given affine map.
"""
function minorsubmap(map::AffineMap, nresults; session::Session=default_session())
    return AffineMap(API.mlirAffineMapGetMinorSubMap(session, map, nresults))
end

"""
    mlirAffineMapReplace(affineMap, expression => replacement, numResultDims, numResultSyms)

Apply `AffineExpr::replace(map)` to each of the results and return a new new AffineMap with the new results and the specified number of dims and symbols.
"""
function Base.replace(
    map::AffineMap,
    old_new::Pair{AffineExpr,AffineExpr},
    nresultdims,
    nresultsyms;
    session::Session=default_session(),
)
    return AffineMap(
        API.mlirAffineMapReplace(session, map, old_new.first, old_new.second, nresultdims, nresultsyms),
    )
end

"""
    simplify(affineMaps, size, result, populateResult)

Returns the simplified affine map resulting from dropping the symbols that do not appear in any of the individual maps in `affineMaps`.
Asserts that all maps in `affineMaps` are normalized to the same number of dims and symbols.
Takes a callback `populateResult` to fill the `res` container with value `m` at entry `idx`.
This allows returning without worrying about ownership considerations.
"""
# TODO(#2246) simplify(map::AffineMap, ...) = AffineMap(API.mlirAffineMapCompressUnusedSymbols(session, map, ...))

walk(f, other) = f(other)
function walk(f, expr::Expr)
    expr = f(expr)
    return Expr(expr.head, map(arg -> walk(f, arg), expr.args)...)
end

"""
    @affinemap (d1, d2, d3, ...)[s1, s2, ...] -> (d0 + d1, ...)

Returns an affine map from the provided Julia expression.
On the right hand side are allowed the following function calls:

 - +, *, ÷, %, fld, cld

The rhs can only contains dimensions and symbols present on the left hand side or integer literals.

```julia
julia> @affinemap (d1, d2)[s0] -> (d1 + s0, d2 % 10)
MLIR.IR.AffineMap(#= (d0, d1)[s0] -> (d0 + s0, d1 mod 10) =#)
```
"""
macro affinemap(expr)
    @assert Meta.isexpr(expr, :(->), 2) "invalid affine expression $expr"
    Base.remove_linenums!(expr)

    lhs, rhs = expr.args
    rhs = Meta.isexpr(rhs, :block) ? only(rhs.args) : rhs

    @assert Meta.isexpr(rhs, :tuple) "invalid expression rhs $(rhs) (expected tuple)"

    dims, syms = if Meta.isexpr(lhs, :ref)
        collection, key... = lhs.args
        collection.args, key
    else
        lhs.args, Symbol[]
    end

    @assert all(x -> x isa Symbol, dims) "invalid dimensions $dims"
    @assert all(x -> x isa Symbol, syms) "invalid symbols $syms"

    dimexprs = map(enumerate(dims)) do (i, dim)
        return :($dim = AffineDimensionExpr($(i - 1)))
    end

    symexprs = map(enumerate(syms)) do (i, sym)
        return :($sym = SymbolExpr($(i - 1)))
    end

    known_binops = [:+, :-, :*, :÷, :%, :fld, :cld]

    affine_exprs = Expr(
        :vect, map(rhs.args) do ex
            walk(ex) do v
                if v isa Integer
                    Expr(:call, ConstantExpr, Int64(v))
                elseif Meta.isexpr(v, :call)
                    v
                elseif v isa Symbol
                    if v in dims || v in syms || v in known_binops
                        v
                    else
                        error("unknown item $v")
                    end
                else
                    v
                end
            end
        end...
    )

    quote
        $(dimexprs...)
        $(symexprs...)

        AffineMap($(length(dims)), $(length(syms)), $(affine_exprs))
    end
end
