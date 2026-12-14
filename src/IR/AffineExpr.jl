@checked struct AffineExpr
    ref::API.MlirAffineExpr
end

Base.cconvert(::Core.Type{API.MlirAffineExpr}, expr::AffineExpr) = expr
Base.unsafe_convert(::Core.Type{API.MlirAffineExpr}, expr::AffineExpr) = expr.ref

"""
    ==(a, b)

Returns `true` if the two affine expressions are equal.
"""
Base.:(==)(a::AffineExpr, b::AffineExpr; session::Session=default_session()) = API.mlirAffineExprEqual(session, a, b)

"""
    context(affineExpr)

Gets the context that owns the affine expression.
"""
context(expr::AffineExpr; session::Session=default_session()) = Context(API.mlirAffineExprGetContext(session, expr))

"""
    is_symbolic_or_constant(affineExpr)

Checks whether the given affine expression is made out of only symbols and constants.
"""
function is_symbolic_or_constant(expr::AffineExpr; session::Session=default_session())
    return API.mlirAffineExprIsSymbolicOrConstant(session, expr)
end

"""
    is_pure_affine(affineExpr)

Checks whether the given affine expression is a pure affine expression, i.e. mul, floordiv, ceildic, and mod is only allowed w.r.t constants.
"""
is_pure_affine(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsPureAffine(session, expr)

"""
    gcd(affineExpr)

Returns the greatest known integral divisor of this affine expression. The result is always positive.
"""
Base.gcd(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprGetLargestKnownDivisor(session, expr)

"""
    ismultipleof(affineExpr, factor)

Checks whether the given affine expression is a multiple of 'factor'.
"""
function ismultipleof(expr::AffineExpr, factor; session::Session=default_session())
    return API.mlirAffineExprIsMultipleOf(session, expr, factor)
end

"""
    isfunctionofdimexpr(affineExpr, position)

Checks whether the given affine expression involves AffineDimExpr 'position'.
"""
function isfunctionofdimexpr(expr::AffineExpr, position; session::Session=default_session())
    return API.mlirAffineExprIsFunctionOfDim(session, expr, position)
end

"""
    isdimexpr(affineExpr)

Checks whether the given affine expression is a dimension expression.
"""
isdimexpr(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsADim(session, expr)

"""
    AffineDimensionExpr(position; context=context)

Creates an affine dimension expression with 'position' in the context.
"""
function AffineDimensionExpr(position; session::Session=default_session(), context::Context=current_context())
    return AffineExpr(API.mlirAffineDimExprGet(session, context, position))
end

"""
    issymbolexpr(affineExpr)

Checks whether the given affine expression is a symbol expression.
"""
issymbolexpr(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsASymbol(session, expr)

"""
    SymbolExpr(position; context=current_context())

Creates an affine symbol expression with 'position' in the context.
"""
function SymbolExpr(position; session::Session=default_session(), context::Context=current_context())
    return AffineExpr(API.mlirAffineSymbolExprGet(session, context, position))
end

"""
    position(affineExpr)

Returns the position of the given affine dimension expression, affine symbol expression or ...
"""
function position(expr::AffineExpr; session::Session=default_session())
    if isdimexpr(expr; session)
        API.mlirAffineDimExprGetPosition(session, expr)
    elseif issymbolexpr(expr; session)
        API.mlirAffineSymbolExprGetPosition(session, expr)
    else
        throw(
            ArgumentError(
                "The given affine expression is not a affine dimension expression or affine symbol expression",
            ),
        )
    end
end

"""
    isconstantexpr(affineExpr)

Checks whether the given affine expression is a constant expression.
"""
isconstantexpr(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsAConstant(session, expr)

"""
    ConstantExpr(constant::Int; context=current_context())

Creates an affine constant expression with 'constant' in the context.
"""
function ConstantExpr(constant; session::Session=default_session(), context::Context=current_context())
    return AffineExpr(API.mlirAffineConstantExprGet(session, context, constant))
end

"""
    value(affineExpr)

Returns the value of the given affine constant expression.
"""
function value(expr::AffineExpr; session::Session=default_session())
    @assert isconstantexpr(expr; session) "The given affine expression is not a constant expression"
    return API.mlirAffineConstantExprGetValue(session, expr)
end

"""
    isadd(affineExpr)

Checks whether the given affine expression is an add expression.
"""
isadd(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsAAdd(session, expr)

"""
    +(lhs, rhs)

Creates an affine add expression with 'lhs' and 'rhs'.
"""
function Base.:(+)(lhs::AffineExpr, rhs::AffineExpr; session::Session=default_session())
    return AffineExpr(API.mlirAffineAddExprGet(session, lhs, rhs))
end

"""
    ismul(affineExpr)

Checks whether the given affine expression is an mul expression.
"""
ismul(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsAMul(session, expr)

"""
    *(lhs, rhs)

Creates an affine mul expression with 'lhs' and 'rhs'.
"""
function Base.:(*)(lhs::AffineExpr, rhs::AffineExpr; session::Session=default_session())
    return AffineExpr(API.mlirAffineMulExprGet(session, lhs, rhs))
end

"""
    ismod(affineExpr)

Checks whether the given affine expression is an mod expression.
"""
ismod(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsAMod(session, expr)

"""
    mod(lhs, rhs)

Creates an affine mod expression with 'lhs' and 'rhs'.
"""
function Base.mod(lhs::AffineExpr, rhs::AffineExpr; session::Session=default_session())
    return AffineExpr(API.mlirAffineModExprGet(session, lhs, rhs))
end

"""
    isfloordiv(affineExpr)

Checks whether the given affine expression is an floordiv expression.
"""
isfloordiv(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsAFloorDiv(session, expr)

"""
    div(lhs, rhs)
    ÷(lhs, rhs)
    fld(lhs, rhs)

Creates an affine floordiv expression with 'lhs' and 'rhs'.
"""
function Base.div(lhs::AffineExpr, rhs::AffineExpr; session::Session=default_session())
    return AffineExpr(API.mlirAffineFloorDivExprGet(session, lhs, rhs))
end

Base.fld(lhs::AffineExpr, rhs::AffineExpr; session::Session=default_session()) = div(lhs, rhs; session)

"""
    isceildiv(affineExpr)

Checks whether the given affine expression is an ceildiv expression.
"""
isceildiv(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsACeilDiv(session, expr)

"""
    cld(lhs, rhs)

Creates an affine ceildiv expression with 'lhs' and 'rhs'.
"""
function Base.cld(lhs::AffineExpr, rhs::AffineExpr; session::Session=default_session())
    return AffineExpr(API.mlirAffineCeilDivExprGet(session, lhs, rhs))
end

"""
    isbinary(affineExpr)

Checks whether the given affine expression is binary.
"""
isbinary(expr::AffineExpr; session::Session=default_session()) = API.mlirAffineExprIsABinary(session, expr)

"""
    lhs(affineExpr)

Returns the left hand side affine expression of the given affine binary operation expression.
"""
lhs(expr::AffineExpr; session::Session=default_session()) = AffineExpr(API.mlirAffineBinaryOpExprGetLHS(session, expr))

"""
    rhs(affineExpr)

Returns the right hand side affine expression of the given affine binary operation expression.
"""
rhs(expr::AffineExpr; session::Session=default_session()) = AffineExpr(API.mlirAffineBinaryOpExprGetRHS(session, expr))

function Base.show(io::IO, affineExpr::AffineExpr; session::Session=default_session())
    print(io, "AffineExpr(#= ")
    c_print_callback = @cfunction(API.print_callback, Cvoid, (API.MlirStringRef, Any))
    ref = Ref(io)
    API.mlirAffineExprPrint(session, affineExpr, c_print_callback, ref)
    return print(io, " =#)")
end
