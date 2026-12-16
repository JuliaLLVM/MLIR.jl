using MLIR
using Test

include("executionengine.jl")
include("ir.jl")

@testset "MlirStringRef conversion" begin
    s = "mlir 😄 α γ 🍕"

    ms = Base.unsafe_convert(MLIR.API.MlirStringRef, s)
    reconstructed = unsafe_string(Ptr{Cchar}(ms.data), ms.length)

    @test s == reconstructed
end

@testset "show" begin
    ctx = IR.Context()
    IR.activate(ctx)

    dialect = IR.get_or_load_dialect!(IR.DialectHandle(:llvm))
    @test sprint(show, dialect) == "Dialect(\"llvm\")"

    op = IR.Operation(parse(IR.Module, "module {}"))
    @test startswith(sprint(show, op), "module")
    @test occursin("loc(", sprint(show, op; context=:debug => true))

    IR.deactivate(ctx)
    IR.dispose(ctx)
end
