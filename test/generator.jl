# Tests of MLIRGenerator. MLIR.jl itself, tested by the other files, is the MLIRGenerator binding of `MLIR_jll` as a
# precompiled package with a library set at runtime. This file tests what it does not cover: a binding outside a package,
# and a library referred to through the name of the root module (like `Reactant.libReactantExtra` in Reactant.jl).
using Test
using MLIRGenerator
import MLIR_jll

module ScriptMLIR
libmlir = ""  # non-constant, set below before the first call

module API
using MLIRGenerator: @include_mlir_api
@include_mlir_api libmlir = ScriptMLIR.libmlir version = Base.libllvm_version
end

using MLIRGenerator: @include_mlir_ir
@include_mlir_ir

module Dialects
using MLIRGenerator: @include_mlir_dialects
@include_mlir_dialects version = Base.libllvm_version
end
end

Core.eval(ScriptMLIR, :(libmlir = $(MLIR_jll.get_mlir_c_path())))

# port of `ir.jl` and `runtests.jl` for any generated binding `MLIR`
function test_ir(MLIR::Module)
    IR, API, arith, builtin = MLIR.IR, MLIR.API, MLIR.Dialects.arith, MLIR.Dialects.builtin
    version = API.MLIR_VERSION

    @testset "MlirStringRef conversion" begin
        s = "mlir 😄 α γ 🍕"
        ms = Base.unsafe_convert(API.MlirStringRef, s)
        @test s == unsafe_string(Ptr{Cchar}(ms.data), ms.length)
    end

    @testset "show" begin
        ctx = IR.Context()
        IR.activate(ctx)
        dialect = IR.get_or_load_dialect!(IR.DialectHandle(:llvm))
        @test sprint(show, dialect) == "Dialect(\"llvm\")"
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end

    @testset "operation introspection" begin
        ctx = IR.Context()
        IR.activate(ctx)
        IR.get_or_load_dialect!(IR.DialectHandle(:linalg))
        version >= v"15" && IR.load_all_available_dialects()
        op = arith.constant(; value=true, result=IR.Type(Bool))
        @test IR.name(op) == "arith.constant"
        @test IR.dialect(op) === :arith
        @test IR.isbool(IR.getattr(op, "value"))
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end

    @testset "Module construction from operation" begin
        ctx = IR.Context()
        IR.activate(ctx)
        op = version >= v"15" ? builtin.module_(; bodyRegion=IR.Region()) : builtin.module_(; body=IR.Region())
        mod = IR.Module(op)
        @test IR.name(IR.Operation(mod)) == "builtin.module"
        @test_throws UndefRefError IR.Module(arith.constant(; value=true, result=IR.Type(Bool)))
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end

    @testset "Iterators" begin
        ctx = IR.Context()
        IR.activate(ctx)
        IR.load_all_available_dialects()
        IR.get_or_load_dialect!(IR.DialectHandle(:func))
        mod = parse(IR.Module, """
            module {
                func.func @f() {
                    return
                }
            }
            """)
        ops = collect(IR.body(mod))
        @test ops isa Vector{IR.Operation}
        @test length(ops) == 1
        regions = collect(only(ops))
        @test regions isa Vector{IR.Region}
        @test length(regions) == 1
        blocks = collect(only(regions))
        @test blocks isa Vector{IR.Block}
        @test length(blocks) == 1
        IR.deactivate(ctx)
        IR.dispose(ctx)
    end
end

@testset "MLIRGenerator" begin
    @testset "script binding" begin
        @test ScriptMLIR.API.MLIR_VERSION == Base.libllvm_version
        holder = getfield(ScriptMLIR.Dialects, Symbol(:v, Base.libllvm_version.major))
        @test ScriptMLIR.Dialects.arith === holder.arith
        test_ir(ScriptMLIR)
    end

    @testset "several bindings in one task" begin
        ctx = MLIR.IR.Context()
        MLIR.IR.activate(ctx)
        sctx = ScriptMLIR.IR.Context()
        ScriptMLIR.IR.activate(sctx)
        @test MLIR.IR.current_context() === ctx
        @test ScriptMLIR.IR.current_context() === sctx
        ScriptMLIR.IR.deactivate(sctx)
        ScriptMLIR.IR.dispose(sctx)
        @test !ScriptMLIR.IR.has_context()
        @test MLIR.IR.current_context() === ctx
        MLIR.IR.deactivate(ctx)
        MLIR.IR.dispose(ctx)
    end

    @testset "macro errors" begin
        expand(ex) = macroexpand(@__MODULE__, ex)
        @test_throws "inside a module named `API`" expand(:(@include_mlir_api libmlir = "x" version = v"21"))
        @test_throws "needs a module `API`" expand(:(@include_mlir_ir))
        @test !isempty(MLIRGenerator.available_versions())

        mod = Module(:API)
        @test_throws "no bindings for MLIR 99" macroexpand(mod, :($MLIRGenerator.@include_mlir_api libmlir = "x" version = v"99"))
        @test_throws "missing argument `libmlir" macroexpand(mod, :($MLIRGenerator.@include_mlir_api version = v"21"))
        @test_throws "not defined" macroexpand(mod, :($MLIRGenerator.@include_mlir_api libmlir = nolib version = v"21"))
        @test_throws "dotted path" macroexpand(mod, :($MLIRGenerator.@include_mlir_api libmlir = f() version = v"21"))
    end
end
