using MLIR
using MLIR: API, IR, Session, LibRef
using MLIR.Dialects: arith, func
using MLIR_jll: MLIR_jll
using Test

# a module owning its own libMLIR-C global, as a dependent package (or its JLL) would
module FakeJLL
libMLIR_C = ""
end

default = MLIR.default_session()
major = Int(MLIR.mlir_version(default).major)
path = MLIR_jll.mlir_c
FakeJLL.libMLIR_C = path

@testset "constructors" begin
    @test Session(path, major) === Session{Symbol(path),major}()
    @test Session(path, UInt32(major)) === Session(path, major)
    @test Session(path, VersionNumber(major, 1, 2)) === Session(path, major)
    @test Session(GlobalRef(MLIR_jll, :mlir_c), major) === Session{LibRef{MLIR_jll,:mlir_c},major}()
    @test Session(MLIR_jll, :mlir_c, major) === Session(GlobalRef(MLIR_jll, :mlir_c), major)
    @test_throws ArgumentError Session{1,major}()
    @test_throws ArgumentError Session{:path,21.0}()
    @test_throws ArgumentError Session{:path,UInt32(21)}()
end

@testset "default session" begin
    @test default isa Session{LibRef{MLIR_jll,:mlir_c}}
    @test MLIR.mlir_version(default) == VersionNumber(Base.libllvm_version.major)
    @test MLIR.mlir_path(default) == path
    @test MLIR.mlir_path(Session(FakeJLL, :libMLIR_C, major)) == path
    @test MLIR.mlir_path(Session(path, major)) == path
end

@testset "API with explicit session" for session in
    (default, Session(path, major), Session(FakeJLL, :libMLIR_C, major))
    ctx = API.mlirContextCreate(session)
    @test !IR.mlirIsNull(ctx)
    @test API.mlirContextEqual(session, ctx, ctx)
    API.mlirContextDestroy(session, ctx)
end

@testset "type stability" begin
    @inferred API.mlirStringRefCreateFromCString(default, "mlir")
    @test API.mlirStringRefCreateFromCString(default, "mlir").length == 4

    custom = Session(FakeJLL, :libMLIR_C, major)
    ctx = IR.Context(; session=custom)
    IR.@with_context ctx begin
        # IR functions are type-stable both with the default and with an explicit session
        @inferred IR.Type(Float32)
        @inferred IR.Type(Float32; session=custom)
        t = IR.Type(Float32; session=custom)
        @inferred IR.isf32(t)
        @inferred IR.isf32(t; session=custom)
        @test IR.isf32(t; session=custom)
    end
    IR.dispose(ctx; session=custom)
end

@testset "functions not available in the session's version" begin
    # a function available in another version but not in this one
    versioned_function(v, name) = isdefined(getfield(API, Symbol(:v, v)), name) &&
        getfield(getfield(API, Symbol(:v, v)), name) isa Function
    name = first(sort!(filter(names(API; all=true)) do name
        !versioned_function(major, name) && any(v -> versioned_function(v, name), API.VERSIONS)
    end))
    f = getfield(API, name)
    @test_throws MethodError f(default)
    msg = sprint(showerror, try
        f(default)
    catch err
        err
    end)
    @test occursin("is not available in MLIR $major", msg)

    # a version without bindings
    @test_throws MethodError API.mlirContextCreate(Session(path, 99))

    # no session-less methods
    @test_throws MethodError API.mlirContextCreate()
end

@testset "types and constants are not wrapped" begin
    @test API.MlirStringCallback === Ptr{Cvoid}
    is_binding(name) = any(API.VERSIONS) do v
        mod = getfield(API, Symbol(:v, v))
        isdefined(mod, name) && getfield(mod, name) isa Function
    end
    wrapped = filter(names(API; all=true)) do name
        isdefined(API, name) && !is_binding(name) || return false
        value = getfield(API, name)
        return value isa Function && parentmodule(value) === API && !startswith(string(name), '#')
    end
    @test sort!(wrapped) == [:__init__, :print_callback]
end

@testset "IR with explicit session" for session in (Session(path, major), Session(FakeJLL, :libMLIR_C, major))
    ctx = IR.Context(; session)
    IR.@with_context ctx begin
        IR.get_or_load_dialect!(IR.DialectHandle(:arith; session); session)
        IR.get_or_load_dialect!(IR.DialectHandle(:func; session); session)

        i32 = IR.Type(Int32; session)
        block = IR.Block([i32], [IR.Location(; session)]; session)
        x = IR.argument(block, 1; session)
        y = IR.result(arith.addi(x, x; session); session)
        push!(block, func.return_([y]; session); session)
        @test IR.nargs(block; session) == 1
        @test ==(IR.type(y; session), i32; session)
    end
    IR.dispose(ctx; session)
end
