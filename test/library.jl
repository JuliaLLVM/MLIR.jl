using MLIR
using MLIR: IR, API
using MLIR_jll
using Test

# bindings included with `MLIR.@bindings`: here, MLIR.jl's own for the version of
# MLIR_jll, as if they were those of another library
module OwnBindings
    using MLIR
    MLIR.@bindings joinpath(pkgdir(MLIR), "src", "API",
                            string(MLIR.Library(:jll).version.major), "libMLIR_h.jl")
end

@testset "libraries" begin
    jll = MLIR.Library(:jll)
    @test jll === MLIR.library()
    @test jll.version == MLIR.MLIR_VERSION[]

    # the same library, registered again with bindings of its own
    other = MLIR.register_library!(:other, MLIR_jll.mlir_c_path;
                                   version=jll.version, api=OwnBindings)
    @test MLIR.Library(:other) === other
    @test MLIR.register_library!(:other, MLIR_jll.mlir_c_path;
                                 version=jll.version, api=OwnBindings) === other
    @test_throws "already registered" MLIR.register_library!(:other, MLIR_jll.mlir_c_path)
    @test_throws "no MLIR library is registered" MLIR.Library(:nonexistent)

    @test :mlirContextCreate in OwnBindings.__mlir_functions
    @test !isempty(OwnBindings.__mlir_symbols)

    function context(lib)
        MLIR.library!(lib) do
            registry = IR.DialectRegistry()
            API.mlirRegisterAllDialects(registry)
            IR.Context(registry; library=lib)
        end
    end
    ctx_jll = context(jll)
    ctx_other = context(other)
    @test ctx_jll.library === jll
    @test ctx_other.library === other

    # outside of a context, with contexts of several libraries, which library a call is for
    # is ambiguous
    @test_throws "ambiguous" MLIR.library()
    IR.@with_context ctx_other begin
        @test MLIR.library() === other
        @test MLIR.version() == other.version
        IR.@with_context ctx_jll begin
            @test MLIR.library() === jll
        end
        @test MLIR.library() === other

        mod = parse(IR.Module, "func.func private @f(i32) -> i32")
        op = IR.Operation(mod)
        @test occursin("func.func private @f", string(op))
        # the context of an object maps back to its library
        @test IR.context(op).library === other
    end
    # modules and operations remember their library, so they can be used outside of
    # their context's block
    mod = IR.@with_context ctx_other parse(IR.Module, "func.func private @g()")
    @test mod.library === other
    @test IR.Operation(mod).library === other
    @test occursin("func.func private @g", string(mod))

    MLIR.library!(other) do
        @test MLIR.library() === other
    end

    # arguments of different libraries
    @test_throws "belongs to MLIR library :jll, but is used with :other" API.mlirOperationEqual(
        IR.Operation(mod), IR.@with_context(ctx_jll, IR.Operation(parse(IR.Module, "module {}"))))

    # calls with a context use its library, wherever they are made
    @test API.mlirContextGetNumRegisteredDialects(ctx_other) ==
          API.mlirContextGetNumRegisteredDialects(ctx_jll) > 0

    # functions that the library doesn't have
    @test_throws "is not available in the bindings" API.call(:noSuchFunction, ctx_other)

    # with contexts of only one library, all objects belong to it
    IR.dispose(ctx_other)
    @test MLIR.library() === jll
    @test occursin("i32", string(IR.Type(Int32; context=ctx_jll)))
    IR.dispose(ctx_jll)
end

@testset "rewriting bindings" begin
    symbols = Symbol[]
    functions = Set{Symbol}()
    ex = :(function mlirFoo(x, y)
        @ccall (whatever_library).mlirFoo(x::Cint, y::Ptr{Cvoid})::Cint
    end)
    def = MLIR.rewrite_bindings(ex, symbols, functions)
    @test symbols == [:mlirFoo]
    @test functions == Set([:mlirFoo])
    @test def.args[1].args[2].args[1] === :__lib
    @test occursin("fptr(__lib, 1)", string(def))
    # types that are defined already are skipped
    @test MLIR.rewrite_bindings(:(struct MlirContext; ptr::Ptr{Cvoid}; end), symbols,
                                functions, ==(:MlirContext)) === nothing
    @test MLIR.rewrite_bindings(:(using CEnum: CEnum), symbols, functions) === nothing
end
