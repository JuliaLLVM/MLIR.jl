
"""
    LibRef{M,S}

Reference to the global variable `M.S` that holds the _libMLIR-C_ library to call, either as a path `String` (e.g. a JLL
product like `MLIR_jll.mlir_c`) or as a `Libdl.LazyLibrary`.

The variable is read at runtime, so the library path can be computed in the owner module's `__init__` (as JLL packages do)
and precompile caches stay relocatable.
"""
struct LibRef{M,S} end

"""
    Session{P,V}

An object for statically encoding the _libMLIR-C_ library to call and its version on its type parameters.

  - `P` identifies the library, either:
      + a [`LibRef{M,S}`](@ref LibRef), i.e. a reference to a global variable `M.S` holding the library (recommended),
      + or a `Symbol` with the absolute path to the library.
  - `V` is the major version of _libMLIR-C_ as an `Int`.

The FFI bindings (`MLIR.API`) take a `Session` as first argument. `P` is spliced in the `@ccall` sites at compile-time,
so calls are as fast as a regular `@ccall`, and `V` is used to dispatch to the bindings of the corresponding MLIR version,
so calling a function that is not present in that version throws a `MethodError`.

# Choosing the library

Packages that ship their own _libMLIR-C_ should create a `Session` from a global variable that holds the library:

```julia
const SESSION = MLIR.Session(MyCompiler_jll, :libMLIR_C, v"22")
```

!!! warning

    A `Session` created from a path (i.e. `Session("/path/to/libMLIR-C.so", 21)`) bakes the path in its type and thus, in
    any precompile cache that refers to it. Prefer a [`LibRef`](@ref) if the library path can change after precompilation
    (e.g. relocated depots, JLL artifacts, PackageCompiler sysimages).
"""
struct Session{P,V}
    function Session{P,V}() where {P,V}
        (P isa Symbol || (P isa DataType && P <: LibRef)) ||
            throw(ArgumentError("library parameter of `Session` must be a `Symbol` path or a `LibRef`, got $P"))
        V isa Int || throw(ArgumentError("version parameter of `Session` must be an `Int`, got $(repr(V))"))
        return new{P,V}()
    end
end

Session{P}(version::Integer) where {P} = Session{P,Int(version)}()
Session{P}(version::VersionNumber) where {P} = Session{P,Int(version.major)}()

Session(path::Union{Symbol,AbstractString}, version) = Session{Symbol(path)}(version)
Session(ref::GlobalRef, version) = Session{LibRef{ref.mod,ref.name}}(version)
Session(mod::Module, name::Symbol, version) = Session(GlobalRef(mod, name), version)

"""
    ccall_lib(::Type{<:Session})

Return the library expression to splice in the `@ccall` sites of the bindings: a literal path `String` or a `GlobalRef`.

!!! note

    This function is called from the generators of the `@generated` bindings, so it must be pure and it cannot be
    extended by other packages (generators only see the methods defined before them).
"""
function ccall_lib end

ccall_lib(::S) where {S<:Session} = ccall_lib(S)
ccall_lib(::Type{Session{P,V}}) where {P,V} = _ccall_lib(P)
_ccall_lib(path::Symbol) = String(path)
_ccall_lib(::Type{LibRef{M,S}}) where {M,S} = GlobalRef(M, S)

"""
    mlir_library(::Session)

Return the library encoded in the [`Session`](@ref): a path `String` or the value of the referenced global variable.
"""
function mlir_library end

mlir_library(::S) where {S<:Session} = mlir_library(S)
mlir_library(::Type{Session{P,V}}) where {P,V} = _mlir_library(P)
_mlir_library(path::Symbol) = String(path)
_mlir_library(::Type{LibRef{M,S}}) where {M,S} = getglobal(M, S)

"""
    mlir_path(::Session)

Return the path to the _libMLIR-C_ encoded in the [`Session`](@ref).
"""
function mlir_path end

mlir_path(::S) where {S<:Session} = mlir_path(S)
mlir_path(S::Type{<:Session}) = _mlir_path(mlir_library(S))
_mlir_path(path::AbstractString) = String(path)
_mlir_path(lib) = Libdl.dlpath(Libdl.dlopen(lib))

"""
    mlir_version(::Session)

Return the version of the _libMLIR-C_ encoded in the [`Session`](@ref).
"""
function mlir_version end

mlir_version(::S) where {S<:Session} = mlir_version(S)
mlir_version(::Type{Session{P,V}}) where {P,V} = VersionNumber(V)

Base.show(io::IO, ::Session{P,V}) where {P,V} = print(io, "MLIR.Session(", _show_lib(P), ", ", V, ")")
_show_lib(path::Symbol) = repr(String(path))
_show_lib(::Type{LibRef{M,S}}) where {M,S} = string(M, '.', S)

const MLIR_VERSION_MIN = v"14"
const MLIR_VERSION_MAX = v"21"

# The default session uses `MLIR_jll`'s `mlir_c` (whose path is computed at runtime by JLLWrappers) and Julia's LLVM version.
# Both can be overridden with preferences (`MLIR_C_PATH` and `MLIR_VERSION`), but packages that need a different libMLIR-C
# should create their own `Session` instead.
const DEFAULT_SESSION = let
    version = @load_preference("MLIR_VERSION", nothing)
    version = isnothing(version) ? Base.libllvm_version : VersionNumber(version)
    path = @load_preference("MLIR_C_PATH", nothing)
    isnothing(path) ? Session(MLIR_jll, :mlir_c, version) : Session(path, version)
end

"""
    default_session()

Return the default [`Session`](@ref): `MLIR_jll`'s _libMLIR-C_ with the version of Julia's LLVM, unless overridden with
the `MLIR_C_PATH` and `MLIR_VERSION` preferences.
"""
default_session() = DEFAULT_SESSION
