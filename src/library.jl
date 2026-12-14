# MLIR libraries
#
# MLIR.jl can use several MLIR libraries in one process: MLIR_jll's, which is built against
# Julia's LLVM, and others that link LLVM and MLIR statically and export only the C API
# (e.g., one that also contains out-of-tree dialects, or Reactant's). Such libraries can be
# built from a different version of LLVM than Julia's, and they don't interfere with each
# other or with Julia's LLVM.
#
# The C API wrappers call through a table of function pointers per library, instead of
# naming the library in `ccall`. Bindings are generated per version of MLIR (`src/API/N`),
# and a library whose C API doesn't match any of them (e.g., a development snapshot, or a
# library with more C API than upstream's) brings its own, included with `@bindings`.

"""
    MLIR.Library

An MLIR library that MLIR.jl can use. Libraries are registered under a name with
[`MLIR.register_library!`](@ref), and looked up by calling `MLIR.Library(name)`. The
default library, `:jll`, is MLIR_jll's.

Contexts remember the library that created them, and API calls with a context argument use
that library. Other calls use the current library: that of the most recently activated
context or [`MLIR.library!`](@ref) block, or the default library. Objects other than
contexts (operations, types, ...) don't remember their library, so they have to be used
while their library is current, typically inside a `@with_context` block.

# Properties

    lib.name
    lib.path
    lib.version
"""
mutable struct Library
    const name::Symbol
    const path::String
    const version::VersionNumber
    # the bindings to call the library with, or `nothing` for the built-in bindings of its
    # version (see `@bindings`)
    const api::Union{Nothing,Core.Module}
    handle::Ptr{Cvoid}
    # the address of each function of the bindings, by slot, or `C_NULL` when the library
    # does not provide it
    table::Vector{Ptr{Cvoid}}
end

Base.show(io::IO, lib::Library) = print(io, "MLIR.Library(:", lib.name, ")")
function Base.show(io::IO, ::MIME"text/plain", lib::Library)
    print(io, "MLIR ", lib.version, " library :", lib.name, " at ", lib.path)
    lib.api === nothing || print(io, " (bindings: ", lib.api, ")")
end


## bindings

# the functions that bindings call, by slot. the built-in bindings share one set of slots;
# bindings included with `@bindings` have their own, kept in the module that includes them
# (so that they are part of that module's precompilation image).
const builtin_symbols = Symbol[]
# the names of the functions of the built-in bindings that call the library (as opposed
# to, e.g., enums)
const builtin_functions = Set{Symbol}()
# the return type of each function of the built-in bindings, by version: the C type, as an
# expression to evaluate in the module of the bindings
const builtin_returns = Dict{String,Dict{Symbol,Any}}()

binding_symbols(lib::Library) =
    lib.api === nothing ? builtin_symbols : getglobal(lib.api, :__mlir_symbols)::Vector{Symbol}

# rewrite a top-level expression of generated bindings: functions take the library to call
# as their first argument, and call it through its table. `skip` drops definitions of
# names it returns `true` for, e.g., types that MLIR.jl defines itself.
function rewrite_bindings(ex, symbols::Vector{Symbol}, functions::Set{Symbol},
                          skip=Returns(false), returns=nothing)
    if Meta.isexpr(ex, :macrocall) && ex.args[1] == GlobalRef(Core, Symbol("@doc"))
        # documented definition
        def = rewrite_bindings(ex.args[end], symbols, functions, skip, returns)
        def === nothing && return nothing
        return Expr(:macrocall, ex.args[1:(end - 1)]..., def)
    elseif Meta.isexpr(ex, :function)
        sig, body = ex.args
        name = sig.args[1]::Symbol
        has_ccall(body) || return ex
        push!(functions, name)
        returns === nothing || (returns[name] = ccall_rettype(body))
        sig = Expr(:call, name, :(__lib::$(GlobalRef(MLIR, :Library))), sig.args[2:end]...)
        return Expr(:function, sig, rewrite_ccalls(body, symbols, name))
    elseif Meta.isexpr(ex, :using)
        # dependencies are provided by `@bindings`, or the module of the built-in bindings
        return nothing
    elseif defined_name(ex) !== nothing && skip(defined_name(ex))
        return nothing
    else
        return ex
    end
end

defined_name(ex) =
    if Meta.isexpr(ex, :struct)
        name = ex.args[2]
        Meta.isexpr(name, :<:) ? name.args[1] : name
    elseif Meta.isexpr(ex, :const) && Meta.isexpr(ex.args[1], :(=)) &&
           ex.args[1].args[1] isa Symbol
        ex.args[1].args[1]
    else
        nothing
    end

has_ccall(ex) = ex isa Expr && (is_ccall(ex) || any(has_ccall, ex.args))
function ccall_rettype(ex)
    ex isa Expr || return nothing
    is_ccall(ex) && return ex.args[end].args[2]
    for arg in ex.args
        T = ccall_rettype(arg)
        T === nothing || return T
    end
    return nothing
end
is_ccall(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@ccall")

# `@ccall (lib).name(arg::T, ...)::R` -> `ccall(fptr(__lib, slot), R, (T, ...), arg, ...)`,
# whatever `lib` is
function rewrite_ccalls(ex, symbols::Vector{Symbol}, fname)
    ex isa Expr || return ex
    if is_ccall(ex)
        call = ex.args[end]
        Meta.isexpr(call, :(::)) || error("unsupported @ccall in $fname")
        target, rettyp = call.args
        Meta.isexpr(target, :call) && Meta.isexpr(target.args[1], :.) ||
            error("unsupported @ccall in $fname")
        cname = target.args[1].args[2].value::Symbol
        slot = findfirst(==(cname), symbols)
        if slot === nothing
            push!(symbols, cname)
            slot = length(symbols)
        end
        args = target.args[2:end]
        all(arg -> Meta.isexpr(arg, :(::)), args) || error("unsupported @ccall in $fname")
        return Expr(:call, :ccall, :($(GlobalRef(MLIR, :fptr))(__lib, $slot)), rettyp,
                    Expr(:tuple, map(arg -> arg.args[2], args)...),
                    map(arg -> arg.args[1], args)...)
    end
    return Expr(ex.head, map(arg -> rewrite_ccalls(arg, symbols, fname), ex.args)...)
end

"""
    MLIR.@bindings path

Include bindings of the MLIR C API generated by MLIR.jl's generator (`bindings/`) for a
library whose C API differs from upstream's, into the current module, which can then be
passed as the `api` of [`MLIR.register_library!`](@ref). The library the generated code
names in its `ccall`s doesn't matter: it calls the library it is used with.

Types that MLIR.jl defines (`MLIR.API.Types`) are used instead of the bindings' own.
"""
macro bindings(path)
    quote
        const __mlir_symbols = Symbol[]
        const __mlir_functions = Set{Symbol}()
        # the bindings' dependencies, which the including package may not depend on
        const CEnum = $(GlobalRef(MLIR, :CEnum))
        using .CEnum: @cenum
        const __MLIRTypes = $(GlobalRef(MLIR, :API)).Types
        using .__MLIRTypes
        include(
            ex -> $(GlobalRef(MLIR, :rewrite_bindings))(
                ex, __mlir_symbols, __mlir_functions,
                name -> isdefined(__MLIRTypes, name)),
            $path)
    end |> esc
end


## function tables

@inline function fptr(lib::Library, slot::Int)
    ptr = @inbounds lib.table[slot]
    ptr == C_NULL && throw_missing(lib, slot)
    return ptr
end

@noinline function throw_missing(lib::Library, slot::Int)
    name = binding_symbols(lib)[slot]
    lib.handle == C_NULL && error("$name is not available: MLIR library :$(lib.name) is not loaded")
    throw(MLIRException("$name is not available in MLIR library :$(lib.name) ($(lib.path))"))
end

"""
    MLIR.dlsym(lib, name) -> Ptr{Cvoid}

The address of the function `name` of `lib`, for functions that the bindings don't cover,
e.g., the C API of out-of-tree dialects.
"""
function dlsym(lib::Library, name::Symbol)
    lib.handle == C_NULL && error("MLIR library :$(lib.name) is not loaded")
    return Libdl.dlsym(lib.handle, name)
end

function load!(lib::Library)
    # the library may export LLVM's C API as well as MLIR's, so don't let its symbols
    # resolve to another library's (e.g., Julia's LLVM)
    lib.handle = Libdl.dlopen(lib.path, Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL | Libdl.RTLD_DEEPBIND)
    lib.table = map(binding_symbols(lib)) do name
        ptr = Libdl.dlsym(lib.handle, name; throw_error=false)
        ptr === nothing ? C_NULL : ptr
    end
    return lib
end

# the version of LLVM a library was built from, if it exports `LLVMGetVersion`
function library_version(path::String)
    handle = Libdl.dlopen(path, Libdl.RTLD_LAZY | Libdl.RTLD_LOCAL | Libdl.RTLD_DEEPBIND)
    f = Libdl.dlsym(handle, :LLVMGetVersion; throw_error=false)
    f === nothing && return nothing
    major, minor, patch = Ref{Cuint}(), Ref{Cuint}(), Ref{Cuint}()
    ccall(f, Cvoid, (Ptr{Cuint}, Ptr{Cuint}, Ptr{Cuint}), major, minor, patch)
    return VersionNumber(major[], minor[], patch[])
end


## registry

const libraries = Dict{Symbol,Library}()
const libraries_lock = ReentrantLock()

# whether a library other than the default one has been registered, to skip looking at the
# current library in processes that only use one
const multiple_libraries = Threads.Atomic{Bool}(false)

"""
    MLIR.register_library!(name, path; version, api=nothing) -> MLIR.Library

Load the MLIR library at `path` and register it under `name`. The library has to link LLVM
and MLIR statically and only export their C API, so that it doesn't clash with Julia's
LLVM or other MLIR libraries.

`version` defaults to the version the library reports through `LLVMGetVersion`, if it
exports that. `api` is the module of the bindings to call the library with (see
[`MLIR.@bindings`](@ref)); by default, MLIR.jl's bindings for its version.

Registering a library under a name that is in use returns the library registered before
if it is the same, and throws otherwise.
"""
function register_library!(name::Symbol, path::AbstractString;
                           version::Union{Nothing,VersionNumber}=nothing,
                           api::Union{Nothing,Core.Module}=nothing)
    path = realpath(path)
    lock(libraries_lock) do
        if haskey(libraries, name)
            lib = libraries[name]
            lib.path == path && lib.api === api &&
                (version === nothing || lib.version == version) && return lib
            error("an MLIR library is already registered as :$name ($(lib.path))")
        end
        version = something(version, library_version(path), Some(nothing))
        version === nothing &&
            error("the version of MLIR library $path is unknown; pass it as `version`")
        if api === nothing && !(MLIR_VERSION_MIN <= version < VersionNumber(MLIR_VERSION_MAX.major + 1))
            error("MLIR.jl has no bindings for MLIR $version; pass bindings as `api`")
        end
        lib = Library(name, path, version, api, C_NULL, Ptr{Cvoid}[])
        load!(lib)
        libraries[name] = lib
        name === :jll || (multiple_libraries[] = true)
        return lib
    end
end

function Library(name::Symbol)
    name === :jll && return default_library()
    lock(libraries_lock) do
        get(libraries, name) do
            error("no MLIR library is registered as :$name")
        end
    end
end

# the default library: MLIR_jll's. registered lazily, as it is only known at run time.
const default_library_ref = Ref{Library}()
function default_library()
    isassigned(default_library_ref) && return default_library_ref[]
    lock(libraries_lock) do
        if !isassigned(default_library_ref)
            default_library_ref[] = register_library!(:jll, MLIR_jll.mlir_c_path;
                                                      version=MLIR_VERSION[])
        end
    end
    return default_library_ref[]
end


## the current library

# a stack of libraries in task local storage, pushed by activating contexts and by
# `library!` blocks
function library_stack()
    get!(task_local_storage(), :MLIR_jl_library_stack) do
        Library[]
    end::Vector{Library}
end

push_library!(lib::Library) = (push!(library_stack(), lib); nothing)
function pop_library!(lib::Library)
    stack = library_stack()
    last(stack) === lib || error("deactivating the wrong MLIR library")
    pop!(stack)
    return nothing
end

"""
    MLIR.library() -> MLIR.Library

The current MLIR library: that of the most recently activated context or
[`MLIR.library!`](@ref) block, or the default library.
"""
@inline function library()
    multiple_libraries[] || return default_library()
    return current_library()
end

@noinline function current_library()
    tls = task_local_storage()
    stack = get(tls, :MLIR_jl_library_stack, nothing)
    (stack === nothing || isempty(stack)) && return default_library()
    return last(stack::Vector{Library})
end

"""
    MLIR.library!(f, lib)

Call `f` with `lib` as the current library, e.g., to create a context with it.
"""
function library!(f, lib::Library)
    push_library!(lib)
    try
        return f()
    finally
        pop_library!(lib)
    end
end
library!(f, name::Symbol) = library!(f, Library(name))

"""
    MLIR.version() -> VersionNumber

The version of the current MLIR library.
"""
version() = library().version

# the library an argument of an API function belongs to, for objects that remember it
argument_library(@nospecialize(x)) = nothing

# the library to call: that of the arguments, if they remember one, or the current one
@inline function route_library(args...)
    multiple_libraries[] || return default_library()
    lib = tagged_library(args...)
    return lib === nothing ? current_library() : lib
end
@inline tagged_library() = nothing
@inline function tagged_library(x, rest...)
    lib = argument_library(x)
    return lib === nothing ? tagged_library(rest...) : lib
end
