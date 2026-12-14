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
[`MLIR.register_library!`](@ref), and looked up by calling `MLIR.Library(name)`. Loading
MLIR_jll registers its library, built against Julia's LLVM, as `:jll`.

Contexts, modules and operations remember the library that created them, and API calls
with such an argument use that library. Other calls use the current library (see
[`MLIR.library`](@ref)). Other objects (types, values, blocks, ...) don't remember their
library: when several libraries have contexts, they have to be used while their library is
current, typically inside an `IR.@with_context` block.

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
    # the version of MLIR.jl's bindings that the library is called with
    const major::Int
    handle::Ptr{Cvoid}
    # the address of each function of MLIR.jl's bindings (`builtin_symbols`), by slot, or
    # `C_NULL` when the library does not provide it
    table::Vector{Ptr{Cvoid}}
    # the same for the library's own bindings (`api.__mlir_symbols`)
    api_table::Vector{Ptr{Cvoid}}
    # for each function of MLIR.jl's bindings (by `builtin_ids`), whether the library's own
    # bindings have to be called instead, as their signature differs or MLIR.jl's lack it
    custom::BitVector
end

Library(name, path, version, api, major) =
    Library(name, path, version, api, major, C_NULL, Ptr{Cvoid}[], Ptr{Cvoid}[], falses(0))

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
# the signature of each function of the built-in bindings, by version: `(R, (T, ...))` of
# its `ccall`, as expressions to evaluate in the module of the bindings
const builtin_signatures = Dict{String,Dict{Symbol,Any}}()
# the functions of the built-in bindings, numbered (see `Library.custom`)
const builtin_ids = Dict{Symbol,Int}()

# rewrite a top-level expression of generated bindings: functions take the library to call
# as their first argument, and call it through its table. `skip` drops definitions of
# names it returns `true` for, e.g., types that MLIR.jl defines itself.
function rewrite_bindings(ex, symbols::Vector{Symbol}, functions::Set{Symbol},
                          skip=Returns(false), signatures=nothing, table=:fptr)
    if Meta.isexpr(ex, :macrocall) && ex.args[1] == GlobalRef(Core, Symbol("@doc"))
        # documented definition
        def = rewrite_bindings(ex.args[end], symbols, functions, skip, signatures, table)
        def === nothing && return nothing
        return Expr(:macrocall, ex.args[1:(end - 1)]..., def)
    elseif Meta.isexpr(ex, :function)
        sig, body = ex.args
        name = sig.args[1]::Symbol
        has_ccall(body) || return ex
        push!(functions, name)
        signatures === nothing || (signatures[name] = ccall_signature(body))
        sig = Expr(:call, name, :(__lib::$(GlobalRef(MLIR, :Library))), sig.args[2:end]...)
        return Expr(:function, sig, rewrite_ccalls(body, symbols, name, table))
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
# `(R, (T, ...))` of the (first) `@ccall f(x::T, ...)::R` in `ex`
function ccall_signature(ex)
    ex isa Expr || return nothing
    if is_ccall(ex)
        target, rettyp = ex.args[end].args
        return (rettyp, Tuple(arg.args[2] for arg in target.args[2:end]))
    end
    for arg in ex.args
        sig = ccall_signature(arg)
        sig === nothing || return sig
    end
    return nothing
end
ccall_rettype(ex) = (sig = ccall_signature(ex); sig === nothing ? nothing : sig[1])

# the type that a type expression of bindings in `mod` stands for
resolve_type(mod::Core.Module, T::Symbol) = getglobal(mod, T)
function resolve_type(mod::Core.Module, T::Expr)
    Meta.isexpr(T, :curly) && return Core.apply_type(map(x -> resolve_type(mod, x), T.args)...)
    return Core.eval(mod, T)
end
resolve_type(mod::Core.Module, T) = T
is_ccall(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@ccall")

# `@ccall (lib).name(arg::T, ...)::R` -> `ccall(fptr(__lib, slot), R, (T, ...), arg, ...)`,
# whatever `lib` is
function rewrite_ccalls(ex, symbols::Vector{Symbol}, fname, table=:fptr)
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
        return Expr(:call, :ccall, :($(GlobalRef(MLIR, table))(__lib, $slot)), rettyp,
                    Expr(:tuple, map(arg -> arg.args[2], args)...),
                    map(arg -> arg.args[1], args)...)
    end
    return Expr(ex.head, map(arg -> rewrite_ccalls(arg, symbols, fname, table), ex.args)...)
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
        const __mlir_signatures = Dict{Symbol,Any}()
        # `Library.custom` for each version of MLIR.jl's bindings, computed when a library
        # is first registered with these bindings (which, when that happens while
        # precompiling, is saved with the module)
        const __mlir_custom = Dict{Tuple{Int,Int},BitVector}()
        # the bindings' dependencies, which the including package may not depend on
        const CEnum = $(GlobalRef(MLIR, :CEnum))
        using .CEnum: @cenum
        const __MLIRTypes = $(GlobalRef(MLIR, :API)).Types
        using .__MLIRTypes
        include(
            ex -> $(GlobalRef(MLIR, :rewrite_bindings))(
                ex, __mlir_symbols, __mlir_functions,
                name -> isdefined(__MLIRTypes, name), __mlir_signatures, :api_fptr),
            $path)
    end |> esc
end


## function tables

@inline function fptr(lib::Library, slot::Int)
    ptr = @inbounds lib.table[slot]
    ptr == C_NULL && throw_missing(lib, builtin_symbols, slot)
    return ptr
end
@inline function api_fptr(lib::Library, slot::Int)
    ptr = @inbounds lib.api_table[slot]
    ptr == C_NULL && throw_missing(lib, api_symbols(lib), slot)
    return ptr
end
api_symbols(lib::Library) = getglobal(lib.api, :__mlir_symbols)::Vector{Symbol}

@noinline function throw_missing(lib::Library, symbols::Vector{Symbol}, slot::Int)
    name = symbols[slot]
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
    lookup(name) = something(Libdl.dlsym(lib.handle, name; throw_error=false), C_NULL)
    lib.table = map(lookup, builtin_symbols)
    lib.custom = falses(length(builtin_ids))
    lib.api === nothing && return lib
    lib.api_table = map(lookup, api_symbols(lib))

    # the functions whose signature in the library's bindings is that in MLIR.jl's (nearly
    # all) are called with MLIR.jl's bindings, which are compiled for them. the others go
    # to the library's bindings, looked up by name.
    cache = getglobal(lib.api, :__mlir_custom)::Dict{Tuple{Int,Int},BitVector}
    lib.custom = get!(cache, (lib.major, length(builtin_ids))) do
        builtin = get(builtin_signatures, string(lib.major), Dict{Symbol,Any}())
        vmod = getglobal(API, Symbol(:v, lib.major))
        api = getglobal(lib.api, :__mlir_signatures)::Dict{Symbol,Any}
        custom = trues(length(builtin_ids))
        for (name, id) in builtin_ids
            haskey(builtin, name) && haskey(api, name) || continue
            custom[id] = !same_signature(vmod, builtin[name], lib.api, api[name])
        end
        custom
    end
    return lib
end

function same_signature(mod1, (R1, Ts1), mod2, (R2, Ts2))
    length(Ts1) == length(Ts2) || return false
    try
        resolve_type(mod1, R1) === resolve_type(mod2, R2) || return false
        return all(((T1, T2),) -> resolve_type(mod1, T1) === resolve_type(mod2, T2),
                   zip(Ts1, Ts2))
    catch
        return false
    end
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

# the library, if only one is registered: then there is nothing to choose, which is most
# processes
const only_library = Ref{Union{Nothing,Library}}(nothing)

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
        major = clamp(version.major, MLIR_VERSION_MIN.major, MLIR_VERSION_MAX.major)
        lib = Library(name, path, version, api, major)
        load!(lib)
        libraries[name] = lib
        only_library[] = length(libraries) == 1 ? lib : nothing
        return lib
    end
end

function Library(name::Symbol)
    lock(libraries_lock) do
        get(libraries, name) do
            hint = name === :jll ? " (MLIR_jll's library is registered when MLIR_jll is loaded)" : ""
            error("no MLIR library is registered as :$name$hint")
        end
    end
end

"""
    MLIR.registered_libraries() -> Vector{MLIR.Library}

The registered MLIR libraries.
"""
registered_libraries() = lock(() -> collect(values(libraries)), libraries_lock)

# A dictionary that is read without locking: it is only written when contexts are created
# or destroyed, by replacing it with an updated copy, while it is read by many API calls.
mutable struct Snapshot{K,V}
    @atomic dict::Dict{K,V}
    const lock::ReentrantLock
end
Snapshot{K,V}() where {K,V} = Snapshot{K,V}(Dict{K,V}(), ReentrantLock())

Base.getindex(s::Snapshot) = @atomic :acquire s.dict

function update!(f, s::Snapshot)
    lock(s.lock) do
        dict = copy(@atomic :acquire s.dict)
        ret = f(dict)
        @atomic :release s.dict = dict
        return ret
    end
end

# the number of live contexts that MLIR.jl created with each library. every MLIR object
# belongs to a context, so if only one library has contexts, every object belongs to it.
const live_contexts = Snapshot{Library,Int}()

function context_created!(lib::Library)
    update!(live_contexts) do dict
        dict[lib] = get(dict, lib, 0) + 1
    end
    return
end

function context_destroyed!(lib::Library)
    update!(live_contexts) do dict
        n = dict[lib] - 1
        n == 0 ? delete!(dict, lib) : (dict[lib] = n)
    end
    return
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

The current MLIR library:

1. the library of the most recently activated context or [`MLIR.library!`](@ref) block;
2. otherwise, the only library that is registered, or the only one that has contexts (all
   MLIR objects belong to a context, so they belong to that library);
3. otherwise, before any contexts exist, MLIR_jll's library (`:jll`), if it is loaded.

When several libraries have contexts, there is no current library outside of a context or
`MLIR.library!` block, and API calls that can't tell their library from their arguments
throw.
"""
@inline function library()
    lib = only_library[]
    lib === nothing || return lib
    return current_library()
end

@noinline function current_library()
    tls = task_local_storage()
    stack = get(tls, :MLIR_jl_library_stack, nothing)
    (stack === nothing || isempty(stack)) && return implied_library()
    return last(stack::Vector{Library})
end

function implied_library()
    # the common case, without locking
    live = live_contexts[]
    length(live) == 1 && return only(keys(live))
    return implied_library_slow()
end

@noinline function implied_library_slow()
    lock(libraries_lock) do
        live_contexts = MLIR.live_contexts[]
        isempty(libraries) && throw(MLIRException(
            "no MLIR library is loaded: load MLIR_jll (`using MLIR_jll`) to use its library, or register one with `MLIR.register_library!`"))
        length(live_contexts) == 1 && return only(keys(live_contexts))
        if isempty(live_contexts) && haskey(libraries, :jll)
            return libraries[:jll]
        end
        names = join((":$(l.name)" for l in keys(live_contexts)), ", ", " and ")
        throw(MLIRException(
            isempty(live_contexts) ?
            "several MLIR libraries are loaded ($(join((":$n" for n in keys(libraries)), ", ", " and "))) and none is current: create a context with `IR.Context(...; library)`, or use `MLIR.library!(lib) do ... end`" :
            "several MLIR libraries have contexts ($names), so the library of this call is ambiguous: make one current with `IR.@with_context ctx` or `MLIR.library!(lib) do ... end`"))
    end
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

# the library to call: that of the arguments, if they remember one, or the current one.
# arguments that remember different libraries are an error, which would otherwise crash.
# (`Vararg{Any,N}` everywhere, as Julia doesn't specialize on arguments that are only
# passed on)
@inline function route_library(args::Vararg{Any,N}) where {N}
    lib = only_library[]
    lib === nothing || return lib
    lib = tagged_library(args...)
    lib === nothing && return current_library()
    check_library(lib, args...)
    return lib
end
@inline tagged_library() = nothing
@inline function tagged_library(x, rest::Vararg{Any,N}) where {N}
    lib = argument_library(x)
    return lib === nothing ? tagged_library(rest...) : lib
end
@inline check_library(lib::Library) = nothing
@inline function check_library(lib::Library, x, rest::Vararg{Any,N}) where {N}
    other = argument_library(x)
    other === nothing || other === lib || throw_library_mismatch(x, other, lib)
    return check_library(lib, rest...)
end
@noinline throw_library_mismatch(@nospecialize(x), other::Library, lib::Library) =
    throw(ArgumentError("$(typeof(x)) belongs to MLIR library :$(other.name), but is used with :$(lib.name)"))
