# Rewrites the Clang.jl-generated FFI bindings so that every function takes a `Session` as first argument and resolves the
# _libMLIR_ library from it.
#
#     function f(a, b)
#         @ccall (mlir_c).f(a::A, b::B)::T
#     end
#
# becomes
#
#     @generated function f(session::Session, a, b)
#         return :(@ccall $(ccall_lib(session)).f(a::A, b::B)::T)
#     end
#
# Since Julia 1.13, the library expression of `@ccall` must be a bare identifier, a global reference or a literal, so it
# cannot be computed from a (local) argument at runtime. Instead, `ccall_lib` maps the `Session` type to a literal path or a
# `GlobalRef` at generation time and splices it into the `@ccall`.
#
# The rewrite works on the printed source (instead of on the Clang.jl `Expr`s) so that the docstrings and formatting of
# the generated file are kept, and so that it can be (re)applied to already generated files:
#
#     julia bindings/sessionize.jl src/API/*/libMLIR_h.jl

const SESSION_ARG = "session"
const LIBRARY_PLACEHOLDER = "(mlir_c)"

# names used by the generator body; a C argument with one of these names would shadow them
const RESERVED_ARGS = ("session", "Session", "ccall_lib")

function split_args(args::AbstractString)
    isempty(strip(args)) && return String[]
    return map(x -> String(strip(x)), split(args, ','))
end

function sessionize_signature(name, args)
    return string(name, '(', join([SESSION_ARG; split_args(args)], ", "), ')')
end

"""
    sessionize(source::AbstractString) -> String

Rewrite every binding in `source` whose body is a single `@ccall (mlir_c).f(...)::T` into a `@generated` function that takes
a `Session` as first argument. Already rewritten bindings are left untouched, so the transformation is idempotent.
Throws if a function body contains a `@ccall` with an unexpected form.
"""
function sessionize(source::AbstractString)
    lines = split(source, '\n')
    out = String[]
    # docstring signature lines to fix, as `name => index in out`
    doc_signatures = Dict{String,Int}()
    nrewritten = 0

    i = 1
    while i <= length(lines)
        line = lines[i]

        # docstring signature line, i.e. `    f(a, b)` right after an opening `"""`
        if line == "\"\"\"" && i < length(lines)
            m = match(r"^    ([A-Za-z_][A-Za-z0-9_!]*)\((.*)\)$", lines[i + 1])
            push!(out, line)
            if !isnothing(m)
                push!(out, lines[i + 1])
                doc_signatures[m[1]] = length(out)
                i += 2
            else
                i += 1
            end
            continue
        end

        # signature, either `function f(a, b)` or (when too long) `function f(\n    a, b\n)`
        m = match(r"^function ([A-Za-z_][A-Za-z0-9_!]*)\((.*)\)$", line)
        mm = match(r"^function ([A-Za-z_][A-Za-z0-9_!]*)\($", line)
        if !isnothing(m)
            name, args = m[1], m[2]
            header_end = i
            multiline = false
        elseif !isnothing(mm)
            name = mm[1]
            header_end = findnext(==(")"), lines, i + 1)
            isnothing(header_end) && error("unterminated signature of `$name`")
            args = join(strip.(lines[(i + 1):(header_end - 1)]), " ")
            multiline = true
        else
            push!(out, line)
            i += 1
            continue
        end

        # collect body until the closing `end`
        j = header_end + 1
        while j <= length(lines) && lines[j] != "end"
            j += 1
        end
        j > length(lines) && error("unterminated function `$name`")
        body = lines[(header_end + 1):(j - 1)]

        prefix = "    @ccall $LIBRARY_PLACEHOLDER.$name("
        if isempty(body) || !startswith(body[1], prefix)
            # not a binding (e.g. hand-written helper in the prologue)
            any(l -> occursin("@ccall", l), body) && error("unexpected `@ccall` form in `$name`:\n$(join(body, '\n'))")
            append!(out, lines[i:j])
            i = j + 1
            continue
        end

        for arg in split_args(args)
            arg in RESERVED_ARGS && error("argument name `$arg` of `$name` clashes with the generator")
        end

        new_body = copy(body)
        new_body[1] = string(
            "    return :(@ccall \$(ccall_lib($SESSION_ARG)).", name, '(', chopprefix(body[1], prefix)
        )
        new_body[end] = new_body[end] * ")"

        if multiline
            push!(out, "@generated function $name(")
            push!(out, "    $SESSION_ARG::Session,")
            append!(out, lines[(i + 1):header_end])
        else
            push!(out, string("@generated function ", name, '(', join(["$SESSION_ARG::Session"; split_args(args)], ", "), ')'))
        end
        append!(out, new_body)
        push!(out, "end")
        nrewritten += 1

        # fix docstring signature
        if haskey(doc_signatures, name)
            k = doc_signatures[name]
            dm = match(r"^    ([A-Za-z_][A-Za-z0-9_!]*)\((.*)\)$", out[k])
            out[k] = "    " * sessionize_signature(dm[1], dm[2])
        end

        i = j + 1
    end

    occursin(LIBRARY_PLACEHOLDER, join(out, '\n')) &&
        error("some `@ccall $LIBRARY_PLACEHOLDER` sites were not rewritten")

    return join(out, '\n'), nrewritten
end

"""
    sessionize_file(path)

Apply [`sessionize`](@ref) to the file at `path` in-place.
"""
function sessionize_file(path)
    source = read(path, String)
    result, n = sessionize(source)
    write(path, result)
    @info "Sessionized $n bindings" path
    return n
end

if abspath(PROGRAM_FILE) == @__FILE__
    foreach(sessionize_file, ARGS)
end
