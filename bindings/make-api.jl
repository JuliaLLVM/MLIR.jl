using Pkg
import BinaryBuilderBase:
    PkgSpec, Prefix, temp_prefix, setup_dependencies, cleanup_dependencies, destdir
using Clang.Generators
using Clang: Clang, CLLinkageSpec, children
using ArgParse

# Add support for extern "C" blocks - Clang.jl doesn't handle these by default
# We need to recurse into the children of the linkage spec to process the declarations inside
# With --include-dir, only the declarations of the headers being wrapped are collected, not
# those of headers they include, like the C++ standard library's. Of LLVM's C API, which a
# self-contained MLIR library doesn't export, only the types are.
const INCLUDE_DIRS = String[]
const TYPE_ONLY_DIRS = String[]
function Generators.collect_top_level_nodes!(
    nodes::Vector{ExprNode}, cursor::CLLinkageSpec, options
)
    for child in children(cursor)
        file = Clang.get_filename(child)
        if !isempty(INCLUDE_DIRS)
            wrapped = any(dir -> startswith(file, dir), INCLUDE_DIRS)
            types_only = any(dir -> startswith(file, dir), TYPE_ONLY_DIRS)
            (wrapped || (types_only && !(child isa Clang.CLFunctionDecl))) || continue
        end
        Generators.collect_top_level_nodes!(nodes, child, options)
    end
    return nodes
end

s = ArgParseSettings()
#! format: off
@add_arg_table s begin
    "--julia-version"
        help = "Target Julia version."
        arg_type = String
        default = "1.10"
    "--llvm-version"
        help = "Target LLVM version."
        arg_type = String
    "--include-dir"
        help = "Generate bindings for the headers in this directory, e.g., those of a JLL that provides an MLIR library, instead of those of LLVM_full_jll."
        arg_type = String
    "--extra-headers"
        help = "Subdirectories of --include-dir with the C API of out-of-tree dialects to generate bindings for too, separated by commas."
        arg_type = String
        default = ""
    "--output"
        help = "The file to write the bindings to, with --include-dir."
        arg_type = String
end
#! format: on

parsed_args = parse_args(ARGS, s)

julia_version = VersionNumber(parsed_args["julia-version"])
println("Using Julia $julia_version")

llvm_version = parsed_args["llvm-version"]

llvm_versions = if parsed_args["llvm-version"] !== nothing
    [VersionNumber(parsed_args["llvm-version"])]
else
    [
        v"14.0.6+4",
        v"15.0.7+9",
        v"16.0.6+5",
        v"17.0.6+5",
        v"18.1.7+4",
        v"19.1.7+1",
        v"20.1.8+0",
        v"21.1.8+0",
        v"22.1.8+2",
        v"23.1.4+3",
    ]
end

const OPTIONS = load_options(joinpath(@__DIR__, "wrap.toml"))

@add_def off_t
@add_def MlirTypesCallback


function generate(include_dir, output_file_path, extra_header_dirs=String[])
    options = deepcopy(OPTIONS)
    isdir(dirname(output_file_path)) || mkpath(dirname(output_file_path))
    options["general"]["output_file_path"] = output_file_path

    libmlir_header_dir = joinpath(include_dir, "mlir-c")
    args = Generators.get_default_args(get_triple(); is_cxx=true)
    push!(args, "-I$include_dir")
    push!(args, "-xc++")

    headers = detect_headers(
        libmlir_header_dir, args, Dict(), endswith("Python/Interop.h")
    )
    for dir in extra_header_dirs
        append!(headers, detect_headers(joinpath(include_dir, dir), args, Dict()))
    end
    ctx = create_context(headers, args, options)

    # build without printing so we can do custom rewriting
    build!(ctx, BUILDSTAGE_NO_PRINTING)

    # anonymous enums give some problems...
    # specifically when no explicit type is given (thus `int`) and unsigned literals are used
    # check https://github.com/JuliaInterop/Clang.jl/issues/572
    filter!(get_nodes(ctx.dag)) do node
        !(node isa ExprNode{Clang.Generators.EnumAnonymous, Clang.Generators.CLEnumDecl})
    end

    # print
    build!(ctx, BUILDSTAGE_PRINTING_ONLY)
end

if parsed_args["include-dir"] !== nothing
    output = something(parsed_args["output"], joinpath(pwd(), "libMLIR_h.jl"))
    extra = filter(!isempty, split(parsed_args["extra-headers"], ','))
    root = realpath(parsed_args["include-dir"])
    append!(INCLUDE_DIRS, joinpath.(root, ["mlir-c", "mlir", extra...], ""))
    push!(TYPE_ONLY_DIRS, joinpath(root, "llvm-c", ""))
    println("Generating from $(parsed_args["include-dir"]) into $output")
    generate(parsed_args["include-dir"], output, extra)
    exit()
end

for llvm_version in llvm_versions
    println("Generating... llvm version: $llvm_version")

    temp_prefix() do prefix
        platform = Pkg.BinaryPlatforms.HostPlatform()
        platform["llvm_version"] = string(llvm_version.major)
        platform["julia_version"] = string(julia_version)

        # Note: 1.10
        dependencies = PkgSpec[
            PkgSpec(; name="LLVM_full_jll", version=llvm_version),
        ]

        artifact_paths = setup_dependencies(prefix, dependencies, platform; verbose=true)
        include_dir = joinpath(destdir(prefix, platform), "include")

        # generate MLIR API bindings
        mkpath(joinpath(@__DIR__, "..", "src", "API", string(llvm_version.major)))

        generate(include_dir, joinpath(@__DIR__, "..", "src", "API", string(llvm_version.major), OPTIONS["general"]["output_file_path"]))
    end
end
