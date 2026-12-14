module MLIRMLIR_jllExt

# MLIR_jll's library, built against Julia's LLVM, registered as `:jll`. It is what MLIR.jl
# uses when no other library is loaded, or before any contexts exist.

using MLIR
using MLIR_jll: MLIR_jll

function __init__()
    MLIR.register_library!(:jll, MLIR_jll.mlir_c_path; version=MLIR.MLIR_VERSION[])
end

end
