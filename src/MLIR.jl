module MLIR

using MLIR_jll: MLIR_jll
using MLIRGenerator: @include_mlir_ir

module API
using MLIRGenerator: @include_mlir_api
@include_mlir_api libmlir = MLIR_jll.mlir_c version = Base.libllvm_version_string
end

@include_mlir_ir

module Dialects
using MLIRGenerator: @include_mlir_dialects
@include_mlir_dialects version = Base.libllvm_version_string
end

end # module MLIR
