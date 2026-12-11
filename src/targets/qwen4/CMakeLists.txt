# Private Qwen4 Program; not yet selectable through Engine.
add_library(ninfer_qwen4_program STATIC
  impl/engine/engine_program.cpp
  impl/runtime/forward.cpp
  impl/runtime/layouts.cpp
  impl/runtime/program.cpp
  impl/runtime/state.cpp
  impl/runtime/qsa_state.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_program)
target_link_libraries(ninfer_qwen4_program PUBLIC ninfer_qwen4_ple_upload ninfer_qwen4_resident_experts)

add_executable(ninfer_qwen4_prefill_dump
  ${PROJECT_SOURCE_DIR}/tools/parity/qwen4_35b_a3b/prefill_dump.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_prefill_dump)
target_link_libraries(ninfer_qwen4_prefill_dump PRIVATE
  ninfer_qwen4_program ninfer_qwen4_35b_a3b_bindings)

add_executable(ninfer_qwen4_decode_qual
  ${PROJECT_SOURCE_DIR}/tools/parity/qwen4_35b_a3b/decode_qual.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_decode_qual)
target_link_libraries(ninfer_qwen4_decode_qual PRIVATE
  ninfer_qwen4_program ninfer_qwen4_35b_a3b_bindings ninfer_r9700_qwen3_8_27b_runtime)
# Fault injection stays in the private qualifier, outside the Program hot path.
target_link_options(ninfer_qwen4_decode_qual PRIVATE "LINKER:--wrap=hipMemcpyAsync")
