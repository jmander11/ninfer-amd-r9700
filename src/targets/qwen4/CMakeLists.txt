# Stage S8a remains a private Forward; it is not selectable through Engine.
add_library(ninfer_qwen4_forward STATIC
  impl/runtime/forward.cpp
  impl/runtime/layouts.cpp
  impl/runtime/state.cpp
  impl/runtime/qsa_state.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_forward)
target_link_libraries(ninfer_qwen4_forward PUBLIC ninfer_qwen4_ple_upload ninfer_qwen4_resident_experts)

add_executable(ninfer_qwen4_prefill_dump
  ${PROJECT_SOURCE_DIR}/tools/parity/qwen4_35b_a3b/prefill_dump.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_prefill_dump)
target_link_libraries(ninfer_qwen4_prefill_dump PRIVATE ninfer_qwen4_forward ninfer_qwen4_35b_a3b_bindings)
