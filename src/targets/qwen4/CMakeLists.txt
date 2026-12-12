# Target-private Qwen4 runtime.
add_library(ninfer_qwen4_program STATIC
  impl/engine/engine_program.cpp
  impl/runtime/dflash.cpp
  impl/runtime/speculation.cpp
  impl/runtime/speculation_log.cpp
  impl/runtime/expert_route_profile.cpp
  impl/runtime/forward.cpp
  impl/runtime/layouts.cpp
  impl/runtime/program.cpp
  impl/runtime/state.cpp
  impl/runtime/continuation.cpp
  impl/runtime/qsa_state.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_program)
# OutputSession and mask matching live in the shared Qwen frontend, which is currently
# compiled into the Qwen3 runtime archive. No Qwen3 target schedule is called here.
target_link_libraries(ninfer_qwen4_program
  PUBLIC ninfer_qwen4_ple_upload ninfer_qwen4_resident_experts
  PRIVATE ninfer_r9700_qwen3_8_27b_runtime)

add_executable(ninfer_qwen4_prefill_dump
  ${PROJECT_SOURCE_DIR}/tools/parity/qwen4_35b_a3b/prefill_dump.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_prefill_dump)
target_link_libraries(ninfer_qwen4_prefill_dump PRIVATE
  ninfer_qwen4_program ninfer_qwen4_35b_a3b_bindings)

add_executable(ninfer_qwen4_decode_qual
  ${PROJECT_SOURCE_DIR}/tools/parity/qwen4_35b_a3b/decode_qual.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_decode_qual)
target_link_libraries(ninfer_qwen4_decode_qual PRIVATE
  ninfer_qwen4_program ninfer_qwen4_35b_a3b_bindings)
# Fault injection stays in the private qualifier, outside the Program hot path.
target_link_options(ninfer_qwen4_decode_qual PRIVATE "LINKER:--wrap=hipMemcpyAsync")
