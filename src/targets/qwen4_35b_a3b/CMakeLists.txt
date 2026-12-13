# Test/parity binding boundary only; no Engine or registry dependency.
add_library(ninfer_qwen4_35b_a3b_bindings STATIC
  impl/load/binder.cpp
  ../qwen4/impl/load/dflash_companion.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_35b_a3b_bindings)
target_link_libraries(ninfer_qwen4_35b_a3b_bindings
  PUBLIC ninfer_qwen_frontend_resources PRIVATE ninfer_qwen_tokenizer)

add_library(ninfer_qwen4_resident_experts STATIC
  ../qwen4/impl/load/expert_record_source.cpp
  ../qwen4/impl/runtime/expert_residency.cpp
  ../qwen4/impl/runtime/resident_experts.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_resident_experts)
target_link_libraries(ninfer_qwen4_resident_experts
  PUBLIC ninfer_artifact PRIVATE ninfer_host_memory Threads::Threads)
