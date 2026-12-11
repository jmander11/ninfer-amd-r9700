# Test/parity binding boundary only; no Engine or registry dependency.
add_library(ninfer_qwen4_35b_a3b_bindings STATIC
  impl/load/binder.cpp
  ../qwen4/impl/load/dflash_companion.cpp)
ninfer_r9700_internal_includes(ninfer_qwen4_35b_a3b_bindings)
target_link_libraries(ninfer_qwen4_35b_a3b_bindings
  PUBLIC ninfer_qwen_frontend_resources PRIVATE ninfer_qwen_tokenizer)
