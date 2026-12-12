add_executable(ninfer
  cli/main.cpp
  cli/options.cpp)
target_include_directories(ninfer PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party)
target_link_libraries(ninfer PRIVATE
  ninfer_product_startup
  ninfer_product_load_progress
  ninfer_product_prompt_input)

add_executable(ninfer-serve serve/main.cpp)
target_include_directories(ninfer-serve PRIVATE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/third_party
  ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_startup ninfer_product_load_progress)

add_executable(ninfer-ppl ppl/main.cpp)
ninfer_r9700_internal_includes(ninfer-ppl)
target_link_libraries(ninfer-ppl PRIVATE ninfer_product_startup ninfer_artifact ninfer_product_prompt_input)

add_executable(ninfer-qwen4-parity ${PROJECT_SOURCE_DIR}/tools/parity/qwen4_35b_a3b/lanes_bench.cpp)
ninfer_r9700_internal_includes(ninfer-qwen4-parity)
target_link_libraries(ninfer-qwen4-parity PRIVATE ninfer_product_startup)
