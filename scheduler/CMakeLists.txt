cmake_minimum_required(VERSION 3.20)
project(inferno_scheduler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(INFERNO_BUILD_PYTHON "Build the pybind11 module" ON)
option(INFERNO_BUILD_TESTS "Build C++ unit tests" ON)
option(INFERNO_SANITIZE "Build tests with ThreadSanitizer" OFF)

find_package(Threads REQUIRED)

add_library(inferno_scheduler STATIC src/scheduler.cpp)
target_include_directories(inferno_scheduler PUBLIC include)
target_compile_options(inferno_scheduler PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(inferno_scheduler PUBLIC Threads::Threads)

if(INFERNO_SANITIZE)
  target_compile_options(inferno_scheduler PUBLIC -fsanitize=thread -g -O1)
  target_link_options(inferno_scheduler PUBLIC -fsanitize=thread)
endif()

if(INFERNO_BUILD_PYTHON)
  # pass -Dpybind11_DIR=$(python -m pybind11 --cmakedir); `make scheduler` does this
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_sched bindings/py_scheduler.cpp)
  target_link_libraries(_sched PRIVATE inferno_scheduler)
  # the module is imported as engine._sched
  set_target_properties(_sched PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/../engine)
endif()

if(INFERNO_BUILD_TESTS)
  enable_testing()
  foreach(name test_mpmc_queue test_scheduler)
    add_executable(${name} tests/${name}.cpp)
    target_link_libraries(${name} PRIVATE inferno_scheduler)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME ${name} COMMAND ${name})
  endforeach()
endif()
