# OMPL's FLASK (FlatStateSpace + RRTConnect, VAMP collision checks) as a command-line planner for
# benchmarks/benchmark_flask_ompl.py. Build: see build.sh.
cmake_minimum_required(VERSION 3.24)
project(ompl_flask CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
foreach(opt OMPL_BUILD_DEMOS OMPL_BUILD_TESTS OMPL_BUILD_PYTHON_BINDINGS OMPL_REGISTRATION)
  set(${opt} OFF CACHE BOOL "" FORCE)
endforeach()
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ompl ompl EXCLUDE_FROM_ALL)
add_executable(ompl_flask ompl_flask.cpp)
target_link_libraries(ompl_flask PRIVATE ompl vamp_cpp)
