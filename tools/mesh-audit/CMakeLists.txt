cmake_minimum_required(VERSION 3.16)
project(mesh_audit LANGUAGES CXX)
find_package(CGAL 5.6 REQUIRED)
add_executable(mesh-audit mesh_audit.cpp)
target_compile_features(mesh-audit PRIVATE cxx_std_17)
target_link_libraries(mesh-audit PRIVATE CGAL::CGAL)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME mesh-audit-fixtures
           COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_fixtures.py $<TARGET_FILE:mesh-audit>)
endif()
