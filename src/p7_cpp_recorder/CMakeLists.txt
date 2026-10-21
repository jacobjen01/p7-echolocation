cmake_minimum_required(VERSION 3.8)
project(p7_cpp_recorder)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(p7_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(ALSA REQUIRED)

add_executable(publishing_recorder src/publishing_recorder.cpp)
ament_target_dependencies(publishing_recorder rclcpp std_msgs p7_interfaces)
target_link_libraries(publishing_recorder ALSA::ALSA)

install(TARGETS publishing_recorder
  DESTINATION lib/${PROJECT_NAME})

ament_package()