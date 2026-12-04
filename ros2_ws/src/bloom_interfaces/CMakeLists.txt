cmake_minimum_required(VERSION 3.8)
project(bloom_interfaces)

find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/BloomQuery.srv"
  "srv/BloomScan.srv"
)

ament_package()
