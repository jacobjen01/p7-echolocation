import bosdyn.client
from bosdyn.client.robot_state import RobotStateClient

sdk = bosdyn.client.create_standard_sdk("FaultChecker")
robot = sdk.create_robot("10.0.0.3")
robot.authenticate("admin", "4xdse9mz1qut")

state = robot.ensure_client(RobotStateClient.default_service_name).get_robot_state()

print("System faults:\n", state.system_fault_state)
print("Behavior faults:\n", state.behavior_fault_state)
print("Service faults:\n", state.service_fault_state)
print("E-Stop:\n", state.estop_states)