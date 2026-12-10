"""Reconcile the cell controllers with the manager after a Gazebo world reset."""
import time

import rclpy
from builtin_interfaces.msg import Duration
from controller_manager_msgs.srv import ConfigureController, ListControllers, LoadController, SwitchController
from rclpy.node import Node


CONTROLLERS = ("joint_state_broadcaster", "arm_controller")


class ControllerRecovery(Node):
    def __init__(self):
        super().__init__("suction_controller_recovery")
        self.manager_clients = {
            operation: self.create_client(kind, f"/controller_manager/{operation}_controllers"
                                          if operation == "list"
                                          else f"/controller_manager/{operation}_controller")
            for operation, kind in (
                ("list", ListControllers), ("load", LoadController),
                ("configure", ConfigureController), ("switch", SwitchController),
            )
        }
        self.pending = None
        self.ready = False
        self.create_timer(.50, self.tick)

    def request(self, operation, message):
        client = self.manager_clients[operation]
        if client.service_is_ready():
            self.pending = operation, client.call_async(message), time.monotonic() + 4.

    def tick(self):
        if self.pending is None:
            self.request("list", ListControllers.Request())
            return
        operation, future, deadline = self.pending
        if not future.done():
            if time.monotonic() >= deadline:
                self.manager_clients[operation].remove_pending_request(future)
                self.pending = None
                self.ready = False
            return
        self.pending = None
        response = future.result()
        if operation != "list" or response is None:
            return
        states = {entry.name: entry.state for entry in response.controller}
        for name in CONTROLLERS:
            state = states.get(name)
            if state is None:
                self.ready = False
                self.request("load", LoadController.Request(name=name))
                return
            if state == "unconfigured":
                self.ready = False
                self.request("configure", ConfigureController.Request(name=name))
                return
        inactive = [name for name in CONTROLLERS if states[name] == "inactive"]
        if inactive:
            self.ready = False
            self.request("switch", SwitchController.Request(
                activate_controllers=inactive, strictness=SwitchController.Request.STRICT,
                activate_asap=True, timeout=Duration(sec=2),
            ))
        elif not self.ready and all(states[name] == "active" for name in CONTROLLERS):
            self.ready = True
            self.get_logger().info("Both cell controllers are active")


def main():
    rclpy.init()
    node = ControllerRecovery()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
