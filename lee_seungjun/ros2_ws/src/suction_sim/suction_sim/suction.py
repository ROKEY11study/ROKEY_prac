"""Simulation vacuum command transport; the Gazebo plugin owns contact and attachment."""
from std_msgs.msg import Bool, String

from .cell_contract import OBJECT


class Vacuum:
    def __init__(self, cell):
        self.cell = cell
        self.object_name = OBJECT
        self.target = cell.create_publisher(String, "/cell/suction/target", 10)
        self.request = cell.create_publisher(Bool, "/cell/suction/request", 10)

    def select(self, object_name):
        self.object_name = object_name
        self.target.publish(String(data=object_name))

    def set(self, on, *, record=True):
        self.request.publish(Bool(data=on))
        if record:
            self.cell.event("Suction_on" if on else "Suction_off", command="suction", enabled=on, object=self.object_name)
