from std_msgs.msg import Header


class MotorData:
    def __init__(self, id=0, rad=0.0):
        self.id, self.rad, self.torque, self.velocity, self.goal_current = id, rad, False, 0.0, 0.0


class HandCtlMessage:
    def __init__(self):
        self.header, self.side, self.motors = Header(), "", []
