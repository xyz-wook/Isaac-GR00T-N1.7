from std_msgs.msg import Header


class JointTrajectoryPoint:
    def __init__(self):
        self.positions, self.velocities, self.time_from_start = [], [], None


class JointTrajectory:
    def __init__(self):
        self.header, self.joint_names, self.points = Header(), [], []
