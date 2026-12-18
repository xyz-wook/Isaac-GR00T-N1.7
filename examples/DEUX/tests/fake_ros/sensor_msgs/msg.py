from std_msgs.msg import Header


class CompressedImage:
    def __init__(self, data=b"", format="jpeg"):
        self.header, self.data, self.format = Header(), data, format


class JointState:
    def __init__(self, name=(), position=()):
        self.header, self.name, self.position, self.velocity, self.effort = Header(), list(name), list(position), [], []
