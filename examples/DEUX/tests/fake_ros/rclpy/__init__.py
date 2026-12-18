"""Stand-in for rclpy used by tests/test_adapter_fake_ros.py: no DDS, nothing leaves the process.

The test sets ``scenario`` (a callable taking the node) and ``params`` before calling the adapter's
main(); ``spin`` hands the node to the scenario, which drives time, sensors and services itself.
"""
FAKE = True
params = {}
scenario = None
_ok = False


def init(args=None, **kw):
    global _ok
    _ok = True


def ok():
    return _ok


def shutdown():
    global _ok
    _ok = False


def spin(node):
    scenario(node)
    raise KeyboardInterrupt  # how the adapter is normally stopped
