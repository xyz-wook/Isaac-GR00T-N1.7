import sys
import time

import rclpy


class _P:
    def __init__(self, v):
        self.value = v


class _Logger:
    def __init__(self):
        self.lines = []

    def _p(self, lvl, m):
        self.lines.append((lvl, m))
        print(f"[{lvl}] {m}", file=sys.stderr, flush=True)

    def info(self, m, **kw):
        self._p("INFO", m)

    def warn(self, m, **kw):
        self._p("WARN", m)

    warning = warn

    def error(self, m, **kw):
        self._p("ERROR", m)


class _Pub:
    def __init__(self, topic, node):
        self.topic, self.node = topic, node

    def publish(self, msg):
        self.node.published.append((time.monotonic(), self.topic, msg))


class _Timer:
    def __init__(self, period, cb):
        self.period, self.cb, self.next = period, cb, time.monotonic() + period


class _Now:
    def __init__(self):
        self.nanoseconds = time.time_ns()

    def to_msg(self):
        from builtin_interfaces.msg import Time
        return Time(sec=self.nanoseconds // 10**9, nanosec=self.nanoseconds % 10**9)


class _Clock:
    def now(self):
        return _Now()


class Node:
    def __init__(self, name):
        self._name = name
        self.timers, self.subs, self.services, self.published = [], {}, {}, []
        self._log = _Logger()

    def declare_parameter(self, name, default=None):
        return _P(rclpy.params.get(name, default))

    def create_subscription(self, typ, topic, cb, qos):
        self.subs[topic] = cb

    def create_publisher(self, typ, topic, qos):
        return _Pub(topic, self)

    def create_service(self, typ, name, cb):
        self.services[name.replace("~/", "")] = (typ, cb)

    def create_timer(self, period, cb):
        t = _Timer(period, cb)
        self.timers.append(t)
        return t

    def get_logger(self):
        return self._log

    def get_clock(self):
        return _Clock()

    def get_fully_qualified_name(self):
        return "/" + self._name

    def destroy_node(self):
        pass

    # test helpers
    def call(self, service, data=None):
        typ, cb = self.services[service]
        req = typ.Request(data) if data is not None else typ.Request()
        return cb(req, typ.Response())

    def fire_timers(self):
        now = time.monotonic()
        for t in self.timers:
            if now >= t.next:
                t.next += t.period
                if t.next < now:
                    t.next = now + t.period
                t.cb()
