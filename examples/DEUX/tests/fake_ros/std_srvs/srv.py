class _Response:
    def __init__(self):
        self.success, self.message = False, ""


class SetBool:
    class Request:
        def __init__(self, data=False):
            self.data = data

    Response = _Response


class Trigger:
    class Request:
        def __init__(self, data=None):
            pass

    Response = _Response
