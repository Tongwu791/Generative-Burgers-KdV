class _const:
    class ConstError(TypeError): pass
    class ConstCaseError(ConstError): pass

    def __setattr__(self, name, value):
        if name in self.__dict__:
            raise self.ConstError("Can't rebind const(%s)" % name)
        if not name.isupper():
            raise self.ConstCaseError("const name '%s' is not all uppercase" % name)
        self.__dict__[name] = value

import sys
sys.modules[__name__] = _const()
import const
const.T_RANGE = 0.01
const.K = 26
const.P = 26
const.ALPHA = 0.02
const.BETA = 0.1
const.GAMMA = 0.015