import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "search"))

import fullspeed  # noqa: E402

fullspeed.on()                                                              # Windows で、テストが省電力の CPU だけに寄せられないように
