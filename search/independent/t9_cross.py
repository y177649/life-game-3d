"""slow (python set) version versus fast version on the real big state: quiet(1), 48 generations without input"""
from ca import *
q = np.load('quiet_1.npz')['c']
a = slow_dict(unpack(q).tolist(), 48); b = {tuple(x) for x in unpack(step(q, 48)).tolist()}
print('quiet(1) 48 gens slow==fast', a == b, len(q), len(a), len(b))
