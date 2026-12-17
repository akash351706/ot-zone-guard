"""Python access to the simulator: many plants advanced side by side."""
import ctypes, os, numpy as np
L = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'libtep.so')); SZ = L.sim_size(); V = ctypes.c_void_p
L.sim_init.argtypes = [V, ctypes.c_double]; L.sim_run.argtypes = [V, ctypes.c_int] + [V] * 5; L.sim_read.argtypes = [V, V]; L.sim_track.argtypes = [V, V, V]; L.sim_track.restype = None; L.sim_run.restype = L.sim_init.restype = L.sim_read.restype = None
class Plants:
    def __init__(s, seeds):
        s.n = len(seeds); s.b = np.zeros((s.n, SZ // 8 + 1), np.float64); s.at = [s.b[i].ctypes.data for i in range(s.n)]
        for a, g in zip(s.at, seeds): L.sim_init(a, float(g))
    def run(s, sec, recv, cmd, bias, idv, oper):
        A = [np.ascontiguousarray(x, np.float64) for x in (recv, cmd, bias)] + [np.ascontiguousarray(idv, np.int32), np.ascontiguousarray(oper, np.float64)]
        for i, a in enumerate(s.at): L.sim_run(a, sec, *[x[i].ctypes.data for x in A])
    def track(s, v, w):
        v, w = np.ascontiguousarray(v, np.float64), np.ascontiguousarray(w, np.int32)
        for i in np.nonzero(w[:, :6].any(1))[0]: L.sim_track(s.at[i], v[i].ctypes.data, w[i].ctypes.data)
    def read(s):
        z = np.zeros((s.n, 69))
        for i, a in enumerate(s.at): L.sim_read(a, z[i].ctypes.data)
        return z
