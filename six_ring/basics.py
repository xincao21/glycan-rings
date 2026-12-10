import numpy as np

def cos_sin(theta):
    t = np.tan(theta / 2.0)
    t2 = t * t
    t2p1 = t2 + 1.0
    c = (1.0 - t2) / t2p1
    s = (2.0 * t) / t2p1
    return c, s

def moment(f, g, h):
    """Return the scalar triple product (f x g) . h"""
    aa = np.cross(f, g)
    return np.dot(aa, h)

def angle(f1, g1, ext):
    aa = np.linalg.norm(f1)
    bb = np.linalg.norm(g1)
    if (aa == 0) or (bb == 0):
        return 0.0
    else:
        arg = ext * np.dot(f1, g1) / (aa * bb)
        ss = np.sign(arg)
        arg = ss * min(1, abs(arg))
        return np.arccos(arg)

def torsion(AB, BC, CD):
    l = np.linalg.norm(BC)
    if l == 0:
        cosine = -np.dot(AB, CD) / (np.linalg.norm(AB) * np.linalg.norm(CD))
        sine = np.sqrt(1 - cosine**2)
        return np.arctan2(sine, cosine)
    else:
        A_B_C_n = np.cross(AB, BC)
        B_C_D_n = np.cross(BC, CD)
        Sign_ = np.sign(np.dot(A_B_C_n, CD))
        if Sign_ == 0:
            Sign_ = 1
        r = np.dot(A_B_C_n, B_C_D_n) / (np.linalg.norm(A_B_C_n) * np.linalg.norm(B_C_D_n))
        r = max(-1, min(r, 1))
        return Sign_ * np.arccos(r)
