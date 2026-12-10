import numpy as np

def binAssignMult(coordsin, binin):
    coordsout = np.zeros((3, 9))
    pcol = [i for i in range(9) if binin[i] != 0]
    for jj in pcol:
        fac = binin[jj]
        coordsout[:, jj] = fac * coordsin[:, 8]
    return coordsout

def binShiftMult(coordsin, binin):
    coordsout = np.zeros((3, 9))
    bno = [i for i in range(9) if binin[i] != 0]
    if len(bno) == 0:
        return coordsout
    fac = binin[bno[0]]
    if bno[0] == 6:
        coordsout[:, 0] = fac * coordsin[:, 2]
        coordsout[:, 3] = fac * coordsin[:, 5]
        coordsout[:, 6] = fac * coordsin[:, 8]
    elif bno[0] == 7:
        coordsout[:, 1] = fac * coordsin[:, 2]
        coordsout[:, 4] = fac * coordsin[:, 5]
        coordsout[:, 7] = fac * coordsin[:, 8]
    elif bno[0] == 8:
        coordsout = fac * coordsin
    else:
        raise ValueError("Illegal bin assignment in binShiftMult.")
    return coordsout

def rightShiftMult(coordsin, binin):
    coordsout = np.zeros((3, 9))
    bnos = [i for i in range(9) if binin[i] != 0]
    if len(bnos) == 0:
        return coordsout
    fac = binin[bnos[0]]
    if bnos[0] == 2:
        coordsout[:, 0] = fac * coordsin[:, 6]
        coordsout[:, 1] = fac * coordsin[:, 7]
        coordsout[:, 2] = fac * coordsin[:, 8]
    elif bnos[0] == 5:
        coordsout[:, 3] = fac * coordsin[:, 6]
        coordsout[:, 4] = fac * coordsin[:, 7]
        coordsout[:, 5] = fac * coordsin[:, 8]
    elif bnos[0] == 8:
        coordsout = fac * coordsin
    else:
        raise ValueError("Illegal bin assignment in rightShiftMult.")
    if len(bnos) == 2:
        fac9 = binin[8]
        coordsout = coordsout + fac9*coordsin
    return coordsout

def invAxisMult(jj, ref, arm, uI0):
    if jj == ref+1:
        uI0[0,6] = uI0[0,8]; uI0[0,7] = uI0[1,8]
        uI0[1,6] = uI0[1,8]; uI0[1,7] = -uI0[0,8]
        uI0[0,8] = uI0[1,8] = 0
    elif jj == arm-1:
        uI0[0,0] = uI0[0,6]; uI0[0,3] = uI0[1,6]
        uI0[1,0] = uI0[1,6]; uI0[1,3] = -uI0[0,6]
        uI0[0,6] = uI0[1,6] = 0
        uI0[0,1] = uI0[0,7]; uI0[0,4] = uI0[1,7]
        uI0[1,1] = uI0[1,7]; uI0[1,4] = -uI0[0,7]
        uI0[0,7] = uI0[1,7] = 0
        uI0[0,2] = uI0[0,8]; uI0[0,5] = uI0[1,8]
        uI0[1,2] = uI0[1,8]; uI0[1,5] = -uI0[0,8]
        uI0[0,8] = uI0[1,8] = 0
    return uI0

def invLinkMult(lambda_, mu, ii, uIn):
    AlinkMat = np.zeros((3,3))
    AlinkMat[0,0] = 1
    AlinkMat[1,1] = lambda_[ii-1]; AlinkMat[1,2] = mu[ii-1]
    AlinkMat[2,1] = -mu[ii-1]; AlinkMat[2,2] = lambda_[ii-1]
    return AlinkMat @ uIn

def axisMult(jj, ref, arm, uI0):
    if jj == ref-1:
        uI0[0,2] = uI0[0,8]; uI0[0,5] = -uI0[1,8]
        uI0[1,2] = uI0[1,8]; uI0[1,5] = uI0[0,8]
        uI0[0,8] = uI0[1,8] = 0
    elif jj == arm+1:
        uI0[0,0] = uI0[0,2]; uI0[0,1] = -uI0[1,2]
        uI0[1,0] = uI0[1,2]; uI0[1,1] = uI0[0,2]
        uI0[0,2] = uI0[1,2] = 0
        uI0[0,3] = uI0[0,5]; uI0[0,4] = -uI0[1,5]
        uI0[1,3] = uI0[1,5]; uI0[1,4] = uI0[0,5]
        uI0[0,5] = uI0[1,5] = 0
        uI0[0,6] = uI0[0,8]; uI0[0,7] = -uI0[1,8]
        uI0[1,6] = uI0[1,8]; uI0[1,7] = uI0[0,8]
        uI0[0,8] = uI0[1,8] = 0
    else:
        raise ValueError(f"axisMult received an improper index: jj={jj}, ref={ref}, arm={arm}.")
    return uI0

def linkMult(lambda_, mu, ii, uIn):
    AlinkMat = np.zeros((3,3))
    AlinkMat[0,0] = 1
    AlinkMat[1,1] = lambda_[ii-1]; AlinkMat[1,2] = -mu[ii-1]
    AlinkMat[2,1] = mu[ii-1]; AlinkMat[2,2] = lambda_[ii-1]
    return AlinkMat @ uIn
