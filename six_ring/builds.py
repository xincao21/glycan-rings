import numpy as np
from .shifts import binAssignMult, binShiftMult, rightShiftMult
from .shifts import invLinkMult, invAxisMult, linkMult, axisMult

def buildLeft(a, S, lambda_, mu, ref, arm, A1, A1c, A2, A2c, A3, A3c):
    zR_tem = np.zeros((3,9)); zR = np.zeros((3,9)); yR_tem = np.zeros((3,9)); yR = np.zeros((3,9))
    xR = np.zeros((3,9)); xR_tem = np.zeros((3,9)); yRp1m = np.zeros((3,9)); yRp1m_tem = np.zeros((3,9))
    zRp1 = np.zeros((3,9)); zRp1_tem = np.zeros((3,9)); yRp1 = np.zeros((3,9)); yRp1_tem = np.zeros((3,9))
    xRp1_tem = np.zeros((3,9)); xRp1 = np.zeros((3,9)); zAm1_tem = np.zeros((3,9)); zAm1 = np.zeros((3,9))
    yAm1_tem = np.zeros((3,9)); yAm1 = np.zeros((3,9)); xAm1 = np.zeros((3,9)); r = np.zeros((3,9))

    yRp1m_zR = np.zeros(9); zRp1_zR = np.zeros(9); xRp1_zR = np.zeros(9); yRp1_zR = np.zeros(9)
    zAm1_zR = np.zeros(9); xAm1_zR = np.zeros(9); yAm1_zR = np.zeros(9); xRp1_yR = np.zeros(9)
    yRp1_yR = np.zeros(9); zRp1_yR = np.zeros(9); xAm1_yR = np.zeros(9); yAm1_yR = np.zeros(9)
    zAm1_yR = np.zeros(9); xRp1_xR = np.zeros(9); zAm1_xR = np.zeros(9); xAm1_xR = np.zeros(9)
    zAm1_zRp1 = np.zeros(9); xAm1_zRp1 = np.zeros(9); yAm1_zRp1 = np.zeros(9); zAm1_yRp1 = np.zeros(9)
    xAm1_yRp1 = np.zeros(9); yAm1_yRp1 = np.zeros(9); xAm1_xRp1 = np.zeros(9); yAm1_xRp1 = np.zeros(9)

    # zR is in frame R^+
    zR_tem[2,8] = 1
    zR = invLinkMult(lambda_, mu, ref, zR_tem)
    yRp1m_zR[:] = zR[1,:]
    zRp1_zR[:] = zR[2,:]
    invAxisMult(ref+1, ref, arm, zR)
    xRp1_zR[:] = zR[0,:]
    yRp1_zR[:] = zR[1,:]
    zR_tem = invLinkMult(lambda_, mu, ref+1, zR)
    zAm1_zR[:] = zR_tem[2,:]
    invAxisMult(arm-1, ref, arm, zR_tem)
    xAm1_zR[:] = zR_tem[0,:]
    yAm1_zR[:] = zR_tem[1,:]
    zR = invLinkMult(lambda_, mu, arm-1, zR_tem)

    yR_tem[1,8] = 1
    yR = invLinkMult(lambda_, mu, ref, yR_tem)
    invAxisMult(ref+1, ref, arm, yR)
    xRp1_yR[:] = yR[0,:]
    yRp1_yR[:] = yR[1,:]
    zRp1_yR[:] = yR[2,:]
    yR_tem = invLinkMult(lambda_, mu, ref+1, yR)
    invAxisMult(arm-1, ref, arm, yR_tem)
    xAm1_yR[:] = yR_tem[0,:]
    yAm1_yR[:] = yR_tem[1,:]
    zAm1_yR[:] = yR_tem[2,:]
    yR = invLinkMult(lambda_, mu, arm-1, yR_tem)

    xR[0,8] = 1
    invAxisMult(ref+1, ref, arm, xR)
    xRp1_xR[:] = xR[0,:]
    xR_tem = invLinkMult(lambda_, mu, ref+1, xR)
    zAm1_xR[:] = xR_tem[2,:]
    invAxisMult(arm-1, ref, arm, xR_tem)
    xAm1_xR[:] = xR_tem[0,:]
    xR = invLinkMult(lambda_, mu, arm-1, xR_tem)

    yRp1m[1,8] = 1
    invAxisMult(ref+1, ref, arm, yRp1m)
    yRp1m_tem = invLinkMult(lambda_, mu, ref+1, yRp1m)
    invAxisMult(arm-1, ref, arm, yRp1m_tem)
    yRp1m = invLinkMult(lambda_, mu, arm-1, yRp1m_tem)

    zRp1[2,8] = 1
    zRp1_tem = invLinkMult(lambda_, mu, ref+1, zRp1)
    zAm1_zRp1[:] = zRp1_tem[2,:]
    invAxisMult(arm-1, ref, arm, zRp1_tem)
    xAm1_zRp1[:] = zRp1_tem[0,:]
    yAm1_zRp1[:] = zRp1_tem[1,:]
    zRp1 = invLinkMult(lambda_, mu, arm-1, zRp1_tem)

    yRp1[1,8] = 1
    yRp1_tem = invLinkMult(lambda_, mu, ref+1, yRp1)
    zAm1_yRp1[:] = yRp1_tem[2,:]
    invAxisMult(arm-1, ref, arm, yRp1_tem)
    xAm1_yRp1[:] = yRp1_tem[0,:]
    yAm1_yRp1[:] = yRp1_tem[1,:]
    yRp1 = invLinkMult(lambda_, mu, arm-1, yRp1_tem)

    xRp1_tem[0,8] = 1
    invAxisMult(arm-1, ref, arm, xRp1_tem)
    xAm1_xRp1[:] = xRp1_tem[0,:]
    yAm1_xRp1[:] = xRp1_tem[1,:]
    xRp1 = invLinkMult(lambda_, mu, arm-1, xRp1_tem)

    zAm1_tem[2,8] = 1
    zAm1 = invLinkMult(lambda_, mu, arm-1, zAm1_tem)

    yAm1_tem[1,8] = 1
    yAm1 = invLinkMult(lambda_, mu, arm-1, yAm1_tem)

    xAm1[0,8] = 1
    # Compute r
    for i in range(3):
        for j in range(9):
            r[i, j] = (
                S[ref-1]*zR[i, j] + a[ref-1]*xR[i, j] +
                S[ref]*zRp1[i, j] + a[ref]*xRp1[i, j] +
                S[arm-2]*zAm1[i, j] + a[arm-2]*xAm1[i, j]
            )
    r_dot_r = np.zeros(9)
    zR_cross_r = np.zeros((3,9))
    constV = np.zeros(9)
    r_dot_zR = np.zeros(9)
    # r_dot_r
    for i in range(9):
        r_dot_r[i] = (
            a[arm-2]*(a[ref]*xAm1_xRp1[i] + S[ref]*xAm1_zRp1[i] + a[ref-1]*xAm1_xR[i] + S[ref-1]*xAm1_zR[i]) +
            S[arm-2]*(S[ref]*zAm1_zRp1[i] + a[ref-1]*zAm1_xR[i] + S[ref-1]*zAm1_zR[i]) +
            a[ref]*(a[ref-1]*xRp1_xR[i] + S[ref-1]*xRp1_zR[i]) +
            S[ref]*S[ref-1]*zRp1_zR[i]
        )
        constV[i] = 0
    rL = 0.5*(S[ref-1]**2 + a[ref-1]**2 + S[ref]**2 + a[ref]**2 + S[arm-2]**2 + a[arm-2]**2)
    r_dot_r[8] += rL
    
    # Matrix blocks for zR_cross_r, constV, r_dot_zR, and the rest
    # zR_cross_r, constV, r_dot_zR, and matrix assembly
    # zR_cross_r and constV already initialized
    constV[8] = 1
    for i in range(9):
        r_dot_zR[i] = (
            S[ref-1]*constV[i] + S[ref]*zRp1_zR[i] + a[ref]*xRp1_zR[i] +
            S[arm-2]*zAm1_zR[i] + a[arm-2]*xAm1_zR[i]
        )
    
    # Prepare all intermediate matrices for the next block
    c3_1 = np.zeros((3,9)); c4_1 = np.zeros((3,9)); c4_2 = np.zeros((3,9))
    c5_1 = np.zeros((3,9)); c5_2 = np.zeros((3,9))
    zRp1 = -zRp1
    c3_1 = binShiftMult(zRp1, yRp1_zR)
    zRp1 = -zRp1
    yAm1 = -yAm1
    c4_1 = binAssignMult(yAm1, xAm1_zR)
    yAm1 = -yAm1
    c4_2 = binAssignMult(xAm1, yAm1_zR)
    zAm1 = -zAm1
    c5_1 = binAssignMult(zAm1, yAm1_zR)
    zAm1 = -zAm1
    c5_2 = binAssignMult(yAm1, zAm1_zR)
    # zR_cross_r
    for i in range(3):
        for j in range(9):
            zR_cross_r[i, j] = (
                a[ref-1]*yR[i, j] + S[ref]*yRp1m_zR[8]*xR[i, j] +
                a[ref]*(c3_1[i, j] + zRp1_zR[8]*yRp1[i, j]) +
                S[arm-2]*(c4_1[i, j] + c4_2[i, j]) +
                a[arm-2]*(c5_1[i, j] + c5_2[i, j])
            )

    # cc1, cc2, cc3, cc4, cc5, and matrix assembly
    cc1 = np.zeros((3,9)); cc2 = np.zeros((3,9)); cc3_1 = np.zeros((3,9)); cc3_2 = np.zeros((3,9))
    cc3 = np.zeros((3,9)); cc4 = np.zeros((3,9)); cc5 = np.zeros((3,9))
    rr3 = np.zeros((3,9)); rr4 = np.zeros((3,9)); rr4_2 = np.zeros(9)
    cc5_1 = np.zeros((3,9)); cc5_2 = np.zeros((3,9)); cc5_3 = np.zeros((3,9)); cc5_4 = np.zeros((3,9))
    cc5_5 = np.zeros((3,9)); cc5_6 = np.zeros((3,9)); cc5_7 = np.zeros((3,9)); cc5_8 = np.zeros((3,9))
    # cc1
    cc1 = rL*zR
    cc2 = -S[ref-1]*r
    rr3 = S[ref]*zRp1 + a[ref]*xRp1 + S[arm-2]*zAm1 + a[arm-2]*xAm1
    rr4 = S[arm-2]*zAm1 + a[arm-2]*xAm1
    rr4_2 = S[arm-2]*zAm1_zR + a[arm-2]*xAm1_zR
    
    cc3_1 = binShiftMult(rr3, zRp1_zR)
    cc3_2 = binShiftMult(rr3, xRp1_zR)

    cc4 = -binAssignMult(rr4, rr4_2)
    cc5_1 = binShiftMult(yRp1, xRp1_yR)
    cc5_2 = binShiftMult(xRp1, yRp1_yR)
    cc5_3 = binShiftMult(zRp1, yRp1_yR)
    cc5_4 = binShiftMult(yRp1, zRp1_yR)
    cc5_5 = binAssignMult(yAm1, xAm1_yR)
    cc5_6 = binAssignMult(xAm1, yAm1_yR)
    cc5_7 = binAssignMult(zAm1, yAm1_yR)
    cc5_8 = binAssignMult(yAm1, zAm1_yR)
    
    # cc3, cc4, cc5
    cc3 = -S[ref]*cc3_1 - a[ref]*cc3_2
    cc5 = -a[ref-1]*(S[ref]*(-cc5_1 + cc5_2) +
                                   a[ref]*(-cc5_3 + cc5_4) +
                                   S[arm-2]*(-cc5_5 + cc5_6) +
                                   a[arm-2]*(-cc5_7 + cc5_8))

    p1_1_1 = binAssignMult(yAm1, xAm1_yRp1)
    p1_1_2 = binAssignMult(xAm1, yAm1_yRp1)
    p1_1_3 = -p1_1_1 + p1_1_2 
    p1 = binShiftMult(p1_1_3, xRp1_zR)
    
    p2_1_1 = binAssignMult(yAm1, xAm1_xRp1)
    p2_1_2 = binAssignMult(xAm1, yAm1_xRp1)
    p2_1_3 = -p2_1_1 + p2_1_2
    p2 = binShiftMult(p2_1_3, yRp1_zR)
    
    dd1 = S[ref]*S[arm-2]*(p1 - p2)
    
    p1_1_1 = binAssignMult(zAm1, yAm1_yRp1)
    p1_1_2 = binAssignMult(yAm1, zAm1_yRp1)
    p1_1_3 = -p1_1_1 + p1_1_2
    p1_2 = binShiftMult(p1_1_3, xRp1_zR)

    p2_1_1 = -binAssignMult(zAm1, yAm1_xRp1)
    p2_2 = binShiftMult(p2_1_1, yRp1_zR)
    
    dd2 = S[ref]*a[arm-2]*(p1_2 - p2_2)
    
    p1_1_1 = binAssignMult(yAm1, xAm1_zRp1)
    p1_1_2 = binAssignMult(xAm1, yAm1_zRp1)
    p1_1_3 = -p1_1_1 + p1_1_2
    p1_3 = binShiftMult(p1_1_3, yRp1_zR)

    p2_1_1 = binAssignMult(yAm1, xAm1_yRp1)
    p2_1_2 = binAssignMult(xAm1, yAm1_yRp1)
    p2_1_3 = -p2_1_1 + p2_1_2
    p2_3 = binShiftMult(p2_1_3, zRp1_zR)
    
    dd3 = a[ref]*S[arm-2]*(p1_3 - p2_3)

    p1_1_1 = binAssignMult(zAm1, yAm1_zRp1)
    p1_1_2 = binAssignMult(yAm1, zAm1_zRp1)
    p1_1_3 = -p1_1_1 + p1_1_2
    p1_4 = binShiftMult(p1_1_3, yRp1_zR)
    
    p2_1_1 = binAssignMult(zAm1, yAm1_yRp1)
    p2_1_2 = binAssignMult(yAm1, zAm1_yRp1)
    p2_1_3 = -p2_1_1 + p2_1_2
    p2_4 = binShiftMult(p2_1_3, zRp1_zR)
    
    dd4 = a[ref]*a[arm-2]*(p1_4 - p2_4)
    
    cc6 = dd1 + dd2 + dd3 + dd4
    
    torZr = cc1 + cc2 + cc3 + cc4 + cc5 + cc6

    # Final matrix assembly for A1, A1c, A2, A2c, A3, A3c
    A1c[0] = zR[0,8]; A1c[1] = torZr[0,8]; A1c[2] = zR_cross_r[0,8]; A1c[3] = -r[0,8]
    A2c[0] = -zR[1,8]; A2c[1] = -torZr[1,8]; A2c[2] = -zR_cross_r[1,8]; A2c[3] =  r[1,8]
    A3c[0] = zR[2,8]; A3c[1] = torZr[2,8]; A3c[2] = zR_cross_r[2,8]; A3c[3] = -r[2,8]; A3c[4] = -r_dot_zR[8]; A3c[5] = r_dot_r[8]
    A1[0,:] = zR[0,:8]; A1[1,:] = torZr[0,:8]; A1[2,:] = zR_cross_r[0,:8]; A1[3,:] = -r[0,:8]
    A2[0,:] = -zR[1,:8]; A2[1,:] = -torZr[1,:8]; A2[2,:] = -zR_cross_r[1,:8]; A2[3,:] = r[1,:8]
    A3[0,:] = zR[2,:8]; A3[1,:] = torZr[2,:8]; A3[2,:] = zR_cross_r[2,:8]; A3[3,:] = -r[2,:8]; A3[4,:] = -r_dot_zR[:8]; A3[5,:] = r_dot_r[:8]


def buildRight(a, S, lambda_, mu, ref, arm, P1, P2, P3):
    zR = np.zeros((3,9)); zR_tem = np.zeros((3,9)); zRm1 = np.zeros((3,9)); zRm1_tem = np.zeros((3,9))
    yRm1 = np.zeros((3,9)); yRm1_tem = np.zeros((3,9)); xRm1 = np.zeros((3,9)); xRm1_tem = np.zeros((3,9))
    xAp1 = np.zeros((3,9)); xAp1_tem = np.zeros((3,9)); yAp1 = np.zeros((3,9)); yAp1_tem = np.zeros((3,9))
    zAp1 = np.zeros((3,9)); zAp1_tem = np.zeros((3,9))

    yRm1_zR = np.zeros(9); zRm1_zR = np.zeros(9); xAp1_zR = np.zeros(9)
    yAp1_zR = np.zeros(9); zAp1_zR = np.zeros(9); xA_zR = np.zeros(9)
    yA_zR = np.zeros(9); zA_zR = np.zeros(9); xAp1_yRm1 = np.zeros(9)
    yAp1_yRm1 = np.zeros(9); zAp1_yRm1 = np.zeros(9); xA_yRm1 = np.zeros(9)
    yA_yRm1 = np.zeros(9); zA_yRm1 = np.zeros(9); xAp1_xRm1 = np.zeros(9)
    yAp1_xRm1 = np.zeros(9); zAp1_xRm1 = np.zeros(9); xA_xRm1 = np.zeros(9)
    yA_xRm1 = np.zeros(9); zA_xRm1 = np.zeros(9); yAp1_zRm1 = np.zeros(9)
    zAp1_zRm1 = np.zeros(9); xA_zRm1 = np.zeros(9); yA_zRm1 = np.zeros(9)
    zA_zRm1 = np.zeros(9); xA_yAp1 = np.zeros(9); yA_yAp1 = np.zeros(9)
    zA_yAp1 = np.zeros(9); xA_xAp1 = np.zeros(9); yA_xAp1 = np.zeros(9)
    zA_xAp1 = np.zeros(9); yA_zAp1 = np.zeros(9); zA_zAp1 = np.zeros(9)

    zR_tem[2,8] = 1
    zR = linkMult(lambda_, mu, ref-1, zR_tem)
    yRm1_zR[:] = zR[1,:]
    zRm1_zR[:] = zR[2,:]
    axisMult(ref-1, ref, arm, zR)
    xAp1_zR[:] = zR[0,:]
    zR_tem = linkMult(lambda_, mu, arm+1, zR)
    yAp1_zR[:] = zR_tem[1,:]
    zAp1_zR[:] = zR_tem[2,:]
    axisMult(arm+1, ref, arm, zR_tem)
    xA_zR[:] = zR_tem[0,:]
    zR = linkMult(lambda_, mu, arm, zR_tem)
    yA_zR[:] = zR[1,:]
    zA_zR[:] = zR[2,:]

    yRm1[1,8] = 1
    axisMult(ref-1, ref, arm, yRm1)
    xAp1_yRm1[:] = yRm1[0,:]
    yRm1_tem = linkMult(lambda_, mu, arm+1, yRm1)
    yAp1_yRm1[:] = yRm1_tem[1,:]
    zAp1_yRm1[:] = yRm1_tem[2,:]
    axisMult(arm+1, ref, arm, yRm1_tem)
    xA_yRm1[:] = yRm1_tem[0,:]
    yRm1 = linkMult(lambda_, mu, arm, yRm1_tem)
    yA_yRm1[:] = yRm1[1,:]
    zA_yRm1[:] = yRm1[2,:]

    xRm1[0,8] = 1
    axisMult(ref-1, ref, arm, xRm1)
    xAp1_xRm1[:] = xRm1[0,:]
    xRm1_tem = linkMult(lambda_, mu, arm+1, xRm1)
    yAp1_xRm1[:] = xRm1_tem[1,:]
    zAp1_xRm1[:] = xRm1_tem[2,:]
    axisMult(arm+1, ref, arm, xRm1_tem)
    xA_xRm1[:] = xRm1_tem[0,:]
    xRm1 = linkMult(lambda_, mu, arm, xRm1_tem)
    yA_xRm1[:] = xRm1[1,:]
    zA_xRm1[:] = xRm1[2,:]

    zRm1[2,8] = 1
    zRm1_tem = linkMult(lambda_, mu, arm+1, zRm1)
    yAp1_zRm1[:] = zRm1_tem[1,:]
    zAp1_zRm1[:] = zRm1_tem[2,:]
    axisMult(arm+1, ref, arm, zRm1_tem)
    xA_zRm1[:] = zRm1_tem[0,:]
    zRm1 = linkMult(lambda_, mu, arm, zRm1_tem)
    yA_zRm1[:] = zRm1[1,:]
    zA_zRm1[:] = zRm1[2,:]

    yAp1_tem[1,8] = 1
    axisMult(arm+1, ref, arm, yAp1_tem)
    xA_yAp1[:] = yAp1_tem[0,:]
    yAp1 = linkMult(lambda_, mu, arm, yAp1_tem)
    yA_yAp1[:] = yAp1[1,:]
    zA_yAp1[:] = yAp1[2,:]

    xAp1_tem[0,8] = 1
    axisMult(arm+1, ref, arm, xAp1_tem)
    xA_xAp1[:] = xAp1_tem[0,:]
    xAp1 = linkMult(lambda_, mu, arm, xAp1_tem)
    yA_xAp1[:] = xAp1[1,:]
    zA_xAp1[:] = xAp1[2,:]

    zAp1_tem[2,8] = 1
    zAp1 = linkMult(lambda_, mu, arm, zAp1_tem)
    yA_zAp1[:] = zAp1[1,:]
    zA_zAp1[:] = zAp1[2,:]
    
    # Compute r
    zA = np.zeros((3,9))
    xA = np.zeros((3,9))
    yA = np.zeros((3,9))
    xA[0,8] = 1
    yA[1,8] = 1
    zA[2,8] = 1

    r = S[arm-1]*zA + a[arm-1]*xA + S[arm]*zAp1 + a[arm]*xAp1 + S[ref-2]*zRm1 + a[ref-2]*xRm1

    constV = np.zeros(9)
    constV[8] = 1
    rL = 0.5*(S[arm-1]**2 + a[arm-1]**2 + S[arm]**2 + a[arm]**2 + S[ref-2]**2 + a[ref-2]**2)
    r_dot_r = ( a[ref-2]*(a[arm]*xAp1_xRm1 + S[arm]*zAp1_xRm1 + a[arm-1]*xA_xRm1 + S[arm-1]*zA_xRm1) +
              S[ref-2]*(S[arm]*zAp1_zRm1 + a[arm-1]*xA_zRm1 + S[arm-1]*zA_zRm1) +
              a[arm]*(a[arm-1]*xA_xAp1 + S[arm-1]*zA_xAp1) +
              S[arm]*S[arm-1]*zA_zAp1 + rL*constV )

    c1_1 = binAssignMult(yA, xA_zR)
    c1_2 = binAssignMult(xA, yA_zR)
    c1 = S[arm-1]* (-c1_1 + c1_2)

    c2_1 = binAssignMult(zA, yA_zR)
    c2_2 = binAssignMult(yA, zA_zR)
    c2 = a[arm-1]*(-c2_1 + c2_2)

    c3_1 = rightShiftMult(yAp1, xAp1_zR)
    c3_2 = rightShiftMult(xAp1, yAp1_zR)
    c3 = S[arm]*(-c3_1 + c3_2)

    c4_1 = binAssignMult(zAp1, yAp1_zR)
    c4_2 = rightShiftMult(yAp1, zAp1_zR)
    c4 = a[arm]*(-c4_1 + c4_2)

    c5 = rightShiftMult(xRm1, yRm1_zR)
    c5 = S[ref-2] * c5

    c6_1 = rightShiftMult(zRm1, yRm1_zR)
    c6_2 = rightShiftMult(yRm1, zRm1_zR)
    c6 = a[ref-2]*(-c6_1 + c6_2)

    # zR_cross_r
    zR_cross_r = c1 + c2 + c3 + c4 + c5 + c6

    # r_dot_zR
    r_dot_zR = S[arm-1]*zA_zR + a[arm-1]*xA_zR + S[arm]*zAp1_zR + a[arm]*xAp1_zR + S[ref-2]*zRm1_zR

    # -- -- 1/2<r,r>zR - <r,zR>r:
    c1 = rL*zR
    c2 = -S[ref-2]*(rightShiftMult(r, zRm1_zR))

    rr3 = S[arm-1]*zA + a[arm-1]*xA + S[arm]*zAp1 + a[arm]*xAp1
    c3_1 = rightShiftMult(rr3, zAp1_zR)
    c3_2 = rightShiftMult(rr3, xAp1_zR)
    c3 = -S[arm]*c3_1 - a[arm]*c3_2
    
    rr4 = S[arm-1]*zA + a[arm-1]*xA
    c4_1 = binAssignMult(rr4, zA_zR)
    c4_2 = binAssignMult(rr4, xA_zR)
    c4 = -S[arm-1]*c4_1 -a[arm-1]*c4_2

    # -- c5: (R^{R-1,(R-1)(R)} x zR) x R^{A,(A)(A+1)}
    p1_1_1 = binAssignMult(yA, xA_xRm1)
    p1_1_2 = binAssignMult(xA, yA_xRm1)
    p1_1_3 = -p1_1_1 + p1_1_2
    p1 = S[arm-1]*rightShiftMult(p1_1_3, yRm1_zR)
    
    p2_1_1 = binAssignMult(zA, yA_xRm1)
    p2_1_2 = binAssignMult(yA, zA_xRm1)
    p2_1_3 = -p2_1_1 + p2_1_2
    p2 = a[arm-1]*rightShiftMult(p2_1_3, yRm1_zR)
    
    p3_1_1 = rightShiftMult(yAp1, xAp1_xRm1)
    p3_1_2 = rightShiftMult(xAp1, yAp1_xRm1)
    p3_1_3 = -p3_1_1 + p3_1_2
    p3 = S[arm]*rightShiftMult(p3_1_3, yRm1_zR)
    
    p4_1_1 = binAssignMult(zAp1, yAp1_xRm1)
    p4_1_2 = rightShiftMult(yAp1, zAp1_xRm1)
    p4_1_3 = -p4_1_1 + p4_1_2
    p4 = a[arm]*rightShiftMult(p4_1_3, yRm1_zR)
    
    dd1 = -S[ref-2]*p1 -S[ref-2]*p2 -S[ref-2]*p3 -S[ref-2]*p4
    
    p1_1_1 = binAssignMult(yA, xA_zRm1)
    p1_1_2 = binAssignMult(xA, yA_zRm1)
    p1_2 = S[arm-1]*(-p1_1_1 + p1_1_2)
    
    p2_1_1 = binAssignMult(zA, yA_zRm1)
    p2_1_2 = binAssignMult(yA, zA_zRm1)
    p2_2 = a[arm-1]*(-p2_1_1 + p2_1_2)
    
    p3_2 = S[arm]*rightShiftMult(xAp1, yAp1_zRm1)
    
    p4_1_1 = binAssignMult(zAp1, yAp1_zRm1)
    p4_1_2 = rightShiftMult(yAp1,zAp1_zRm1)
    p4_2 = -a[arm]*p4_1_1 + a[arm]*p4_1_2
    
    pc1_1 = p1_2 + p2_2 + p3_2 + p4_2
    pc1 = rightShiftMult(pc1_1, yRm1_zR)
    
    p1_1_1 = binAssignMult(yA, xA_yRm1)
    p1_1_2 = binAssignMult(xA, yA_yRm1)
    p1_3 = -S[arm-1]*p1_1_1 + S[arm-1]*p1_1_2
    
    p2_1_1 = binAssignMult(zA, yA_yRm1)
    p2_1_2 = binAssignMult(yA, zA_yRm1)
    p2_3 = a[arm-1]*(-p2_1_1 + p2_1_2)
    
    p3_1_1 = rightShiftMult(yAp1, xAp1_yRm1)
    p3_1_2 = rightShiftMult(xAp1, yAp1_yRm1)
    p3_3 = S[arm]* (-p3_1_1 + p3_1_2)
    
    p4_1_1 = binAssignMult(zAp1, yAp1_yRm1)
    p4_1_2 = rightShiftMult(yAp1,zAp1_yRm1)
    p4_3 = a[arm]*(-p4_1_1 + p4_1_2)
    
    pc2_1 = p1_3 + p2_3 + p3_3 + p4_3 
    pc2 = rightShiftMult(pc2_1, zRm1_zR)
    
    dd2 = a[ref-2]*(pc1 - pc2) 
    c5 = dd1 + dd2 

    # -- c6: (R^{A+1,(A+1)(R-1)} x zR> x R^{A,(A)(A+1)}
    p1_1_1 = binAssignMult(yA, xA_yAp1)
    p1_1_2 = binAssignMult(xA, yA_yAp1)
    p1_4 = S[arm-1]*(-p1_1_1 + p1_1_2)
    
    p2_1_1 = binAssignMult(zA, yA_yAp1)
    p2_1_2 = binAssignMult(yA, zA_yAp1)
    p2_4 = a[arm-1]*(-p2_1_1 + p2_1_2)
    pc3_1 = p1_4 + p2_4
    dd3 = rightShiftMult(pc3_1, xAp1_zR)
    
    p3_1_1 = binAssignMult(yA, xA_xAp1)
    p3_1_2 = binAssignMult(xA, yA_xAp1)
    p3_4 = S[arm-1]*(-p3_1_1 + p3_1_2)
    
    p4_1_1 = binAssignMult(zA, yA_xAp1)
    p4_1_2 = binAssignMult(yA, zA_xAp1)
    p4_4 = a[arm-1]*(-p4_1_1 + p4_1_2)
    pc3 = p3_4 + p4_4
    dd4 = rightShiftMult(pc3, yAp1_zR)

    pc3 = S[arm]*(dd3-dd4)
    
    p1_5 = S[arm-1]*binAssignMult(xA, yA_zAp1)
    
    p2_1_1 = binAssignMult(zA, yA_zAp1)
    p2_1_2 = binAssignMult(yA, zA_zAp1)
    p2_5 = a[arm-1]*(-p2_1_1 + p2_1_2)
    pc4_1 = p1_5 + p2_5 
    dd5 = rightShiftMult(pc4_1, yAp1_zR)
    
    p3_1_1 = binAssignMult(yA, xA_yAp1)
    p3_1_2 = binAssignMult(xA, yA_yAp1)
    p3_5 = S[arm-1]*(-p3_1_1 + p3_1_2)
    
    p4_1_1 = binAssignMult(zA, yA_yAp1)
    p4_1_2 = binAssignMult(yA, zA_yAp1)
    p4_5 = a[arm-1]*(-p4_1_1 + p4_1_2)
    pc4 = p3_5 + p4_5
    dd6 = rightShiftMult(pc4, zAp1_zR)
    pc4 = a[arm]*(dd5 - dd6)
    
    c6 = pc3 + pc4
    
    torZr = c1 + c2 + c3 + c4 + c5 + c6

    # Final matrix assembly for P1, P2, P3
    P1[0,:] = -zR[0,:]; P1[1,:] = -torZr[0,:]; P1[2,:] = zR_cross_r[0,:]; P1[3,:] = -r[0,:]
    P2[0,:] = -zR[1,:]; P2[1,:] = -torZr[1,:]; P2[2,:] = zR_cross_r[1,:]; P2[3,:] = -r[1,:]
    P3[0,:] = zR[2,:]; P3[1,:] = torZr[2,:]; P3[2,:] = -zR_cross_r[2,:]; P3[3,:] = r[2,:]; P3[4,:] = r_dot_zR; P3[5,:] =r_dot_r
