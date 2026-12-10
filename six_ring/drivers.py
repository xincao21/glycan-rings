import numpy as np
from .basics import cos_sin, angle, torsion, moment
from .construction import chain_xyz_i, sign, denav_dist
from .builds import buildLeft, buildRight
from .computing import complex_svdElim, gen_evalElim, computeRem

def program_Int(N, b_len, b_ang, t_ang, axis):
    b_len = np.asarray(b_len)
    b_ang = np.asarray(b_ang)
    t_ang = np.asarray(t_ang)
    axis = np.asarray(axis)
    c_ang = np.cos(b_ang)
    s_ang = np.sin(b_ang)
    c_tor = np.cos(t_ang)
    s_tor = np.sin(t_ang)

    P_len = np.array([b_len[a-1] for a in axis])
    n_l = np.zeros(6, dtype=int)
    max_piece = 0
    for i in range(5):
        n_l[i] = axis[i+1] - axis[i]
        if n_l[i] > max_piece:
            max_piece = n_l[i]
    n_l6a = N - axis[5]
    n_l6b = axis[0]
    n_l[5] = n_l6a + n_l6b
    if n_l[5] > max_piece:
        max_piece = n_l[5]
    b_len_sp = [np.zeros(n_l[i]+2) for i in range(6)]
    s_ang_sp = [np.zeros(n_l[i]+2) for i in range(6)]
    c_ang_sp = [np.zeros(n_l[i]+2) for i in range(6)]
    s_tor_sp = [np.zeros(n_l[i]+2) for i in range(6)]
    c_tor_sp = [np.zeros(n_l[i]+2) for i in range(6)]

    for i in range(5):
        for j in range(axis[i], axis[i+1]+1):
            idx = j - axis[i]
            b_len_sp[i][idx] = b_len[j-1]
            s_ang_sp[i][idx] = s_ang[j-1]
            c_ang_sp[i][idx] = c_ang[j-1]
            if j == axis[i] or j == axis[i+1]:
                s_tor_sp[i][idx] = 0
                c_tor_sp[i][idx] = 1
            else:
                s_tor_sp[i][idx] = s_tor[j-1]
                c_tor_sp[i][idx] = c_tor[j-1]
    for j in range(N - axis[5]+1):
        b_len_sp[5][j] = b_len[axis[5]-1+j]
        s_ang_sp[5][j] = s_ang[axis[5]-1+j]
        c_ang_sp[5][j] = c_ang[axis[5]-1+j]
        if j == 0:
            s_tor_sp[5][j] = 0
            c_tor_sp[5][j] = 1
        else:
            s_tor_sp[5][j] = s_tor[axis[5]-1+j]
            c_tor_sp[5][j] = c_tor[axis[5]-1+j]
    for j in range(axis[0]):
        idx = j + N - axis[5] + 1
        b_len_sp[5][idx] = b_len[j]
        s_ang_sp[5][idx] = s_ang[j]
        c_ang_sp[5][idx] = c_ang[j]
        if j == axis[0]-1:
            s_tor_sp[5][idx] = 0
            c_tor_sp[5][idx] = 1
        else:
            s_tor_sp[5][idx] = s_tor[j]
            c_tor_sp[5][idx] = c_tor[j]
    
    L_a = np.zeros(6)
    S = np.zeros(6)
    mu = np.zeros(6)
    cu = np.zeros(6)
    s2u = np.zeros(6)
    sigma = np.zeros(6)
    c_A = np.zeros(7)
    s_A = np.zeros(7)
    c_B = np.zeros(7)
    s_B = np.zeros(7)
    dm = np.zeros(7)
    dp = np.zeros(6)
    delta = np.zeros(6)
    Dm = np.zeros(7)
    Dp = np.zeros(6)
    Delta = np.zeros(6)
    tp = np.zeros(6)
    tm = np.zeros(7)
    z_hat = np.zeros((12,3))
    L_v = np.zeros((6,3))
    P1_tem = np.zeros(3)
    P2_tem = np.zeros(3)
    L = np.zeros(3)
    b_v1 = np.zeros(3)
    b_v2 = np.zeros(3)
    P1_hat = np.zeros(3)
    P2_hat = np.zeros(3)
    atoms6 = np.zeros(18)
    wm = np.zeros(3)
    wp = np.zeros(3)
    a = np.zeros(3)
    L_tem = np.zeros(3)
    atoms23 = np.zeros(3*(max_piece+2))
    tem_b_len = np.zeros(max_piece+2)
    tem_c_ang = np.zeros(max_piece+2)
    tem_s_ang = np.zeros(max_piece+2)
    tem_c_tor = np.zeros(max_piece+2)
    tem_s_tor = np.zeros(max_piece+2)
    for i in range(6):
        dm[i+1] = 0; dp[i] = 0; tp[i] = 0; tm[i+1] = 0
        if n_l[i] == 1:
            L_a[i] = 0
            atoms23[0:3] = 0
            atoms23[3] = b_len_sp[i][0]; atoms23[4:6] = 0
            ca_t = c_ang_sp[i][1]; sa_t = s_ang_sp[i][1]
            atoms23[6] = b_len_sp[i][0] - b_len_sp[i][1]*ca_t
            atoms23[7] = b_len_sp[i][1]*sa_t
            atoms23[8] = 0
            for j in range(3):
                P1_tem[j] = atoms23[3 + j] - atoms23[j]
                P2_tem[j] = atoms23[6 + j] - atoms23[3 + j]
                P1_hat[j] = P1_tem[j] / P_len[i]
                P2_hat[j] = P2_tem[j] / P_len[(i+1)%6]
                z_hat[2*i][j] = P1_hat[j]
                z_hat[2*i+1][j] = P2_hat[j]
            mu[i] = 0
            cu[i] = np.dot(P1_hat, P2_hat)
            s2u[i] = 1 - cu[i]*cu[i]
            sigma[i] = sign(mu[i])
        elif n_l[i] >= 2:
            for j in range(n_l[i]+2):
                tem_b_len[j] = b_len_sp[i][j]
                tem_c_ang[j] = c_ang_sp[i][j]
                tem_s_ang[j] = s_ang_sp[i][j]
                tem_c_tor[j] = c_tor_sp[i][j]
                tem_s_tor[j] = s_tor_sp[i][j]
            chain_xyz_i(n_l[i]+2, tem_b_len, tem_c_ang, tem_s_ang, tem_c_tor, tem_s_tor, atoms23)
            natom = n_l[i] + 2
            for j in range(3):
                for k in range(3):
                    atoms6[3*j + k] = atoms23[3*j + k]
                    atoms6[3*j + 9 + k] = atoms23[3*(natom-3 + j) + k]
            for j in range(3):
                P1_tem[j] = atoms6[3 + j] - atoms6[j]
                P2_tem[j] = atoms6[15 + j] - atoms6[12 + j]
                P1_hat[j] = P1_tem[j] / P_len[i]
                P2_hat[j] = P2_tem[j] / P_len[(i+1)%6]
                z_hat[2*i][j] = P1_hat[j]
                z_hat[2*i+1][j] = P2_hat[j]
                L[j] = atoms6[12 + j] - atoms6[3 + j]
                L_v[i][j] = L[j]
                b_v1[j] = atoms6[6 + j] - atoms6[3 + j]
                b_v2[j] = atoms6[12 + j] - atoms6[9 + j]
            L_len = np.linalg.norm(L)
            mu[i] = moment(P1_hat, L, P2_hat)
            cu[i] = np.dot(P1_hat, P2_hat)
            s2u[i] = 1 - cu[i]*cu[i]
            sigma[i] = sign(mu[i])
            Alpha = angle(L, P2_hat, -1)
            Beta = angle(P1_hat, L, -1)
            if Alpha > 0:
                Alpha = np.fmod(Alpha, 2*np.pi)
                if Alpha > np.pi:
                    Alpha = -np.pi + np.fmod(Alpha, np.pi)
            else:
                Alpha = -np.fmod(-Alpha, 2*np.pi)
                if Alpha < -np.pi:
                    Alpha = np.pi - np.fmod(-Alpha, np.pi)
            for j in range(3):
                L_tem[j] = -L[j]
            dp[i] = torsion(b_v1, P1_hat, L_tem)
            dm[i+1] = torsion(L_tem, P2_hat, b_v2)
            c_A[i+1], s_A[i+1] = cos_sin(Alpha)
            c_B[i], s_B[i] = cos_sin(Beta)
            if s2u[i] < 2.23e-16:
                ss = np.dpt(P1_hat, L_v[i])
                tp[i] = ss/2
                ss = np.dot(P2_hat, L_v[i])
                tm[i+1] = -ss/2
            else:
                uu = L_len/s2u[i]
                tp[i] = uu*(cu[i]*c_A[i+1] - c_B[i])
                tm[i+1] = uu*(c_A[i+1] - cu[i]*c_B[i])
            for j in range(3):
                wm[j] = atoms6[12 + j] + tm[i+1]*P2_hat[j]
                wp[j] = atoms6[3 + j] + tp[i]*P1_hat[j]
                a[j] = wm[j] - wp[j]
            L_a[i] = np.linalg.norm(a)
    c_A[0] = c_A[6]; s_A[0] = s_A[6]
    dm[0] = dm[6]
    tm[0] = tm[6]
    for i in range(6):
        S[i] = tp[i] + P_len[i] - tm[i]
        delta[i] = dm[i] + dp[i]
    zeta = np.zeros(7, dtype=int)
    zz = np.zeros(6, dtype=int)
    for i in range(6):
        zeta[i] = sign(S[i])
        if i == 0:
            z_hat[0] *= zeta[i]
            z_hat[11] *= zeta[i]
            zeta[6] = zeta[0]
        else:
            z_hat[2*i-1] *= zeta[i]
            z_hat[2*i] *= zeta[i]
    sx = np.zeros(6)
    X = np.zeros((6,3))
    x = np.zeros((7,3))
    aa_tem = np.zeros(3)
    for i in range(6):
        zz[i] = zeta[i]*zeta[i+1]
        sx[i] = sigma[i]*zz[i]
        if sx[i] == 0:
            sx[i] = zz[i]
    for i in range(6):
        aa_tem = np.cross(z_hat[2*i+1], z_hat[2*i])
        X[i] = sx[i]*aa_tem
        nn = np.linalg.norm(X[i])
        if nn < 6e-16:
            aa_tem = np.cross(z_hat[2*i], L_v[i])
            X[i] = np.cross(aa_tem, z_hat[2*i])
            nn = np.linalg.norm(X[i])
            if nn < 1e-16:
                raise RuntimeError("Degenerate ring geometry: no ring frame can be built.")
        x[i] = X[i]/nn
    x[6] = x[0]
    c_a = np.zeros(6)
    s_a = np.zeros(6)
    alpha = np.zeros(6)
    for i in range(6):
        c_a[i] = -zz[i]*cu[i]
        s_a[i] = sx[i]*np.sqrt(s2u[i])
    for i in range(6):
        alpha[i] = torsion(z_hat[2*i], x[i], z_hat[2*i+1])
    v1 = np.zeros(3)
    v3 = np.zeros(3)
    Dm = np.zeros(7)
    Dp = np.zeros(6)
    for i in range(6):
        if n_l[i] == 1:
            Dm[i+1] = -np.pi/2
        else:
            v3 = -L_v[i]
            Dm[i+1] = torsion(x[i], z_hat[2*i+1], v3)
        if n_l[i] == 1:
            Dp[i] = -np.pi/2
        else:
            v1 = -L_v[i]
            Dp[i] = torsion(v1, z_hat[2*i], x[i])
    Dm[0] = Dm[6]
    for i in range(6):
        Delta[i] = Dp[i] + Dm[i]
    mm = np.zeros(6)
    for i in range(1,6):
        mm[i] = mu[i]*mu[i-1]
    mm[0] = mu[0]*mu[5]
    for i in range(6):
        if alpha[i] >= 0:
            alpha[i] = alpha[i] - np.pi
        else:
            alpha[i] = alpha[i] + np.pi
    a_r = np.zeros(13)
    S_r = np.zeros(13)
    alpha_rb = np.zeros(13)
    lambda_ = np.zeros(13)
    mu_1 = np.zeros(13)
    a_r[:6] = L_a
    S_r[:6] = np.abs(S)
    alpha_rb[:6] = alpha

    P1 = np.zeros((4,9))
    P2 = np.zeros((4,9))
    P3 = np.zeros((6,9))
    A1 = np.zeros((4,8))
    A1c = np.zeros(4)
    A2 = np.zeros((4,8))
    A2c = np.zeros(4)
    A3 = np.zeros((6,8))
    A3c = np.zeros(6)
    E = np.zeros((4,9))
    H = np.zeros((4,9))
    FA = np.zeros(16*9)
    FB = np.zeros(16*9)
    theta_g = np.zeros(208)
    thetas_f = np.zeros(100)
    t_ang_6 = np.zeros(6)
    t_ang_6_t = np.zeros(6)
    tor_ang = np.zeros(N)
    ref = 2
    arm = 0
    #lidx = 7 - ref
    Nsols = 0
    for r in range(2):
        arm = ref + 3
        for i in range(ref):
            a_r[6+i] = a_r[i]
            S_r[6+i] = S_r[i]
            alpha_rb[6+i] = alpha_rb[i]
        for i in range(6+ref):
            lambda_[i], mu_1[i] = cos_sin(alpha_rb[i])
        buildLeft(a_r, S_r, lambda_, mu_1, ref, arm, A1, A1c, A2, A2c, A3, A3c)
        buildRight(a_r, S_r, lambda_, mu_1, ref, arm, P1, P2, P3)
        E, H, FA, FB = complex_svdElim(A1, A1c, A2, A2c, A3, A3c, P1, P2, P3)
        Nsols, theta_g = gen_evalElim(E, H, arm, FA, FB)
        if Nsols == 0:
            NSol = 0
            sols = None
            return 0, []
        sols = np.zeros(Nsols*6)
        thetas_f = computeRem(theta_g, lambda_, mu_1, ref, arm, FA, FB)
        NSol = Nsols
        coos = np.zeros(6)
        siin = np.zeros(6)
        non_cl = np.zeros(16)
        notsol = 0
        for i in range(Nsols):
            for j in range(6):
                coos[j], siin[j] = cos_sin(thetas_f[i][j])
            distance = denav_dist(a_r, S_r, lambda_, mu_1, coos, siin)
            if distance > 1e-3:
                notsol += 1
                non_cl[i] = 1
        if notsol > 0:
            if ref == 7:
                ref = 1
            if ref < 6:
                ref += 1
                continue
            else:
                print(f"Note: 6 references have been tried, but {notsol} solutions are not closed at last reference, only the closed solutions are given!")
                NSol = Nsols - notsol
        for i in range(Nsols):
            for j in range(6):
                if thetas_f[i][j] >= 0:
                    thetas_f[i][j] = thetas_f[i][j] - np.pi
                else:
                    thetas_f[i][j] = thetas_f[i][j] + np.pi
        for k in range(N):
            tor_ang[k] = t_ang[k]
        for i in range(Nsols):
            for j in range(6):
                t_ang_6_t[j] = thetas_f[i][j] - Delta[j]
                if zeta[j] == -1:
                    t_ang_6_t[j] = np.pi - t_ang_6_t[j]
                    if mm[j] != 0:
                        t_ang_6_t[j] = t_ang_6_t[j] - np.pi
                if t_ang_6_t[j] > np.pi:
                    t_ang_6_t[j] = t_ang_6_t[j] - 2*np.pi
                if t_ang_6_t[j] < -np.pi:
                    t_ang_6_t[j] = t_ang_6_t[j] + 2*np.pi
                t_ang_6[j] = t_ang_6_t[j] - delta[j]
            for j in range(6):
                if t_ang_6[j] > np.pi:
                    t_ang_6[j] = t_ang_6[j] - 2*np.pi
                elif t_ang_6[j] < -np.pi:
                    t_ang_6[j] = t_ang_6[j] + 2*np.pi
            for k in range(6):
                tor_ang[axis[k]-1] = t_ang_6[k]
                sols[6*i + k] = t_ang_6[k]
        if notsol > 0:
            all_non = 0
            for j in range(Nsols):
                all_non += non_cl[j]
                if non_cl[j] == 0:
                    for k in range(6):
                        all_non = int(all_non)
                        sols[6*(j-all_non) + k] = sols[6*j + k]
            for j in range(NSol, Nsols):
                for k in range(6):
                    sols[6*j + k] = 0
        break
    return NSol, sols
