import numpy as np
from scipy.linalg import eig, svd

def complex_svdElim(A1, A1c, A2, A2c, A3, A3c, P1, P2, P3):
    """
    Translates the complex_svdElim C++ function to Python.
    Expects inputs as numpy arrays matching the C++ dimensions:
    A1, A2: (4, 8) | A3: (6, 8)
    A1c, A2c: (4,) | A3c: (6,)
    P1, P2: (4, 9) | P3: (6, 9)
    
    Returns:
        E (4, 9), H (4, 9), FA (16, 9), FB (16, 9)
    """

    A1, A2, A3 = np.asarray(A1), np.asarray(A2), np.asarray(A3)
    A1c, A2c, A3c = np.asarray(A1c), np.asarray(A2c), np.asarray(A3c)
    P1, P2, P3 = np.asarray(P1), np.asarray(P2), np.asarray(P3)

    # 1. Construct the 10x8 complex matrix C
    C = np.zeros((10, 8), dtype=complex)
    C[0:4, :] = A1 - 1j * A2
    C[4:10, :] = A3 + 0j

    # 2. Compute the Singular Value Decomposition
    U, S, Vh = svd(C, full_matrices=True)

    # 3. Construct UNT (4x20) from the 9th and 10th columns of U (indices 8 and 9)
    UNT = np.zeros((4, 20))
    UNT[0, 0:10] =  U[:, 8].real;  UNT[0, 10:20] =  U[:, 8].imag
    UNT[1, 0:10] = -U[:, 8].imag;  UNT[1, 10:20] =  U[:, 8].real
    UNT[2, 0:10] =  U[:, 9].real;  UNT[2, 10:20] =  U[:, 9].imag
    UNT[3, 0:10] = -U[:, 9].imag;  UNT[3, 10:20] =  U[:, 9].real

    # 4. Construct PA and PB (20x9) block matrices
    PA = np.zeros((20, 9))
    PB = np.zeros((20, 9))

    # Rows 0 to 3 (mapped from C++ i = 0 to 3)
    PA[0:4, 0:8] = P1[:, 0:8]
    PB[0:4, 0:8] = P2[:, 0:8]
    PA[0:4, 8]   = P1[:, 8] - A1c
    PB[0:4, 8]   = P2[:, 8] - A2c

    # Rows 10 to 13 (mapped from C++ i = 0 to 3, offset by 10)
    PA[10:14, 0:8] = P2[:, 0:8]
    PB[10:14, 0:8] = -P1[:, 0:8]
    PA[10:14, 8]   = P2[:, 8] + A2c
    PB[10:14, 8]   = -P1[:, 8] - A1c

    # Rows 4 to 9 and 14 to 19 (mapped from C++ i = 0 to 5)
    PA[4:10, 0:8]  = P3[:, 0:8]
    PB[14:20, 0:8] = P3[:, 0:8]
    PA[4:10, 8]    = P3[:, 8] - A3c
    PB[14:20, 8]   = P3[:, 8] - A3c

    # 5. Construct URT (20x20)
    URT = np.zeros((20, 20))
    for i in range(10):
        URT[2*i, 0:10]   =  U[:, i].real
        URT[2*i, 10:20]  =  U[:, i].imag
        URT[2*i+1, 0:10] = -U[:, i].imag
        URT[2*i+1, 10:20]=  U[:, i].real

    # 6. Construct VR (16x16) from Vh
    VR = np.zeros((16, 16))
    for i in range(8):
        for j in range(8):
            VR[j, 2*i]       =  Vh.real[i, j]
            VR[8+j, 2*i]     = -Vh.imag[i, j]
            VR[j, 2*i+1]     =  Vh.imag[i, j]
            VR[8+j, 2*i+1]   =  Vh.real[i, j]

    # 7. Construct diagonal matrix sig (16x16)
    sig = np.zeros((16, 16))
    for i in range(8):
        if np.abs(S[i]) > 1e-8:
            sig[2*i, 2*i]     = 1.0 / S[i]
            sig[2*i+1, 2*i+1] = 1.0 / S[i]

    # 8. Perform Matrix Multiplications
    tFirst2 = VR @ sig
    tFirst3 = tFirst2 @ URT[:16, :]
    
    FA = tFirst3 @ PA
    FB = tFirst3 @ PB
    E = UNT @ PA
    H = UNT @ PB

    return E, H, FA, FB

def gen_evalElim(E, H, arm, FA=None, FB=None):
    """
    This is a simplified version of the C++ version to keep the original logic
    Args:
        E: Numpy array of shape (4, 9).
        H: Numpy array of shape (4, 9).
        arm: Integer arm index.
        FA, FB: Optional numpy arrays (unused, kept for signature compatibility).
        
    Returns:
        thetas: A numpy array of shape (Nsols, 6) containing the valid solutions.
    """
    E = np.asarray(E)
    H = np.asarray(H)
    
    # 1. Construct intermediate 4x3 matrices aa, bb, cc from E
    aa = np.zeros((4, 3))
    bb = np.zeros((4, 3))
    cc = np.zeros((4, 3))
    
    aa[:, 0] =  E[:, 0] - E[:, 2] - E[:, 6] + E[:, 8]
    aa[:, 1] = -2 * E[:, 1] + 2 * E[:, 7]
    aa[:, 2] = -E[:, 0] - E[:, 2] + E[:, 6] + E[:, 8]
    
    bb[:, 0] = -2 * E[:, 3] + 2 * E[:, 5]
    bb[:, 1] =  4 * E[:, 4]
    bb[:, 2] =  2 * E[:, 3] + 2 * E[:, 5]
    
    cc[:, 0] = -E[:, 0] + E[:, 2] - E[:, 6] + E[:, 8]
    cc[:, 1] =  2 * E[:, 1] + 2 * E[:, 7]
    cc[:, 2] =  E[:, 0] + E[:, 2] + E[:, 6] + E[:, 8]
    
    # 2. Construct intermediate 4x3 matrices dd, ee, ff from H
    dd = np.zeros((4, 3))
    ee = np.zeros((4, 3))
    ff = np.zeros((4, 3))
    
    dd[:, 0] =  H[:, 0] - H[:, 2] - H[:, 6] + H[:, 8]
    dd[:, 1] = -2 * H[:, 1] + 2 * H[:, 7]
    dd[:, 2] = -H[:, 0] - H[:, 2] + H[:, 6] + H[:, 8]
    
    ee[:, 0] = -2 * H[:, 3] + 2 * H[:, 5]
    ee[:, 1] =  4 * H[:, 4]
    ee[:, 2] =  2 * H[:, 3] + 2 * H[:, 5]
    
    ff[:, 0] = -H[:, 0] + H[:, 2] - H[:, 6] + H[:, 8]
    ff[:, 1] =  2 * H[:, 1] + 2 * H[:, 7]
    ff[:, 2] =  H[:, 0] + H[:, 2] + H[:, 6] + H[:, 8]
    
    # 3. Construct 8x8 block matrices AA, BB, CC
    AA = np.zeros((8, 8))
    BB = np.zeros((8, 8))
    CC = np.zeros((8, 8))
    
    for j in range(4):
        # AA Rows
        AA[2*j, 1] = aa[j, 0];   AA[2*j, 2] = bb[j, 0];   AA[2*j, 3] = cc[j, 0]
        AA[2*j, 5] = dd[j, 0];   AA[2*j, 6] = ee[j, 0];   AA[2*j, 7] = ff[j, 0]
        AA[2*j+1, 0] = aa[j, 0]; AA[2*j+1, 1] = bb[j, 0]; AA[2*j+1, 2] = cc[j, 0]
        AA[2*j+1, 4] = dd[j, 0]; AA[2*j+1, 5] = ee[j, 0]; AA[2*j+1, 6] = ff[j, 0]
        
        # BB Rows
        BB[2*j, 1] = aa[j, 1];   BB[2*j, 2] = bb[j, 1];   BB[2*j, 3] = cc[j, 1]
        BB[2*j, 5] = dd[j, 1];   BB[2*j, 6] = ee[j, 1];   BB[2*j, 7] = ff[j, 1]
        BB[2*j+1, 0] = aa[j, 1]; BB[2*j+1, 1] = bb[j, 1]; BB[2*j+1, 2] = cc[j, 1]
        BB[2*j+1, 4] = dd[j, 1]; BB[2*j+1, 5] = ee[j, 1]; BB[2*j+1, 6] = ff[j, 1]
        
        # CC Rows
        CC[2*j, 1] = aa[j, 2];   CC[2*j, 2] = bb[j, 2];   CC[2*j, 3] = cc[j, 2]
        CC[2*j, 5] = dd[j, 2];   CC[2*j, 6] = ee[j, 2];   CC[2*j, 7] = ff[j, 2]
        CC[2*j+1, 0] = aa[j, 2]; CC[2*j+1, 1] = bb[j, 2]; CC[2*j+1, 2] = cc[j, 2]
        CC[2*j+1, 4] = dd[j, 2]; CC[2*j+1, 5] = ee[j, 2]; CC[2*j+1, 6] = ff[j, 2]

    # 4. Construct the 16x16 pencil matrices M and N
    M = np.zeros((16, 16))
    N = np.zeros((16, 16))
    
    for j in range(8):
        M[j, 8+j] = 1.0
        M[8:16, j] = -CC[:, j]
        M[8:16, 8+j] = -BB[:, j]
        
        N[j, j] = 1.0
        N[8:16, 8+j] = AA[:, j]

    # 5. Solve Generalized Eigenvalue Problem (M*v = lambda*N*v)
    evals, evecs = eig(M, N)
    
    v1_list, vA_list, vRm1_list = [], [], []
    
    # 6. Filter for real eigenvalues and extract associated vectors
    for i in range(16):
        if abs(evals[i].imag) < 1e-16:
            v1 = evals[i].real
            BI = 1 if abs(v1) >= 1.0 else 0
            
            # Extract the correct segment of the real part of the eigenvector
            vec_segment = evecs[8*BI : 8*BI + 8, i].real
            absveri = np.abs(vec_segment)
            BIDX = np.argmax(absveri)
            
            if BIDX == 0:
                vA   = vec_segment[0] / vec_segment[4]
                vRm1 = vec_segment[0] / vec_segment[1]
            elif BIDX == 3:
                vA   = vec_segment[3] / vec_segment[7]
                vRm1 = vec_segment[2] / vec_segment[3]
            elif BIDX == 4:
                vA   = vec_segment[0] / vec_segment[4]
                vRm1 = vec_segment[4] / vec_segment[5]
            else:
                vA   = vec_segment[3] / vec_segment[7]
                vRm1 = vec_segment[6] / vec_segment[7]
                
            v1_list.append(v1)
            vA_list.append(vA)
            vRm1_list.append(vRm1)

    Nsols = len(v1_list)
    if Nsols == 0:
        return np.zeros((0, 6))

    # 7. Convert extracted ratios to joint angles
    ref = arm - 3
    if ref < 2:
        ref += 6
        
    dim2thetas = max(arm + 1, ref)
    dim2thetas = max(6, dim2thetas)
    
    thetas_gen = np.zeros((Nsols, dim2thetas))
    
    for k in range(Nsols):
        thetas_gen[k, arm]   = 2 * np.arctan(v1_list[k])
        thetas_gen[k, arm-1] = 2 * np.arctan(vA_list[k])
        thetas_gen[k, ref-2] = 2 * np.arctan(vRm1_list[k])
        
    # Apply column shift if necessary
    if dim2thetas > 6:
        shift = dim2thetas - 6
        thetas_gen[:, 0:shift] = thetas_gen[:, 6:6+shift]
        
    # Extract final 6DOF values
    thetas = thetas_gen[:, 0:6]
    
    return Nsols, thetas

# compute remaining variables
def computeRem(thetas_gen, lambd, mu, ref, arm, FA, FB):
    """
    Computes the remaining joint angles.
    
    Args:
        thetas_gen: numpy array of shape (Nsols, 6).
        lambd: iterable of lambda parameters.
        mu: iterable of mu parameters.
        ref: integer reference index.
        arm: integer arm index.
        FA, FB: 16x9 numpy arrays (or flat 144-element arrays).
        
    Returns:
        thetas: numpy array of shape (Nsols, 6).
    """
    # Ensure inputs are correctly shaped numpy arrays
    thetas_gen = np.asarray(thetas_gen)
    lambd = np.asarray(lambd)
    mu = np.asarray(mu)
    FA = np.asarray(FA).reshape((16, 9))
    FB = np.asarray(FB).reshape((16, 9))
    
    Nsols = thetas_gen.shape[0]
    colum_dimen = 9 if ref == 7 else ref + 6
    
    # Initialize thetas_rem array
    thetas_rem = np.zeros((Nsols, colum_dimen))
    
    # 1. Initial mapping of thetas_gen into thetas_rem
    if ref == 7:
        thetas_rem[:, 0:6] = thetas_gen[:, 0:6]
        thetas_rem[:, 6:9] = thetas_gen[:, 0:3]
    else:
        thetas_rem[:, 0:6] = thetas_gen[:, 0:6]
        thetas_rem[:, 6:6+ref] = thetas_gen[:, 0:ref]
        
    for jj in range(Nsols):
        # Compute cos and sin for all elements in the current row
        co = np.cos(thetas_rem[jj])
        si = np.sin(thetas_rem[jj])
        
        ca1, sa1 = co[arm], si[arm]
        cr1, sr1 = co[ref-2], si[ref-2]
        ta = np.tan(thetas_rem[jj, arm-1] / 2.0)
        
        c = np.array([
            ca1*cr1, sa1*cr1, cr1, 
            ca1*sr1, sa1*sr1, sr1, 
            ca1, sa1, 1.0
        ])
        
        # Vectorized computation of MT replaces the nested k-loop
        MT = (FA @ c) * ta + (FB @ c)
        
        # Decide whether to use MT indices 10-15 or 0-7
        BI = 1 if abs(ta) <= 1 else 0
        
        if BI == 1:
            thetas_rem[jj, ref]   = np.arctan2(MT[15], MT[14])
            thetas_rem[jj, arm-2] = np.arctan2(MT[13], MT[10])
        else:
            if abs(MT[6]) > abs(MT[7]):
                thetas_rem[jj, arm-2] = np.arctan2(MT[3]/MT[6], MT[0]/MT[6])
            else:
                thetas_rem[jj, arm-2] = np.arctan2(MT[4]/MT[7], MT[1]/MT[7])
                
            if abs(MT[2]) > abs(MT[5]):
                thetas_rem[jj, ref] = np.arctan2(MT[1]/MT[2], MT[0]/MT[2])
            else:
                thetas_rem[jj, ref] = np.arctan2(MT[4]/MT[5], MT[3]/MT[5])
                
        # Recompute cos and sin after updating thetas_rem
        co = np.cos(thetas_rem[jj])
        si = np.sin(thetas_rem[jj])
        
        coA1 = -si[arm]*si[ref-2]*lambd[arm] + co[arm]*co[ref-2]
        soA1 = lambd[arm-1]*(co[arm]*si[ref-2]*lambd[arm] + co[ref-2]*si[arm]) - mu[arm-1]*mu[arm]*si[ref-2]
        mA3  = co[arm]*si[ref-2]*lambd[arm] + co[ref-2]*si[arm]
        lA3  = lambd[arm-1]*mu[arm]*si[ref-2]
        
        xRm1 = np.array([
            co[arm-1]*coA1 - si[arm-1]*soA1,
            si[arm-1]*coA1 + co[arm-1]*soA1,
            mu[arm-1]*mA3 + lA3
        ])
        
        xR1 = -si[arm-2]*si[ref]*lambd[ref] + co[arm-2]*co[ref]
        xR21 = -co[arm-2]*lambd[arm-2]*si[ref]*lambd[ref]
        xR22 = -si[arm-2]*lambd[arm-2]*co[ref]
        xR23 = mu[arm-2]*si[ref]*mu[ref]
        xR31 = co[arm-2]*mu[arm-2]*si[ref]*lambd[ref]
        xR32 = si[arm-2]*mu[arm-2]*co[ref]
        xR33 = lambd[arm-2]*si[ref]*mu[ref]
        
        xR = np.array([
            xR1,
            xR21 + xR22 + xR23,
            xR31 + xR32 + xR33
        ])
        
        zR1 = co[arm-2]*si[ref]*mu[ref-1] + si[arm-2]*(co[ref]*mu[ref-1]*lambd[ref] + mu[ref]*lambd[ref-1])
        zR21 = -si[arm-2]*lambd[arm-2]*si[ref]*mu[ref-1]
        zR22 = co[arm-2]*lambd[arm-2]*(co[ref]*mu[ref-1]*lambd[ref] + mu[ref]*lambd[ref-1])
        zR23 = mu[arm-2]*(-co[ref]*mu[ref-1]*mu[ref] + lambd[ref-1]*lambd[ref])
        zR31 = si[arm-2]*mu[arm-2]*si[ref]*mu[ref-1]
        zR32 = -co[arm-2]*mu[arm-2]*(co[ref]*mu[ref-1]*lambd[ref] + mu[ref]*lambd[ref-1])
        zR33 = lambd[arm-2]*(-co[ref]*mu[ref-1]*mu[ref] + lambd[ref-1]*lambd[ref])
        
        zR = np.array([
            zR1,
            zR21 + zR22 + zR23,
            zR31 + zR32 + zR33
        ])
        
        cR = np.dot(xRm1, xR)
        xz_tem = np.cross(xRm1, xR)
        sR = np.dot(xz_tem, zR)
        
        # Handle sign logic
        Sign_ = np.sign(sR)
        if Sign_ == 0:
            Sign_ = 1
            
        if cR <= -1:
            thetas_rem[jj, ref-1] = np.pi
        elif cR >= 1:
            thetas_rem[jj, ref-1] = 0
        else:
            thetas_rem[jj, ref-1] = Sign_ * np.arccos(cR)
            
    # Post-loop adjustment
    if colum_dimen > 7:
        shift = colum_dimen - 7
        thetas_rem[:, 0:shift] = thetas_rem[:, 6:6+shift]
            
    # Extract and return the final 6 thetas for each solution
    return thetas_rem[:, 0:6]
