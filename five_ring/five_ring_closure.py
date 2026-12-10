import numpy as np
from six_ring.basics import cos_sin
from six_ring.construction import chain_tor, chain_xyz_from_angles

def proline(b_len_i, b_ang_i, b_tor_i, chi5=0.0, tol= 1e-6, return_coords=False):
    """
    Parameters
    ----------
    b_len : array-like of shape (5,)
        Bond lengths for the ring closure. Order: [C5-C4, C4-C3, C3-C2, C2-O5, O5-C5].
    b_ang : array-like of shape (5,)
        Bond angles for the ring closure. Order: [O5-C5-C4, C5-C4-C3, C4-C3-C2, C3-C2-O5, C2-O5-C5].
    b_tor : array-like of shape (5,)
        Torsion angles for the ring closure. Order: [].
    chi5 : float
        Input torsion angle (degrees) used as `sigma` in the calculation.
    tol : float
        Tolerance for differentiating structures.
    Returns
    -------
    torsional values
    """

    alpha = b_ang_i[0]
    beta = b_ang_i[1]
    gamma = b_ang_i[2]
    delta = b_ang_i[3]
    nu = b_ang_i[4]

    AB = b_len_i[0]
    BG = b_len_i[1]
    GD = b_len_i[2]
    DN = b_len_i[3]
    NA = b_len_i[4]

    '''
    deg2rad = np.pi/180
    alpha = 103.7 * deg2rad;           # N -Ca-Cb
    beta  = 103.9 * deg2rad;           # Ca-Cb-Cg
    gamma = 104.5 * deg2rad;           # Cb-Cg-Cd  not imposed
    delta = 102.7 * deg2rad;           # Cg-Cd-N   not imposed
    nu    = 111.5 * deg2rad;           # Cg-N -Ca
    AB    = 1.530;           # Ca-Cb
    BG    = 1.501;           # Cb-Cg
    GD    = 1.513;           # Cg-Cd
    DN    = 1.476;           # Cd-N
    NA    = 1.464;           # N -Ca
    '''

    ar = alpha#* deg2rad
    br = beta#* deg2rad
    nr = nu #* deg2rad
    sigma = b_tor_i[4] #20* deg2rad #chi5 #b_tor_i[4] # +0.2#chi5

    ca, sa = cos_sin(ar)
    cb, sb = cos_sin(br)
    cn, sn = cos_sin(nr)

    # trigonometry: determine AG, AD, xi, eta and theta
    AG = np.sqrt(AB**2 + BG**2 - 2.0 * AB * BG * cb)
    AD = np.sqrt(NA**2 + DN**2 - 2.0 * NA * DN * cn)

    sxi = DN * sn / AD
    cxi = np.sqrt(1.0 - sxi**2)  # acute angle

    seta = BG * sb / AG
    ceta = np.sqrt(1.0 - seta**2)  # acute angle

    cs, ss = cos_sin(sigma)

    ct = (AG**2 + AD**2 - GD**2) / (2.0 * AG * AD)

    A = sxi * ca * cs - cxi * sa
    B = sxi * ss
    C = (ceta * (sxi * sa * cs + cxi * ca) - ct) / seta

    SAB = np.sqrt(A**2 + B**2)
    tau0 = np.arctan2(B, A)

    if np.abs(C / SAB) > 1.0:
        # impossible configuration
        return {"ok": False, "reason": "impossible configuration"}

    tau1 = np.arccos(C / SAB)

    # Determine if unique or two solutions
    if (np.abs(tau1) <= tol) or (np.abs(np.abs(tau1) - np.pi) <= tol):
        tau = tau0 + np.abs(tau1)
        taus = [tau]
    else:
        taup = tau0 + np.abs(tau1)
        taum = tau0 - np.abs(tau1)
        taus = [taup, taum]

    b_ang = np.zeros(5, dtype=float)
    b_len = np.zeros(5, dtype=float)
    t_ang = np.zeros(5, dtype=float)

    # Bond angles
    b_ang[0] = 0.0 
    b_ang[1] = nr
    b_ang[2] = ar
    b_ang[3] = br
    b_ang[4] = 0.0

    # Bond lengths
    b_len[0] = DN
    b_len[1] = NA
    b_len[2] = AB
    b_len[3] = BG
    b_len[4] = GD 

    # Torsions
    t_ang[0] = 0.0 
    t_ang[1] = sigma
    t_ang[3] = 0.0#b_tor_i[1] #0.0
    t_ang[4] = 0.0 

    '''
    b_ang[0] = 0.0
    b_ang[1] = br
    b_ang[2] = ar
    b_ang[3] = nr 
    b_ang[4] = 0.0
    b_len[0] = BG
    b_len[1] = AB
    b_len[2] = NA
    b_len[3] = DN
    b_len[4] = GD

    t_ang[0] = 0.0
    t_ang[1] = sigma
    t_ang[2] = 0.0
    t_ang[3] = 0.0
    t_ang[4] = 0.0
    '''
    
    results = np.zeros((2, 5))
    angles = np.zeros((2, 5))
    coords = np.zeros((2, 5, 3))

    for idx in range(len(taus)):
        t_ang_local = t_ang.copy()
        t_ang_local[2] = taus[idx]
        #print(b_len, b_ang, t_ang_local)

        atoms = chain_xyz_from_angles(b_len, b_ang, t_ang_local)
        # Reorder atoms into the sequence chain_tor expects.
        atoms1 = atoms[[2, 3, 4, 0, 1]]

        t_ang0, b_ang0, b_len0= chain_tor(5, atoms1)
        #print(t_ang0*180/np.pi, b_ang0*180/np.pi)
        #print(atoms1)
        #t_ang0 = t_ang0[::-1]
        #b_ang0 = b_ang0[::-1]
        #b_len0 = b_len0[::-1]
        #t_ang0 = np.array(t_ang0[3:].tolist() + t_ang0[:3].tolist())
        #b_ang0 = np.array(b_ang0[3:].tolist() + b_ang0[:3].tolist())
        #b_len0 = np.array(b_len0[3:].tolist() + b_len0[:3].tolist())

        
        results[idx] = t_ang0 # np.array(t_ang0)
        angles[idx] = b_ang0 # np.array(b_ang0)
        coords[idx] = atoms1

    if return_coords:
        return results, angles, coords
    return results, angles
