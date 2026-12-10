import numpy as np

def sign(x):
    return 1 if x > 0 else -1 if x < 0 else 0

def chain_tor(N, atoms):
    atoms = np.array(atoms)
    v = np.zeros([N,3])
    b_len = np.zeros(N)
    b_ang = np.zeros(N)
    t_ang = np.zeros(N)
    
    c_ang = np.zeros(N)
    s_ang = np.zeros(N)
    c_tor = np.zeros(N)
    s_tor = np.zeros(N)
    for i in range(N-1):
        v[i] = np.array([atoms[i+1][j] - atoms[i][j] for j in range(3)])
        b_len[i] = np.linalg.norm(v[i])

    v_tem = [atoms[0][j] - atoms[N-1][j] for j in range(3)]
    #print(np.array(v_tem).shape)
    #print(np.array(v_tem[:3]).shape)
    v_tem = v_tem[:3]
    v[N-1] = np.array(v_tem)
#    v[N-1] = np.array([atoms[0][j] - atoms[N-1][j] for j in range(3)])
    b_len[N-1] = np.linalg.norm(v[N-1])
    c_ang[0] = -np.dot(v[N-1], v[0])/(b_len[N-1]*b_len[0])
    s_ang[0] = np.sqrt(1-c_ang[0]*c_ang[0])
    
    for i in range(1, N):
        c_ang[i] = -np.dot(v[i-1], v[i])/(b_len[i-1]*b_len[i])
        s_ang[i] = np.sqrt(1-c_ang[i]*c_ang[i])
        
    for j in range(2, N):
        r = ( c_ang[j-1]*c_ang[j] - np.dot(v[j-2], v[j])/(b_len[j-2]*b_len[j]) ) / (s_ang[j-1]*s_ang[j])
        c_tor[j-1] = max(-1, min(r, 1))
        sgn = np.sign( np.dot(np.cross(v[j-2], v[j-1]), v[j]) )
        if sgn == 0: sgn = 1
        s_tor[j-1] = sgn*np.sqrt(1 - c_tor[j-1]*c_tor[j-1])
        
    r = ( c_ang[0]*c_ang[1] - np.dot(v[N-1], v[1])/(b_len[N-1]*b_len[1]) ) / (s_ang[0]*s_ang[1])
    c_tor[0] = max(-1, min(r, 1));
    sgn = np.sign( np.dot(np.cross(v[N-1], v[0]), v[1]) )
    if sgn == 0: sgn = 1
    s_tor[0] = sgn*np.sqrt(1 - c_tor[0]*c_tor[0])
    
    r = ( c_ang[N-1]*c_ang[0] - np.dot(v[N-2], v[0])/(b_len[N-2]*b_len[0]) ) / (s_ang[N-1]*s_ang[0])
    c_tor[N-1] = max(-1, min(r, 1));
    sgn = np.sign( np.dot(np.cross(v[N-2], v[N-1]), v[0]) )
    if sgn == 0: sgn = 1
    s_tor[N-1] = sgn*np.sqrt(1 - c_tor[N-1]*c_tor[N-1])
    
    ## calculate the bond angles, torsional angles
    for i in range(N):
        b_ang[i] = np.arctan2(s_ang[i], c_ang[i])
        t_ang[i] = np.arctan2(s_tor[i], c_tor[i])

    return t_ang, b_ang, b_len


def chain_xyz_i(N, b_len, c_ang, s_ang, c_tor, s_tor, atoms):
    U = np.zeros((3, 3))
    atoms[0:3] = 0
    atoms[3] = b_len[0]; atoms[4] = 0; atoms[5] = 0
    ca = c_ang[1]; sa = s_ang[1]
    atoms[6] = b_len[0] - b_len[1]*ca
    atoms[7] = b_len[1]*sa
    atoms[8] = 0
    U[0,0] = -ca; U[0,1] = sa; U[1,0] = -sa; U[1,1] = -ca; U[2,2] = 1
    n1 = N-1; n2 = N-2; j1 = 3; j2 = 2

    for j in range(4, n1+1):
        ca = c_ang[j1-1]; sa = s_ang[j1-1]
        ct = c_tor[j2-1]; st = s_tor[j2-1]
        s = U[1].copy()
        U[1] = s*ct + U[2]*st
        U[2] = -s*st + U[2]*ct
        s = U[1].copy()
        U[1] = -s*ca - U[0]*sa
        U[0] = s*sa - U[0]*ca
        atoms[3*(j-1):3*j] = atoms[3*(j1-1):3*j1] + b_len[j1-1]*U[0]
        j2 = j1
        j1 = j
    
    if N >= 4:
        ca = c_ang[n1-1]; sa = s_ang[n1-1]
        ct = c_tor[n2-1]; st = s_tor[n2-1]
        v = np.zeros(3)
        v[0] = -b_len[n1-1] * ca
        ba = b_len[n1-1] * sa
        v[1] = ba*ct
        v[2] = ba*st
        s2 = np.zeros(3)
        for k in range(3):
            s2[0] += v[k]*U[k,0]
            s2[1] += v[k]*U[k,1]
            s2[2] += v[k]*U[k,2]
        atoms[3*(N-1):3*N] = atoms[3*(n1-1):3*n1] + s2

def chain_xyz_from_angles(b_len, b_ang, t_ang):
    """Cartesian coordinates (n, 3) of a chain from bond lengths, bond angles and torsions (radians)."""
    n = len(b_len)
    atoms = np.zeros(3 * n)
    chain_xyz_i(n, b_len, np.cos(b_ang), np.sin(b_ang), np.cos(t_ang), np.sin(t_ang), atoms)
    return atoms.reshape(n, 3)

def denav_dist(a, S, lambd, mu, co, si):
    """
    Computes the distance (norm of the translation vector) after 6 DH transformations.
    
    Args:
        a, S, lambd, mu, co, si: Iterables (lists or numpy arrays) of length 6.
    """
    # Initialize Mt as a 4x4 Identity Matrix
    Mt = np.eye(4)
    
    for i in range(6):
        # Construct M1: Rotation and translation along Z
        M1 = np.array([
            [co[i], -si[i], 0, 0],
            [si[i],  co[i], 0, 0],
            [0,      0,     1, S[i]],
            [0,      0,     0, 1]
        ])
        
        # Construct M2: Rotation and translation along X
        M2 = np.array([
            [1, 0,         0,        a[i]],
            [0, lambd[i], -mu[i],    0],
            [0, mu[i],     lambd[i], 0],
            [0, 0,         0,        1]
        ])
        
        # Matrix multiplication: Mt = Mt * M1 * M2
        Mt = Mt @ M1 @ M2

    # Extract the translation vector from the last column (first 3 rows)
    vec = Mt[0:3, 3]
    
    return np.linalg.norm(vec)
