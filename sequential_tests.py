import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import special_ortho_group, unitary_group
from scipy.linalg import expm

def unitary(U, d):
    M = U @ np.conj(U).T
    I = np.eye(d)
    return np.allclose(M, I)

def special(U):
    det = np.linalg.det(U)
    return np.allclose(det, 1)

def mezzadri(d):

    def qr_manual(A): # manual QR decomposition
        m, n = A.shape
        Q = np.zeros((m, n), dtype=complex)
        R = np.zeros((n, n), dtype=complex)
        for j in range(n):
            v = A[:, j].copy()
            for i in range(j):
                R[i, j] = Q[:, i].conj() @ A[:, j]
                v = v - R[i, j] * Q[:, i]
            R[j, j] = np.sqrt(np.real(v.conj() @ v))
            Q[:, j] = v / R[j, j]
        return Q, R

    def det_manual(m): # manual determinant
        M = m.copy()
        n = M.shape[0]
        det = 1
        for i in range(n):
            if M[i, i] == 0:
                for j in range(i + 1, n):
                    if M[j, i] != 0:
                        M[[i, j]] = M[[j, i]]
                        det *= -1
                        break
            det *= M[i, i]
            for j in range(i + 1, n):
                factor = M[j, i] / M[i, i]
                M[j, :] = M[j, :] - factor * M[i, :]
        return det

    t1 = time.time()
    A = (np.random.standard_normal((d, d)) + 1j * np.random.standard_normal((d, d))) / np.sqrt(2) # matrix of random gaussian components
    Q, R = qr_manual(A) # A = QR
    D = np.zeros((d, d), dtype=complex)
    for i in range(d):
        D[i, i] = R[i, i] / np.absolute(R[i, i]) # we get D using the diagonal
    U = Q @ D # U˜ = QD†
    M = U / det_manual(U) ** (1 / d) # dividing by the det to the power of the inverse of the matrix dimension to conserve det 1
    t2 = time.time()
    t3 = t2 - t1
    t3 = round(t3, 4)
    timesM.append(t3)
    return M

def spengler(d):

    def matrizY(m, n, d): # Ym,n = −i|m⟩ ⟨n| + i |n⟩ ⟨m|
        Y = np.zeros((d, d), dtype=complex)
        Y[m-1, n-1] = -1j
        Y[n-1, m-1] = 1j
        return Y

    def matrizZ(m, n, d):
        Z = np.zeros((d, d), dtype=complex) # Zm,n = |m⟩ ⟨m| − |n⟩ ⟨n|
        Z[m-1, m-1] = 1
        Z[n-1, n-1] = -1
        return Z

    t1 = time.time()
    U = np.eye(d, dtype=complex)
    for m in range(1, d): # productory m
        for n in range(m+1, d+1): # productory n
            # random lambdas
            lambda_nm = np.random.uniform(0, 2 * np.pi)
            lambda_mn = np.random.uniform(0, 2 * np.pi)
            # exponencials
            exp_Zmn = expm(1j * matrizZ(m, n, d) * lambda_nm)
            exp_Ymn = expm(1j * matrizY(m, n, d) * lambda_mn)
            # productory
            U = U @ exp_Zmn @ exp_Ymn
    for l in range(1, d): # productory l
        # random lambda
        lambda_ll = np.random.uniform(0, 2 * np.pi)
        # exponencial
        exp_Zld = expm(1j * matrizZ(l, d, d) * lambda_ll)
        # productory
        U = U @ exp_Zld
    t2 = time.time()
    t3 = t2 - t1
    t3 = round(t3, 4)
    timesS.append(t3)
    return U

def cuartero(d):

    def R_x(d, j, n, theta): # rotations on x
        U = np.eye(d, dtype=complex)
        U[j, j] = np.cos(theta)
        U[n, n] = np.cos(theta)
        U[j, n] = 1j * np.sin(theta)
        U[n, j] = 1j * np.sin(theta)
        return U

    def R_y(d, j, n, phi): # rotations on y
        U = np.eye(d, dtype=complex)
        U[j, j] = np.cos(phi)
        U[n, n] = np.cos(phi)
        U[j, n] = -np.sin(phi)
        U[n, j] = np.sin(phi)
        return U

    def R_z(d, i, varphi): # rotations on z
        U = np.eye(d, dtype=complex)
        U[i, i] = np.exp(1j * varphi)
        return U

    t1 = time.time()
    #productories of rotations x and y
    U_xy = np.eye(d, dtype=complex)
    for n in range(1, d):
        for j in range(0, n):
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, 2 * np.pi)
            U_xy = U_xy @ R_x(d, j, n, theta) @ R_y(d, j, n, phi)
    U_z = np.eye(d, dtype=complex)
    sum_varphi = 0.0
    #productory of rotations z
    for i in range(1, d - 1):
        varphi = np.random.uniform(0, 2 * np.pi)
        sum_varphi += varphi
        U_z = U_z @ R_z(d, i, varphi)
    gamma = -sum_varphi / d
    global_phase = np.exp(1j * gamma) * np.eye(d, dtype=complex)
    U = global_phase @ U_z @ U_xy
    t2 = time.time()
    t3 = t2 - t1
    t3 = round(t3, 4)
    timesC.append(t3)
    return U

timesMfinals = []
timesSfinals = []
timesCfinals = []
timesPfinals = []
iterations = 10
valuesFinal = [10, 15, 20, 50, 75, 100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000, 7000, 10000]

#### SCIPY ####

values = [10, 15, 20, 50, 75, 100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000, 7000, 10000]
timesPfinals = np.zeros(len(values))

for i in range(iterations):
    print("ITERATION SCIPY", i + 1)
    for j, d in enumerate(values):
        t1 = time.time()
        _ = unitary_group.rvs(d)
        t2 = time.time()
        t3 = round(t2 - t1, 4)
        print("SciPy spends", t3, "seconds to compile matrices of order", d)
        timesPfinals[j] += t3

timesPfinals /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesPfinals, label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (SciPy)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### MEZZADRI ####

values = [10, 15, 20, 50, 75, 100, 200, 300, 400, 500, 1000, 2000]
for i in range(0, len(valuesFinal)):
    timesMfinals.append(np.nan)
for i in range(0, iterations):
    timesM = []
    j = 0
    print("ITERATION", i+1)
    for d in values:
        if i == 0: timesMfinals[j] = 0
        mezzadri(d)
        print("Mezzadri spends", timesM[j], "seconds to compile matrices of order", d)
        timesMfinals[j] += timesM[j]
        j += 1
for i in range(0, len(values)):
    timesMfinals[i] /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesMfinals, label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (Mezzadri)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### SPENGLER ####

values = [10, 15, 20, 50, 75, 100, 200]
for i in range(0, len(valuesFinal)):
    timesSfinals.append(np.nan)
for i in range(0, iterations):
    timesS = []
    j = 0
    print("ITERATION", i+1)
    for d in values:
        if i == 0: timesSfinals[j] = 0
        spengler(d)
        print("Spengler spends", timesS[j], "seconds to compile matrices of order", d)
        timesSfinals[j] += timesS[j]
        j += 1
for i in range(0, len(values)):
    timesSfinals[i] /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesSfinals[:len(values)], label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (Spengler)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### CUARTERO ####

values = [10, 15, 20, 50, 75, 100, 200, 300, 400]
for i in range(0, len(valuesFinal)):
    timesCfinals.append(np.nan)
for i in range(0, iterations):
    timesC = []
    j = 0
    print("ITERATION", i+1)
    for d in values:
        if i == 0: timesCfinals[j] = 0
        cuartero(d)
        print("Cuartero spends", timesC[j], "seconds to compile matrices of order", d)
        timesCfinals[j] += timesC[j]
        j += 1
for i in range(0, len(values)):
    timesCfinals[i] /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesCfinals[:len(values)], label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (Cuartero)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### FINAL ####

plt.figure(figsize=(10, 6))
plt.plot(valuesFinal, timesMfinals, label='Mezzadri', color='blue', linewidth=1.5)
plt.plot(valuesFinal, timesSfinals, label='Spengler', color='red', linewidth=1.5)
plt.plot(valuesFinal, timesCfinals, label='Cuartero', color='green', linewidth=1.5)
plt.plot(valuesFinal, timesPfinals, label='SciPy', color='purple', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time', fontsize=14)
plt.xlabel('Matrix size (dxd)', fontsize=12)
plt.ylabel('Average time (s)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()