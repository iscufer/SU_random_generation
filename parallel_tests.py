import time
import pandas as pd
import cupy as cp
import matplotlib.pyplot as plt
from Scripts.sequential_tests import timesPfinals
from scipy.stats import special_ortho_group, unitary_group
from cupyx.scipy.linalg import expm

def unitary(U, d):
    M = U @ cp.conj(U).T
    I = cp.eye(d)
    return cp.allclose(M, I)

def special(U):
    det = cp.linalg.det(U)
    return cp.allclose(det, 1)

def mezzadri(d):
    start_gpu = cp.cuda.Event()
    end_gpu = cp.cuda.Event()
    start_gpu.record()
    A = (cp.random.standard_normal((d, d)) + 1j * cp.random.standard_normal((d, d))) / cp.sqrt(2)
    Q, R = cp.linalg.qr(A)
    diagonal = cp.diagonal(R)
    D = cp.diag(diagonal / cp.absolute(diagonal))
    U = Q @ D
    M = U / cp.linalg.det(U) ** (1 / d)
    M = M.get()
    end_gpu.record()
    end_gpu.synchronize()
    t = round(cp.cuda.get_elapsed_time(start_gpu, end_gpu) / 1000, 3)
    timesMP.append(t)
    mempool = cp.get_default_memory_pool()
    mempool.free_all_blocks()
    return M

def spengler(d):
    def matrizY(m, n, d):
        Y = cp.zeros((d, d), dtype=complex)
        Y[m - 1, n - 1] = -1j
        Y[n - 1, m - 1] = 1j
        return Y

    def matrizZ(m, n, d):
        Z = cp.zeros((d, d), dtype=complex)
        Z[m - 1, m - 1] = 1
        Z[n - 1, n - 1] = -1
        return Z

    start_gpu = cp.cuda.Event()
    end_gpu = cp.cuda.Event()
    start_gpu.record()
    U = cp.eye(d, dtype=complex)
    for m in range(1, d):
        for n in range(m + 1, d + 1):
            lambda_nm = cp.random.uniform(0, 2 * cp.pi)
            lambda_mn = cp.random.uniform(0, 2 * cp.pi)
            exp_Zmn = expm(1j * matrizZ(m, n, d) * lambda_nm)
            exp_Ymn = expm(1j * matrizY(m, n, d) * lambda_mn)
            U = U @ exp_Zmn @ exp_Ymn
    for l in range(1, d):
        lambda_ll = cp.random.uniform(0, 2 * cp.pi)
        exp_Zld = expm(1j * matrizZ(l, d, d) * lambda_ll)
        U = U @ exp_Zld
    U = U.get()
    end_gpu.record()
    end_gpu.synchronize()
    t = round(cp.cuda.get_elapsed_time(start_gpu, end_gpu) / 1000, 3)
    timesSP.append(t)
    mempool = cp.get_default_memory_pool()
    mempool.free_all_blocks()
    return U

def cuartero(d):
    def R_x(d, j, n, theta):
        U = cp.eye(d, dtype=complex)
        U[j, j] = cp.cos(theta)
        U[n, n] = cp.cos(theta)
        U[j, n] = 1j * cp.sin(theta)
        U[n, j] = 1j * cp.sin(theta)
        return U

    def R_y(d, j, n, phi):
        U = cp.eye(d, dtype=complex)
        U[j, j] = cp.cos(phi)
        U[n, n] = cp.cos(phi)
        U[j, n] = -cp.sin(phi)
        U[n, j] = cp.sin(phi)
        return U

    def R_z(d, i, varphi):
        U = cp.eye(d, dtype=complex)
        U[i, i] = cp.exp(1j * varphi)
        return U

    start_gpu = cp.cuda.Event()
    end_gpu = cp.cuda.Event()
    start_gpu.record()
    U_xy = cp.eye(d, dtype=complex)
    for n in range(1, d):
        for j in range(0, n):
            theta = cp.random.uniform(0, 2 * cp.pi)
            phi = cp.random.uniform(0, 2 * cp.pi)
            U_xy = U_xy @ R_x(d, j, n, theta) @ R_y(d, j, n, phi)
    U_z = cp.eye(d, dtype=complex)
    suma_varphi = 0.0
    for i in range(1, d - 1):
        varphi = cp.random.uniform(0, 2 * cp.pi)
        suma_varphi += varphi
        U_z = U_z @ R_z(d, i, varphi)
    gamma = -suma_varphi / d
    fase_global = cp.exp(1j * gamma) * cp.eye(d, dtype=complex)
    U = fase_global @ U_z @ U_xy
    U = U.get()
    end_gpu.record()
    end_gpu.synchronize()
    t = round(cp.cuda.get_elapsed_time(start_gpu, end_gpu) / 1000, 3)
    timesCP.append(t)
    mempool = cp.get_default_memory_pool()
    mempool.free_all_blocks()
    return U

timesMPfinals = []
timesSPfinals = []
timesCPfinals = []
timesPfinals = []
iterations = 1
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

values = [10, 15, 20, 50, 75, 100, 200, 300, 400, 500, 1000, 2000, 3000, 4000, 5000, 7000, 10000]
for i in range(0, len(valuesFinal)):
    timesMPfinals.append(cp.nan)
for i in range(0, iterations):
    timesMP = []
    j = 0
    print("ITERATION", i+1)
    for d in values:
        if i == 0: timesMPfinals[j] = 0
        mezzadri(d)
        print("Mezzadri spends", timesMP[j], "seconds to compile matrices of order", d)
        timesMPfinals[j] += timesMP[j]
        j += 1
for i in range(0, len(values)):
    timesMPfinals[i] /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesMPfinals, label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (Mezzadri)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### SPENGLER ####

values = [10, 15, 20, 50, 75, 100, 200, 250]
for i in range(0, len(valuesFinal)):
    timesSPfinals.append(cp.nan)
for i in range(0, iterations):
    timesSP = []
    j = 0
    print("ITERATION", i+1)
    for d in values:
        if i == 0: timesSPfinals[j] = 0
        spengler(d)
        print("Spengler spends", timesSP[j], "seconds to compile matrices of order", d)
        timesSPfinals[j] += timesSP[j]
        j += 1
for i in range(0, len(values)):
    timesSPfinals[i] /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesSPfinals[:len(values)], label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (Spengler)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### CUARTERO ####

values = [10, 15, 20, 50, 75, 100, 200, 300, 400, 425]
for i in range(0, len(valuesFinal)):
    timesCPfinals.append(cp.nan)
for i in range(0, iterations):
    timesCP = []
    j = 0
    print("ITERATION", i+1)
    for d in values:
        if i == 0: timesCPfinals[j] = 0
        cuartero(d)
        print("Cuartero spends", timesCP[j], "seconds to compile matrices of order", d)
        timesCPfinals[j] += timesCP[j]
        j += 1
for i in range(0, len(values)):
    timesCPfinals[i] /= iterations

plt.figure(figsize=(10, 6))
plt.plot(values, timesCPfinals[:len(values)], label='Execution time', color='blue', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time (Cuartero)', fontsize=14)
plt.xlabel('Matrix size ($dxd$)', fontsize=12)
plt.ylabel('Average time ($s$)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()

#### FINAL ####

plt.figure(figsize=(10, 6))
plt.plot(valuesFinal, timesMPfinals, label='Mezzadri', color='blue', linewidth=1.5)
plt.plot(valuesFinal, timesSPfinals, label='Spengler', color='red', linewidth=1.5)
plt.plot(valuesFinal, timesCPfinals, label='Cuartero', color='green', linewidth=1.5)
plt.plot(valuesFinal, timesPfinals, label='SciPy', color='purple', linewidth=1.5)
plt.title('Relation between matrix size (dxd) and Execution time', fontsize=14)
plt.xlabel('Matrix size (dxd)', fontsize=12)
plt.ylabel('Average time (s)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.show()