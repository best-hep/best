"""
Two flavors in coherence: a flavor without interactions produced through mixing
(besthep >= 1.3.9).

    psi = (psi_a, psi_s)    a fermion with two flavors, evolved as a 2 x 2 density matrix
    dec   psi_a <-> phi chi    only flavor a couples, to a prescribed thermal bath
    H     (omega/2) [[-cos 2theta, sin 2theta], [sin 2theta, cos 2theta]],  omega = dm2 / (2 E)

psi_a starts in equilibrium with the bath and psi_s empty. The Hamiltonian turns a
into s; the collisions, which tell the flavors apart, damp the coherence between
them at the rate D = (gain + loss rate of psi_a)/2. Once the coherence has settled
(t >> 1/D), psi_s is produced at the rate

    Gamma_s = (1/2) omega^2 sin^2(2theta) D / (D^2 + omega^2 cos^2(2theta)),

(sin^2(2theta)/4) times the collision rate of psi_a for omega >> D (averaged
oscillations) and omega^2 sin^2(2theta) / (2 D) for omega << D (the collisions
stop the oscillation).

The bath is Maxwell-Boltzmann, for which the rates of psi_a are known in closed
form (loss Gamma_0 m/E, gain exp(-E/T) times that), and the equation of every
mode is linear with constant coefficients; its exact solution is the reference.
The step is 'exprb': the Hamiltonian is in the exponential, so the steps need not
resolve the oscillation (omega dt is printed).

Printed at the end, node by node: f_s/f_a of the run, of the exact solution, and
the estimate 1 - exp(-Gamma_s t), which leaves out the part of order
sin^2(2theta) that the start of the oscillation puts into psi_s.

Usage: mpiexec -n 4 python3 examples/flavor_mixing.py [omega/Gamma] [theta]     (defaults 1, 0.1)
"""
import os, sys
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from besthep import BEST

# --------------------------- scenario --------------------------------------
M, G_PSI = 1.0, 2                          # mass (code unit) and dof of psi
T        = 2.5                             # temperature of the bath
GAMMA_0  = 0.1                             # decay rate of psi_a at rest
RATIO    = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0    # omega / (loss rate of psi_a), the same at every momentum
THETA    = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1    # angle between the flavors and the mass eigenstates
DM2      = 2.0 * M * RATIO * GAMMA_0       # splitting of the squared masses: omega = dm2 / (2 E)
M2_DEC   = 16.0 * np.pi * M * GAMMA_0 * G_PSI                  # summed over all internal states, massless two-body phase space

P_A = np.diag([1.0, 0.0])                  # projector on the flavor that couples

def energy(q):   return np.sqrt(q * q + M * M)
def f_eq(q):     return 1.0 / (np.exp(energy(q) / T) + 1.0)
def init_psi(q): return f_eq(q) * P_A      # density matrix rho[i, j] at momentum q
def init_bath(q): return np.exp(-q / T)
def mesq(momenta): return np.full(momenta.shape[2], M2_DEC)

MIX = np.array([[-np.cos(2 * THETA), np.sin(2 * THETA)], [np.sin(2 * THETA), np.cos(2 * THETA)]])

def hamiltonian(solver):
    """H[node, i, j] on the grid of psi (no expansion here: the momentum is the comoving one)."""
    omega = DM2 / (2.0 * energy(solver.r_grids['psi']))
    return 0.5 * omega[:, None, None] * MIX

def exact(q, t):
    """rho(t) of the mode q: d rho/dt = gain - K rho - rho K^dagger, K = (gain + loss)/2 + i H, with the rates in
    closed form; the matrix exponential of the system with the constant gain as a fifth variable."""
    E = energy(q)
    loss = GAMMA_0 * M / E * P_A
    gain = np.exp(-E / T) * loss
    K = 0.5 * (gain + loss) + 0.5j * DM2 / (2.0 * E) * MIX
    L = np.zeros((5, 5), complex)
    L[:4, :4] = -(np.kron(K, np.eye(2)) + np.kron(np.eye(2), K.conj()))
    L[:4, 4] = gain.reshape(-1)
    return (expm(L * t)[:4] @ np.append(init_psi(q).reshape(-1), 1.0)).reshape(2, 2)

# --------------------------- numerics --------------------------------------
q_min, q_max, n_grid = 0.1, 30.0, 24
neval, n_steps = int(1e4), 20
t_end = 4.0 / (np.sin(2 * THETA)**2 * GAMMA_0)        # a few production times of psi_s

# --------------------------- setup -----------------------------------------
solver = BEST(q_min=q_min, q_max=q_max, n_grid=n_grid)
solver.initialize_multiplet('psi', init_psi, stat='fermion', mass=M, dof=G_PSI)
solver.initialize_species('phi', init_bath, stat='mb', mass=0.0, dof=1)
solver.initialize_species('chi', init_bath, stat='mb', mass=0.0, dof=1)
solver.set_hamiltonian('psi', hamiltonian)
# the amplitude M[i_psi, i_phi, i_chi] = T[i_psi, 0, 0] A(p): one axis per leg, of length 1 for a species without flavors
solver.add_process('dec', ['psi'], ['phi', 'chi'], mesq, flavor=[np.array([1.0, 0.0])[:, None, None]], neval=neval, nitn=2)
solver.species_list = []                              # phi, chi prescribed

q = solver.r_grids['psi']
E = energy(q)
omega = DM2 / (2.0 * E)
D = 0.5 * GAMMA_0 * M / E * (1.0 + np.exp(-E / T))    # damping of the coherence: (loss + gain rate of psi_a)/2
Gamma_s = 0.5 * omega**2 * np.sin(2 * THETA)**2 * D / (D**2 + (omega * np.cos(2 * THETA))**2)

dt = t_end / n_steps
if solver.world_rank == 0:
    print(f"\nomega/Gamma = {RATIO:g}, theta = {THETA:g}: omega/D = {(omega / D).min():.2f} .. {(omega / D).max():.2f}, "
          f"omega dt = {(omega * dt).min():.1f} .. {(omega * dt).max():.1f}, D dt = {(D * dt).min():.1f} .. {(D * dt).max():.1f}")

# --------------------------- evolution -------------------------------------
for step in range(n_steps):
    solver.evolve_step(dt, method='exprb', adapt_dt=False)

# --------------------------- result ----------------------------------------
t = solver.current_time
rho = solver.density['psi']                            # rho[node, i, j]
ref = np.array([exact(qi, t) for qi in q])
if solver.world_rank == 0:
    print(f"\nt = {t:.1f}, f_s/f_a:      q    omega/D        run      exact   run/exact   1 - exp(-Gamma_s t)")
    for i in range(n_grid):
        run_i, ref_i = rho[i, 1, 1].real / rho[i, 0, 0].real, ref[i, 1, 1].real / ref[i, 0, 0].real
        print(f"                    {q[i]:8.3f}  {omega[i] / D[i]:9.2f}  {run_i:9.5f}  {ref_i:9.5f}  {run_i / ref_i:10.4f}  {1.0 - np.exp(-Gamma_s[i] * t):14.5f}")
    frob = lambda x: np.sqrt((np.abs(x)**2).sum(axis=(1, 2)))
    print(f"\nlargest |rho - exact| / |exact| over the grid: {(frob(rho - ref) / frob(ref)).max():.1e}")
