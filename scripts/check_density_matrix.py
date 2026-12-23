#!/usr/bin/env python3
"""Density matrices (species with flavors in coherence) against the solver without
them and against exact results.

  1. one flavor: problems whose species are density matrices of one flavor against
     the same problems without flavors, same seed, 'exprb' and 'exprb_full'
     (2 <-> 2 with blocking; a decay with scattering; a CP-conjugate pair; the decay
     of a zero mode; a custom term; a species that is empty at the start, seeded
     and stepped by the controller);
  2. flavors that do not mix: two flavors with diagonal density matrices and
     amplitudes that conserve the flavor against one species per flavor, on the
     same samples (a decay with two interfering amplitudes and scattering; a
     self-interaction, nonlinear in the density matrix; legs in a zero mode, with
     two, three and four legs left in motion), with fixed steps and with the
     controller. 'exprb_full' with every Jacobian entry kept; what the solver's
     significance test of the entries changes is printed;
  3. mixing: two flavors, one of them coupled to a prescribed bath, with a
     Hamiltonian, against the exact solution of the modes (constant coefficients),
     for oscillations far slower to far faster than the collisions and the step;
  4. the flavor basis: a problem with three and two flavors, general complex
     amplitudes and a Hamiltonian gives, in a rotated basis, the rotated result,
     also with legs in a zero mode. Exact with an interpolation that is linear in
     the data; the solver's own interpolation is not, and what that changes is
     printed for two grids;
  5. CP: the asymmetry matrix of the production N -> l Phi, N -> lbar Phibar with
     three lepton flavors (tree and absorptive one-loop parts) against Blanchet,
     Di Bari, Jones and Marzola (arXiv:1112.4528), eq. (47), as a CP-conjugate pair;
     the reverse direction, with the leptons in coherence: an explicit reverse K
     and the reverse of a pair (the conjugate K with the forward tensors) on the
     same samples;
  6. a checkpoint round trip with a Hamiltonian;
  7. a Hamiltonian that depends on the state, given with its derivative: an
     'exprb_full' step against the exponential of the linearized equations.

Run: python3 scripts/check_density_matrix.py            (one rank, about ten minutes)
"""
import sys, os, io, contextlib, tempfile
import numpy as np
import gvar
from scipy.linalg import expm
from scipy.interpolate import make_interp_spline
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import besthep
from besthep import BEST, grid_weights, _hermitian_basis, _matrices

SEED = 20261222
ROUNDING = 1e-10                  # two evaluations of the same numbers in a different order of operations
MC = 0.02                         # a Vegas estimate at the neval used here against a closed form
NEVAL = 2000
T0 = 2.0

const = lambda c: (lambda momenta: np.full(momenta.shape[2], c))
fd = lambda m, c=1.0, mu=0.0: (lambda q: c / (np.exp((np.sqrt(q * q + m * m) - mu) / T0) + 1.0))
be = lambda m, c=1.0: (lambda q: c / np.expm1(np.sqrt(q * q + m * m) / T0 + 0.3))
mb = lambda m, mu=0.0: (lambda q: np.exp(-(np.sqrt(q * q + m * m) - mu) / T0))
bump = lambda q: 0.8 / (1.0 + np.exp((q - 3.0) / 0.7))
frob = lambda x: np.sqrt((np.abs(x)**2).sum(axis=(-2, -1)))
quiet = lambda: contextlib.redirect_stdout(io.StringIO())
rng = np.random.default_rng(7)

def hermitian(n, scale=1.0):
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return scale * (A + A.conj().T) / 2

def unitary(n):
    w, V = np.linalg.eigh(hermitian(n))
    return (V * np.exp(1j * w)) @ V.conj().T

def evolve(s, method, steps, dt, adapt=False):
    with quiet():
        for _ in range(steps):
            gvar.ranseed(SEED)
            s.evolve_step(dt, method=method, adapt_dt=adapt)
    return s

rows = []
def check(label, ok, detail):
    rows.append(bool(ok)); print(f"  {'PASS' if ok else 'FAIL'}  {label:58s} {detail}", flush=True)


# ---- 1. one flavor against the solver without flavors ---------------------------
print("\n1. one flavor against the same problem without flavors")

def species(s, name, init, flavors, **kw):
    if flavors:
        s.initialize_multiplet(name, lambda q: np.array([[init(q)]]), **kw)
    else:
        s.initialize_species(name, init, **kw)

one = lambda legs, flavors: [np.ones((1,) * legs)] if flavors else None       # the amplitude's tensor: one flavor per leg

def scattering(fl):
    s = BEST(q_min=0.1, q_max=40.0, n_grid=12)
    species(s, 'psi', bump, fl, stat='fermion', mass=1.0, dof=2)
    s.add_process('el', ['psi', 'psi'], ['psi', 'psi'], const(40.0), neval=NEVAL, flavor=one(4, fl))
    return s

def decay(fl, l=fd(0.04, 0.6)):
    s = BEST(q_min=0.05, q_max=60.0, n_grid=12)
    species(s, 'N', fd(1.0, 0.6), fl, stat='fermion', mass=1.0, dof=2)
    species(s, 'Phi', be(0.0), fl, stat='boson', mass=0.0, dof=3)
    species(s, 'l', l, fl, stat='fermion', mass=0.04, dof=4)
    s.add_process('dec', ['N'], ['Phi', 'l'], const(0.5), neval=NEVAL, flavor=one(3, fl))
    s.add_process('el', ['Phi', 'l'], ['Phi', 'l'], const(30.0), neval=NEVAL, flavor=one(4, fl))
    return s

def pair(fl):
    s = BEST(q_min=0.05, q_max=60.0, n_grid=12)
    species(s, 'N', fd(1.0, 0.5), fl, stat='fermion', mass=1.0, dof=2, antiparticle='N')
    species(s, 'Phi', be(0.0), fl, stat='boson', mass=0.0, dof=2, antiparticle='Phibar')
    species(s, 'Phibar', be(0.0, 0.8), fl, stat='boson', mass=0.0, dof=2)
    species(s, 'l', fd(0.04, 0.6), fl, stat='fermion', mass=0.04, dof=2, antiparticle='lbar')
    species(s, 'lbar', fd(0.04, 0.4), fl, stat='fermion', mass=0.04, dof=2)
    s.add_process('decA', ['N'], ['Phi', 'l'], const(0.6), neval=NEVAL, flavor=one(3, fl))
    s.add_process('decB', ['N'], ['Phibar', 'lbar'], const(0.4), neval=NEVAL, flavor=one(3, fl), cp_conjugate='decA')
    return s

def condensate(fl):
    s = BEST(q_min=0.05, q_max=30.0, n_grid=16)
    s.initialize_species('phi', be(2.0), stat='boson', mass=2.0, n0=0.05)     # with a zero mode: without flavors
    species(s, 'psi', fd(0.0, 0.5), fl, stat='fermion', mass=0.0, dof=2)
    s.add_process('dec', ['phi'], ['psi', 'psi'], const(0.5), neval=NEVAL, flavor=one(3, fl))
    return s

def relaxation(fl):
    s = BEST(q_min=0.1, q_max=40.0, n_grid=12)
    species(s, 'psi', bump, fl, stat='fermion', mass=1.0, dof=2)
    def relax(solver):                               # C = -rate (f - f_eq)
        q = solver.r_grids['psi']
        rate, eq = 0.3 / (1.0 + 0.1 * q), fd(1.0)(q)
        if fl:                                       # a species with flavors: the potentials Pi+, Pi- [node, i, j]
            return {'psi': ((rate * eq)[:, None, None], (rate * (1.0 - eq))[:, None, None])}
        f = solver.distributions_1d['psi']           # without: gain and loss
        return {'psi': (rate * eq * (1.0 - f), rate * (1.0 - eq) * f)}
    s.add_custom_term('relax', relax)
    s.add_process('el', ['psi', 'psi'], ['psi', 'psi'], const(40.0), neval=NEVAL, flavor=one(4, fl))
    return s

def state(s):
    out = {sp: s.distributions_1d[sp] for sp in s.species_list}
    out.update({sp: rho[:, 0, 0].real for sp, rho in s.density.items()})
    out.update({f"zero mode of {sp}": np.array([n0]) for sp, n0 in s.zero_mode.items()})
    out['time'] = np.array([s.current_time])
    return out

empty = lambda q: 0.0 * q
for label, build, adapt in (("psi psi <-> psi psi (fermion)", scattering, False), ("N <-> Phi l, Phi l <-> Phi l", decay, False),
                            ("CP-conjugate pair N <-> Phi l, N <-> Phibar lbar", pair, False), ("phi (zero mode) <-> psi psi", condensate, False),
                            ("custom relaxation term + psi psi <-> psi psi", relaxation, False),
                            ("the same decay, l empty at the start, steps by the controller", lambda fl: decay(fl, l=empty), True)):
    for method in ('exprb', 'exprb_full'):
        with quiet():
            ref, new = (state(evolve(build(fl), method, 3, 1.0, adapt)) for fl in (False, True))
            start = state(build(False))
        diff = max(np.abs(new[k] / ref[k] - 1.0).max() for k in ref)
        moved = max(np.abs(ref[k] / start[k] - 1.0).max() for k in start if k != 'time')
        check(f"{label}, {method}", diff < ROUNDING, f"max rel diff {diff:.1e}   "
              + (f"(l seeded and at {ref['l'].max():.1e} at t = {ref['time'][0]:.1e})" if adapt else f"(the steps moved f by up to {moved:.1e})"))


# ---- 2. flavors that do not mix against one species per flavor -------------------
print("\n2. two flavors that do not mix against one species per flavor, on the same samples")

def same_samples(s, kinds):
    """Both runs draw the same samples: the Vegas map and its stratification stay as they start (alpha = 0 at
    add_process, beta = 0), the gain stays on the common samples, and the random stream restarts at every grid
    point of a species (kinds: the flavors of a species count as one)."""
    s.gain_fallback_ratio = np.inf
    setup, rate = s.setup_collision_integrator, s.compute_collision_rate
    def setup_frozen(*args, **kwargs):
        integrator = setup(*args, **kwargs)
        integrator.set(beta=0.0)
        return integrator
    def rate_reseeded(r_target, sp, active_processes, r_index=0, t=0.0):
        gvar.ranseed((SEED, kinds[sp], r_index, s.step_count))
        return rate(r_target, sp, active_processes, r_index=r_index, t=t)
    s.setup_collision_integrator, s.compute_collision_rate = setup_frozen, rate_reseeded
    return s

def advance(s, method, steps, dt, j_sig, adapt):
    with quiet():
        if j_sig is not None:
            s.J_SIG = j_sig
        for _ in range(steps):
            s.evolve_step(dt, method=method, adapt_dt=adapt)
    return s

KINDS = {'pa': 0, 'pb': 0, 'psi': 0, 'phi': 1, 'ca': 2, 'cb': 2, 'chi': 2}
diag = lambda f, g: (lambda q: np.diag([f(q), g(q)]))
frozen = dict(neval=2 * NEVAL, alpha=0.0)
e = np.eye(2)
c_a, c_b, k_ab, g_el, c_el, c_self, g_3, c_3 = 0.8, 0.3, 0.2 + 0.3j, (1.0, 0.5), 30.0, 40.0, (1.0, 0.6), 2e3
K_ab = lambda momenta: np.array([[c_a, k_ab], [np.conj(k_ab), c_b]])[:, :, None] * np.ones(momenta.shape[2])
psi_ab = fd(1.0, mu=1.0), fd(1.0, mu=-1.0)
chi_ab = fd(0.04, mu=0.5), fd(0.04, mu=-2.0)
self_ab = bump, lambda q: 0.5 * np.exp(-((q - 6.0) / 2.0)**2) + 1e-3 * np.exp(-q / 3.0)

def decay_flavors():                       # psi_i <-> phi chi_i with two amplitudes that interfere; phi chi_i <-> phi chi_i
    s = same_samples(BEST(q_min=0.1, q_max=30.0, n_grid=12), KINDS)
    s.initialize_multiplet('psi', diag(*psi_ab), stat='fermion', mass=1.0, dof=2)
    s.initialize_species('phi', mb(0.0, mu=-0.5), stat='mb', mass=0.0, dof=1)
    s.initialize_multiplet('chi', diag(*chi_ab), stat='fermion', mass=0.04, dof=2)
    s.add_process('dec', ['psi'], ['phi', 'chi'], K_ab, flavor=[np.einsum('i,j->ij', e[k], e[k])[:, None, :] for k in range(2)], **frozen)
    s.add_process('el', ['phi', 'chi'], ['phi', 'chi'], const(c_el), flavor=[np.diag(g_el)[None, :, None, :]], **frozen)
    return s

def decay_species():
    s = same_samples(BEST(q_min=0.1, q_max=30.0, n_grid=12), KINDS)
    for name, init, mass in (('pa', psi_ab[0], 1.0), ('pb', psi_ab[1], 1.0), ('ca', chi_ab[0], 0.04), ('cb', chi_ab[1], 0.04)):
        s.initialize_species(name, init, stat='fermion', mass=mass, dof=2)
    s.initialize_species('phi', mb(0.0, mu=-0.5), stat='mb', mass=0.0, dof=1)
    for x, c, g in (('a', c_a, g_el[0]), ('b', c_b, g_el[1])):
        s.add_process('dec' + x, ['p' + x], ['phi', 'c' + x], const(c), **frozen)
        s.add_process('el' + x, ['phi', 'c' + x], ['phi', 'c' + x], const(c_el * g * g), **frozen)
    return s

def self_flavors():                        # psi psi <-> psi psi, M[a b; c d] = delta_ac delta_bd + delta_ad delta_bc
    s = same_samples(BEST(q_min=0.1, q_max=30.0, n_grid=10), KINDS)
    s.initialize_multiplet('psi', diag(*self_ab), stat='fermion', mass=1.0, dof=2)
    s.add_process('self', ['psi', 'psi'], ['psi', 'psi'], const(c_self),
                  flavor=[np.einsum('ac,bd->abcd', e, e) + np.einsum('ad,bc->abcd', e, e)], **frozen)
    return s

def self_species():
    s = same_samples(BEST(q_min=0.1, q_max=30.0, n_grid=10), KINDS)
    for name, init in zip(('pa', 'pb'), self_ab):
        s.initialize_species(name, init, stat='fermion', mass=1.0, dof=2)
    for name, legs, c in (('aa', ['pa', 'pa', 'pa', 'pa'], 4.0), ('bb', ['pb', 'pb', 'pb', 'pb'], 4.0),
                          ('ab', ['pa', 'pb', 'pa', 'pb'], 0.5), ('ba', ['pa', 'pb', 'pb', 'pa'], 0.5)):
        s.add_process(name, legs[:2], legs[2:], const(c * c_self), **frozen)
    return s

def condensate_flavors():                  # phi with a zero mode, at rest in phi <-> psi_i chi_i, phi chi_i <-> phi chi_i, phi phi phi <-> psi_i chi_i
    s = same_samples(BEST(q_min=0.05, q_max=30.0, n_grid=12), KINDS)
    s.initialize_species('phi', be(2.0), stat='boson', mass=2.0, n0=0.3)
    s.initialize_multiplet('psi', diag(*psi_ab), stat='fermion', mass=0.0, dof=2)
    s.initialize_multiplet('chi', diag(*chi_ab), stat='fermion', mass=0.0, dof=2)
    s.add_process('dec', ['phi'], ['psi', 'chi'], K_ab, flavor=[np.einsum('i,j->ij', e[k], e[k])[None] for k in range(2)], **frozen)
    s.add_process('el', ['phi', 'chi'], ['phi', 'chi'], const(c_el), flavor=[np.diag(g_el)[None, :, None, :]], **frozen)
    s.add_process('3to2', ['phi', 'phi', 'phi'], ['psi', 'chi'], const(c_3), flavor=[np.diag(g_3)[None, None, None]], **frozen)
    return s

def condensate_species():
    s = same_samples(BEST(q_min=0.05, q_max=30.0, n_grid=12), KINDS)
    s.initialize_species('phi', be(2.0), stat='boson', mass=2.0, n0=0.3)
    for name, init in (('pa', psi_ab[0]), ('pb', psi_ab[1]), ('ca', chi_ab[0]), ('cb', chi_ab[1])):
        s.initialize_species(name, init, stat='fermion', mass=0.0, dof=2)
    for x, c, g, g3 in (('a', c_a, g_el[0], g_3[0]), ('b', c_b, g_el[1], g_3[1])):
        s.add_process('dec' + x, ['phi'], ['p' + x, 'c' + x], const(c), **frozen)
        s.add_process('el' + x, ['phi', 'c' + x], ['phi', 'c' + x], const(c_el * g * g), **frozen)
        s.add_process('3to2' + x, ['phi', 'phi', 'phi'], ['p' + x, 'c' + x], const(c_3 * g3 * g3), **frozen)
    return s

for label, with_flavors, per_flavor, names, dt in (
        ("psi_i <-> phi chi_i, phi chi_i <-> phi chi_i", decay_flavors, decay_species, {'psi': ('pa', 'pb'), 'chi': ('ca', 'cb')}, 1.0),
        ("psi psi <-> psi psi", self_flavors, self_species, {'psi': ('pa', 'pb')}, 1.0),
        ("phi with a zero mode <-> psi_i chi_i, 2 <-> 2, 3 <-> 2", condensate_flavors, condensate_species, {'psi': ('pa', 'pb'), 'chi': ('ca', 'cb')}, 0.3)):
    for method, j_sig, adapt in (('exprb', None, False), ('exprb', None, True), ('exprb_full', 0.0, False), ('exprb_full', None, False)):
        with quiet():
            sm, ss = (advance(build(), method, 2, dt, j_sig, adapt) for build in (with_flavors, per_flavor))
        diff = max(np.abs(sm.density[m][:, i, i].real / ss.distributions_1d[sp] - 1.0).max() for m in names for i, sp in enumerate(names[m]))
        diff = max([diff, abs(sm.current_time / ss.current_time - 1.0)] + [abs(sm.zero_mode[sp] / ss.zero_mode[sp] - 1.0) for sp in sm.zero_mode]
                   + [np.abs(sm.distributions_1d[sp] / ss.distributions_1d[sp] - 1.0).max() for sp in sm.species_list])
        off = max(np.abs(sm.density[m][:, 0, 1]).max() for m in names)
        if method == 'exprb_full' and j_sig is None:
            print(f"  ....  {label}, exprb_full with the solver's J_SIG: {diff:.1e}   (the significance of a Jacobian entry is "
                  "tested per pair of nodes with flavors, entry by entry without; no criterion)")
        else:
            check(f"{label}, {method}{', steps by the controller' if adapt else ''}{'' if j_sig is None else ', every Jacobian entry kept (J_SIG = 0)'}",
                  diff < ROUNDING and off < ROUNDING, f"max rel diff {diff:.1e}, largest |rho_12| {off:.1e}" + (f", t = {sm.current_time:.2e}" if adapt else ""))


# ---- 3. two flavors that mix against the exact solution ---------------------------
print("\n3. two flavors with a Hamiltonian, one coupled to a prescribed bath, against the exact solution")
T3, M3, GAMMA_0, THETA, G3 = 2.5, 1.0, 0.1, 0.3, 2
P1 = np.diag([1.0, 0.0])
MIX = np.array([[-np.cos(2 * THETA), np.sin(2 * THETA)], [np.sin(2 * THETA), np.cos(2 * THETA)]])
M2_mix = const(16.0 * np.pi * M3 * GAMMA_0 * G3)

def mixing(H):
    """psi_1 <-> phi chi with a Maxwell-Boltzmann bath: Pi- = Gamma P_1, Pi+ = Gamma exp(-E/T) P_1, Gamma = Gamma_0 m/E."""
    s = BEST(q_min=0.1, q_max=30.0, n_grid=16)
    s.initialize_multiplet('psi', lambda q: 0.05 / (np.exp(np.sqrt(q * q + M3 * M3) / T3) + 1.0) * P1, stat='fermion', mass=M3, dof=G3)
    s.initialize_species('phi', lambda q: np.exp(-q / T3), stat='mb', mass=0.0, dof=1)
    s.initialize_species('chi', lambda q: np.exp(-q / T3), stat='mb', mass=0.0, dof=1)
    s.species_list = []                              # the bath is prescribed
    s.set_hamiltonian('psi', H)
    s.add_process('dec', ['psi'], ['phi', 'chi'], M2_mix, flavor=[np.array([1.0, 0.0])[:, None, None]], neval=NEVAL)
    return s

def exact_step(rho, gain, loss, H, dt):
    """rho(dt) of d rho/dt = gain - K rho - rho K^dagger, K = (gain + loss)/2 + i H: the matrix exponential of the
    system with the constant gain as a fifth variable (independent of the solver)."""
    K = 0.5 * (gain + loss) + 1j * H
    L = np.zeros((5, 5), complex)
    L[:4, :4] = -(np.kron(K, np.eye(2)) + np.kron(np.eye(2), K.conj()))
    L[:4, 4] = gain.reshape(-1)
    return (expm(L * dt)[:4] @ np.append(rho.reshape(-1), 1.0)).reshape(2, 2)

DT3, basis2 = 5.0, _hermitian_basis(2)
for omega in (1e-3, 1.0, 1e3):
    with quiet():
        s = mixing(lambda solver, w=omega: np.broadcast_to(0.5 * w * MIX, (solver.n_grid, 2, 2)))
        E = np.sqrt(s.r_grids['psi']**2 + M3**2)
        Gamma = GAMMA_0 * M3 / E
        rho_closed = s.density['psi'].copy()         # stepped with the rates in closed form
        rho_measured = s.density['psi'].copy()       # stepped with the potentials the solver measured
        for _ in range(4):
            evolve(s, 'exprb', 1, DT3)
            gain, loss = (_matrices(basis2, x['psi']) for x in (s.gain_potentials, s.loss_potentials))
            for i in range(s.n_grid):
                rho_closed[i] = exact_step(rho_closed[i], Gamma[i] * np.exp(-E[i] / T3) * P1, Gamma[i] * P1, 0.5 * omega * MIX, DT3)
                rho_measured[i] = exact_step(rho_measured[i], gain[i], loss[i], 0.5 * omega * MIX, DT3)
    rho = s.density['psi']
    d_step, d_all = ((frob(rho - x) / frob(x)).max() for x in (rho_measured, rho_closed))
    tag = f"omega/Gamma = {omega / Gamma.max():.0e} .. {omega / Gamma.min():.0e}, omega dt = {omega * DT3:.0e}"
    check(f"the step alone, {tag}", d_step < ROUNDING, f"max |rho - exact| / |exact| = {d_step:.1e}")
    check(f"with the rates in closed form, {tag}", d_all < MC,
          f"{d_all:.1e}   (rho_22/rho_11 up to {(rho[:, 1, 1].real / rho[:, 0, 0].real).max():.2f})")


# ---- 4. rotation of the flavor basis -----------------------------------------------
print("\n4. the same problem in a rotated flavor basis")

class LinearInterp(besthep.MatrixInterp):
    """MatrixInterp with interpolation and extrapolation linear in the data: straight lines between the nodes,
    a least-squares line at the top as at the bottom."""
    def __init__(self, r_grid, rho, **species_):
        super().__init__(r_grid, rho, **species_)
        x = np.log(r_grid) if self._log_axis else r_grid
        y = self._y_spline(x)
        self._y_spline = make_interp_spline(x, y, k=1)
        n = max(10, len(r_grid) // 10)
        self.b_high, self.a_high = np.polyfit(np.sqrt(r_grid**2 + (self.a * self.mass)**2)[-n:], y[-n:], 1)

def turning(spectra, mixing_):
    """rho(q) = V(q) diag(spectra(q)) V(q)^dagger, V(q) = exp(i ln(1 + q) mixing): eigenvectors that turn with q"""
    w, W = np.linalg.eigh(mixing_)
    def rho(q):
        V = (W * np.exp(1j * np.log1p(q) * w)) @ W.conj().T
        return (V * np.array([f(q) for f in spectra])) @ V.conj().T
    return rho

psi0 = turning([fd(1.0, mu=1.0), fd(1.0, mu=-1.0), self_ab[1]], hermitian(3, 0.4))
chi0 = turning([fd(0.04, mu=0.5), fd(0.04, mu=-2.0)], hermitian(2, 0.4))
T_dec = np.array([rng.normal(size=(3, 1, 2)) + 1j * rng.normal(size=(3, 1, 2)) for _ in range(2)])
K0 = np.array([[1.0, 0.3 - 0.4j], [0.3 + 0.4j, 0.7]])
def K_dec(momenta):                        # K[k, l](p): a positive matrix times a function of the momenta
    p_psi, p_phi = momenta[0], momenta[1]
    return 0.05 * K0[:, :, None] * (1.0 + (p_psi * p_phi).sum(axis=0)**2 / (1.0 + (p_psi**2).sum(axis=0) * (p_phi**2).sum(axis=0)))
G = np.eye(3) + hermitian(3, 0.3)
T_sc = np.einsum('ca->ac', G)[:, None, :, None]                               # psi phi <-> psi phi, M[a; c] = G[c, a]
T_self = np.einsum('ca,db->abcd', G, G) + np.einsum('da,cb->abcd', G, G)      # psi psi <-> psi psi
H_q = hermitian(3, 1.0), hermitian(3, 0.05)

def rotated(U_psi, U_chi, method, n_grid=12):
    """rho -> U rho U^dagger, H -> U H U^dagger, the amplitude's index of an incoming leg with conj(U), of an
    outgoing leg with U. The rates of the species and the adaptation of Vegas see traces only: the same samples."""
    s = BEST(q_min=0.1, q_max=30.0, n_grid=n_grid)
    turn = lambda U, f: (lambda q: U @ f(q) @ U.conj().T)
    s.initialize_multiplet('psi', turn(U_psi, psi0), stat='fermion', mass=1.0, dof=2)
    s.initialize_multiplet('chi', turn(U_chi, chi0), stat='fermion', mass=0.04, dof=2)
    s.initialize_species('phi', mb(0.0, mu=-0.5), stat='mb', mass=0.0, dof=1)
    s.set_hamiltonian('psi', lambda solver: np.array([U_psi @ (H_q[0] / q + H_q[1]) @ U_psi.conj().T for q in solver.r_grids['psi']]))
    Uc = U_psi.conj()
    s.add_process('dec', ['psi'], ['phi', 'chi'], K_dec, flavor=np.einsum('ia,jb,kaxb->kixj', Uc, U_chi, T_dec), neval=2 * NEVAL)
    s.add_process('sc', ['psi', 'phi'], ['psi', 'phi'], const(3.0), flavor=[np.einsum('ia,jc,axcy->ixjy', Uc, U_psi, T_sc)], neval=2 * NEVAL)
    s.add_process('self', ['psi', 'psi'], ['psi', 'psi'], const(10.0),
                  flavor=[np.einsum('ia,jb,kc,ld,abcd->ijkl', Uc, Uc, U_psi, U_psi, T_self)], neval=2 * NEVAL)
    return evolve(s, method, 2, 1.0)

T_3 = T_dec[1, :, 0, :][None, None, None]                                         # phi phi phi <-> psi chi: a general complex matrix

def rotated_condensate(U_psi, U_chi, method):
    """psi and chi massless and phi a massive boson with a zero mode, at rest in phi <-> psi chi, phi psi <-> phi psi
    and phi phi phi <-> psi chi: the three kinds of zero-mode terms (two, three and four legs in motion)."""
    s = BEST(q_min=0.05, q_max=30.0, n_grid=10)
    turn = lambda U, f: (lambda q: U @ f(q) @ U.conj().T)
    s.initialize_species('phi', be(2.0), stat='boson', mass=2.0, n0=0.3)
    s.initialize_multiplet('psi', turn(U_psi, psi0), stat='fermion', mass=0.0, dof=2)
    s.initialize_multiplet('chi', turn(U_chi, chi0), stat='fermion', mass=0.0, dof=2)
    s.set_hamiltonian('psi', lambda solver: np.array([U_psi @ (H_q[0] / q + H_q[1]) @ U_psi.conj().T for q in solver.r_grids['psi']]))
    s.add_process('dec', ['phi'], ['psi', 'chi'], K_dec, flavor=np.einsum('ia,jb,kaxb->kxij', U_psi, U_chi, T_dec), neval=2 * NEVAL)
    s.add_process('sc', ['phi', 'psi'], ['phi', 'psi'], const(c_el), flavor=[np.einsum('ia,jc,axcy->xiyj', U_psi.conj(), U_psi, T_sc)], neval=2 * NEVAL)
    s.add_process('3to2', ['phi', 'phi', 'phi'], ['psi', 'chi'], const(c_3), flavor=[np.einsum('ia,jb,xyzab->xyzij', U_psi, U_chi, T_3)], neval=2 * NEVAL)
    start = {m: s.density[m].copy() for m in s.density}
    evolve(s, method, 2, 0.3)
    s.moved = max((frob(s.density[m] - start[m]) / frob(start[m])).max() for m in start)
    return s

def turned_back(s0, s1, measure):
    return max(measure(s0, m, U.conj().T @ s1.density[m] @ U) for m, U in (('psi', U_psi), ('chi', U_chi)))

def largest(s0, m, rho):                   # |rho - rho_0| / |rho_0| at the node where it is largest
    return (frob(rho - s0.density[m]) / frob(s0.density[m])).max()

def weighted(s0, m, rho):                  # the same, summed over the grid with the weights of the number
    w = grid_weights(s0.r_grids[m]) * s0.r_grids[m]**2
    return (w @ frob(rho - s0.density[m])) / (w @ frob(s0.density[m]))

U_psi, U_chi = unitary(3), unitary(2)
solver_interp = besthep.MatrixInterp
besthep.MatrixInterp = LinearInterp
# with a zero mode 'exprb' alone: 'exprb_full' takes fermions of that problem to their ceiling, where 1 - f, and with it
# the agreement of the two runs, has the eight digits of the ceiling
for label, problem, methods in (("", rotated, ('exprb', 'exprb_full')), (", phi with a zero mode", rotated_condensate, ('exprb',))):
    for method in methods:
        with quiet():
            s0, s1 = problem(np.eye(3), np.eye(2), method), problem(U_psi, U_chi, method)
        diff = max([turned_back(s0, s1, largest), np.abs(s1.distributions_1d['phi'] / s0.distributions_1d['phi'] - 1.0).max()]
                   + [abs(s1.zero_mode[sp] / s0.zero_mode[sp] - 1.0) for sp in s0.zero_mode])
        check(f"linear interpolation{label}, {method}", diff < ROUNDING, f"max |U^+ rho' U - rho| / |rho| = {diff:.1e}"
              + (f"   (rho moved by up to {s0.moved:.1e})" if hasattr(s0, 'moved') else ""))
besthep.MatrixInterp = solver_interp
for n_grid in (12, 24):
    with quiet():
        s0, s1 = rotated(np.eye(3), np.eye(2), 'exprb', n_grid), rotated(U_psi, U_chi, 'exprb', n_grid)
    print(f"  ....  the solver's interpolation, exprb, {n_grid} nodes: {turned_back(s0, s1, weighted):.1e} of the number, "
          f"{turned_back(s0, s1, largest):.1e} at the worst node   (it is not linear in the data; no criterion)")


# ---- 5. CP asymmetry matrix of a decay with three lepton flavors -----------------
print("\n5. asymmetry matrix of N -> l Phi, N -> lbar Phibar against arXiv:1112.4528 eq. (47)")
h = 0.3 * (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))            # Yukawa couplings h[alpha, j], N_1 the lightest
hh = h.conj().T @ h
x = np.array([1.0, 7.0, 40.0])                                                # (M_j / M_1)^2
xi = lambda x: 2.0 / 3.0 * x * ((1 + x) * np.log((1 + x) / x) - (2 - x) / (1 - x))
LOOP = -3.0 / (32.0 * np.pi)
# amplitude of N_1 -> l_alpha Phi: the tree and the absorptive parts of the two one-loop structures. The absorptive
# phase (i LOOP) sits in the amplitudes A_k, the couplings in the tensors T_k; the CP conjugate has conj(T_k), the same A_k
T_cp = np.array([h[:, 0], sum(h[:, j] * hh[0, j] * xi(x[j]) / np.sqrt(x[j]) for j in (1, 2)),
                 sum(h[:, j] * hh[j, 0] * 2.0 / (3.0 * (x[j] - 1.0)) for j in (1, 2))])[:, None, :, None]   # legs N, l, Phi
A_cp = np.array([1.0, 1j * LOOP, 1j * LOOP])
K_cp = lambda momenta: np.outer(A_cp.conj(), A_cp)[:, :, None] * np.ones(momenta.shape[2])
eps_47 = 3.0 / (32.0 * np.pi * hh[0, 0].real) * sum(
    1j * (np.outer(h[:, 0], h[:, j].conj()) * hh[j, 0] - np.outer(h[:, j], h[:, 0].conj()) * hh[0, j]) * xi(x[j]) / np.sqrt(x[j])
    + 1j * 2.0 / (3.0 * (x[j] - 1.0)) * (np.outer(h[:, 0], h[:, j].conj()) * hh[0, j] - np.outer(h[:, j], h[:, 0].conj()) * hh[j, 0])
    for j in (1, 2))
# eq. (47) is the difference over the tree-level rate; the production measured contains the |loop|^2 terms
with_loops = sum((np.abs(A_cp @ T)**2).sum() for T in (T_cp[:, 0, :, 0], T_cp[:, 0, :, 0].conj())) / (2.0 * hh[0, 0].real)

K_conj = lambda momenta: K_cp(momenta).conj()                                # the reverse K that CPT gives a pair by itself
no_leptons = lambda q: np.zeros((3, 3))

def leptons(paired, K_rev, l=no_leptons, lbar=no_leptons, **sampling):
    s = BEST(q_min=0.05, q_max=60.0, n_grid=12)
    s.initialize_species('N', fd(1.0, 0.5), stat='fermion', mass=1.0, dof=2, antiparticle='N')
    s.initialize_species('Phi', be(0.0), stat='boson', mass=0.0, dof=2, antiparticle='Phibar')
    s.initialize_species('Phibar', be(0.0), stat='boson', mass=0.0, dof=2)
    s.initialize_multiplet('l', l, stat='fermion', mass=0.0, dof=2, antiparticle='lbar')
    s.initialize_multiplet('lbar', lbar, stat='fermion', mass=0.0, dof=2)
    s.add_process('dec', ['N'], ['l', 'Phi'], K_cp, flavor=T_cp, mesq_backward=K_rev, **sampling)
    s.add_process('decbar', ['N'], ['lbar', 'Phibar'], K_cp, flavor=T_cp.conj(), mesq_backward=K_rev,
                  cp_conjugate='dec' if paired else None, **sampling)
    return s

def asymmetry(paired):
    s = leptons(paired, None if paired else K_conj, neval=NEVAL)
    gvar.ranseed(SEED)
    s.compute_rates()
    made, made_bar = (_matrices(_hermitian_basis(3), s.gain_potentials[sp]) for sp in ('l', 'lbar'))
    total = np.trace(made + made_bar, axis1=1, axis2=2).real
    nodes = total > 0.0
    eps = (made[nodes] - made_bar[nodes].conj()) / total[nodes, None, None] * with_loops
    return np.abs(eps - eps_47).max() / np.abs(eps_47).max()

with quiet():
    d_pair, d_separate = asymmetry(True), asymmetry(False)
check("as a CP-conjugate pair (common samples)", d_pair < ROUNDING, f"max |asymmetry matrix - eq. (47)| / |eq. (47)| = {d_pair:.1e}")
print(f"  ....  as two separate processes: {d_separate:.1e}   (the Monte Carlo noise of two rates; |eq. (47)| = {np.abs(eps_47).max():.1e})")

# the reverse direction, l Phi -> N and lbar Phibar -> N, with leptons in coherence: the potentials of l and lbar and the
# rates of N, Phi, Phibar on the same samples
l0 = turning([fd(0.0, mu=1.0), fd(0.0, mu=-1.0), fd(0.0, 0.3)], hermitian(3, 0.4))
lbar0 = turning([fd(0.0, 0.5), fd(0.0, mu=-2.0), fd(0.0, mu=0.5)], hermitian(3, 0.4))

def reverse(paired, K_rev):
    s = same_samples(leptons(paired, K_rev, l0, lbar0, **frozen), {'N': 0, 'Phi': 1, 'Phibar': 1, 'l': 2, 'lbar': 2})
    s.compute_rates()
    return [x[sp] for x in (s.gain_potentials, s.loss_potentials) for sp in s.density] + [x[sp] for x in (s.gain_rates, s.loss_rates) for sp in s.species_list]

apart = lambda a, b: max(np.abs(x - y).max() / np.abs(y).max() for x, y in zip(a, b))
with quiet():
    default, forward, conjugate, as_pair = reverse(False, None), reverse(False, lambda momenta: K_cp(momenta)), reverse(False, K_conj), reverse(True, None)
check("an explicit reverse K equal to the forward K = the default", apart(forward, default) < ROUNDING,
      f"max rel diff of the potentials and rates {apart(forward, default):.1e}")
check("the reverse of a pair = conj(K) with the tensors of the forward", apart(as_pair, conjugate) < ROUNDING,
      f"{apart(as_pair, conjugate):.1e}   (conj(K) in place of K moves them by {apart(conjugate, default):.1e})")


# ---- 6. checkpoint ------------------------------------------------------------------
print("\n6. checkpoint round trip")
def H_mix(solver):
    return np.broadcast_to(0.5 * MIX, (solver.n_grid, 2, 2))

with quiet(), tempfile.TemporaryDirectory() as scratch:
    ck = os.path.join(scratch, 'ck.pkl')
    s = evolve(mixing(H_mix), 'exprb', 2, DT3)
    s.save_checkpoint(ck)
    saved = s.density['psi'].copy()
    evolve(s, 'exprb', 2, DT3)
    r = BEST(q_min=0.1, q_max=30.0, n_grid=16)
    r.load_checkpoint(ck, matrix_elements_squared={'dec': M2_mix}, hamiltonians={'psi': H_mix})
    r.species_list = []                              # as in the run that was saved
    restored = np.array_equal(r.density['psi'], saved)
    evolve(r, 'exprb', 2, DT3)
diff = (frob(r.density['psi'] - s.density['psi']) / frob(s.density['psi'])).max()
check("density matrix restored, resumed run against the run that went on", restored and diff < MC,
      f"identical after loading: {restored}; after two more steps {diff:.1e}   (Vegas restarts from the saved map)")


# ---- 7. a Hamiltonian that depends on the state -----------------------------------
print("\n7. a Hamiltonian that depends on the state, given with its derivative: one exprb_full step")
N7, MU, DT7 = 6, 3.0, 0.4
H_vac = hermitian(2)
start7 = {'nu': (np.array([[0.6, 0.1], [0.1, 0.1]]), 3.0), 'nubar': (np.array([[0.3, 0.05j], [-0.05j, 0.2]]), 2.0)}     # rho(q) = matrix * exp(-q / scale)
coordinates = lambda rho: np.einsum('aij,nji->na', basis2, rho).real

def H_of(sp, rho, q):
    """nu: H_vac / q + MU (<rho_nu> - conj <rho_nubar>), <.> the mean over the nodes; nubar: minus the conjugate of that."""
    H = H_vac / q[:, None, None] + MU * (rho['nu'].mean(axis=0) - rho['nubar'].mean(axis=0).conj())
    return H if sp == 'nu' else -H.conj()

def dH_of(sp):
    """dH[node, i, j, k] by the coordinate a of rho at the node m (k = 4 m + a): MU B_a / N7 of nu, -MU conj(B_a) / N7 of nubar."""
    d = np.broadcast_to(MU / N7 * np.moveaxis(basis2, 0, -1)[None, :, :, None, :], (N7, 2, 2, N7, 4)).reshape(N7, 2, 2, -1)
    d = {'nu': d, 'nubar': -d.conj()}
    return d if sp == 'nu' else {sp2: -x.conj() for sp2, x in d.items()}

def rhs(x, q):
    """d x / dt of the coordinates of both species from -i [H(rho), rho], in matrices (independent of the solver)."""
    rho = {sp: _matrices(basis2, part.reshape(N7, -1)) for sp, part in zip(start7, np.split(x, 2))}
    turn = lambda H, r: coordinates(-1j * (H @ r - r @ H)).ravel()
    return np.concatenate([turn(H_of(sp, rho, q), rho[sp]) for sp in start7])

def step7(with_derivative):
    s = BEST(q_min=0.5, q_max=5.0, n_grid=N7)
    for sp, (matrix, scale) in start7.items():
        s.initialize_multiplet(sp, lambda q, matrix=matrix, scale=scale: matrix * np.exp(-q / scale), stat='fermion', mass=0.0, dof=1)
        s.set_hamiltonian(sp, lambda solver, sp=sp: H_of(sp, solver.density, solver.r_grids[sp]),
                          jacobian=(lambda solver, sp=sp: dH_of(sp)) if with_derivative else None)
    x = lambda: np.concatenate([coordinates(s.density[sp]).ravel() for sp in start7])
    x_start = x()
    evolve(s, 'exprb_full', 1, DT7)
    return s.r_grids['nu'], x_start, x()

with quiet():
    (q7, x0, x1), x1_frozen = step7(True), step7(False)[2]
F7 = rhs(x0, q7)
J7 = np.array([(rhs(x0 + dx, q7) - rhs(x0 - dx, q7)) / 2.0 for dx in np.eye(x0.size)]).T      # exact: the right-hand side is quadratic in the state
L7 = np.zeros((x0.size + 1, x0.size + 1))
L7[:-1, :-1], L7[:-1, -1] = J7 * DT7, F7 * DT7
linearized = x0 + expm(L7)[:-1, -1]                    # the equations linearized about the start, solved over the step
d7, d7_frozen = (np.abs(x - linearized).max() / np.abs(linearized - x0).max() for x in (x1, x1_frozen))
check("the step = the exponential of the linearized equations", d7 < ROUNDING,
      f"max |difference| / |change| = {d7:.1e}   (without the derivative, H frozen over the step: {d7_frozen:.1e})")

print(f"\n{sum(rows)}/{len(rows)} checks passed")
sys.exit(0 if all(rows) else 1)
