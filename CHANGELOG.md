# Changelog

### v1.3.9
- Flavor coherence: a species whose flavors mix is evolved as its density
  matrix ρ(q), a hermitian N × N matrix at every grid point
  (`initialize_multiplet`; the state is `solver.density[species]`). A process
  with such legs takes the flavor structure of its amplitude,
  `add_process(..., flavor=[T_1, …, T_K])` for
  `M[i_1 … i_n](p) = Σ_k T_k[i_1 … i_n] A_k(p)`, and its
  `matrix_element_squared` returns K_kl = Σ A_k* A_l. The collision term of a
  species is C = ½ {Π⁺, 1 + η ρ} − ½ {Π⁻, ρ}; the matrices Π± are integrated
  by Vegas from the amplitude and the density matrices of the other legs, for
  any number of legs and any statistics, nonlinear in all of them.
  `set_hamiltonian` adds −i [H, ρ]. The steps are `exprb` (node by node, with
  the Hamiltonian and the damping in the exponential) and `exprb_full` (the
  Jacobian over all species, with dH/dρ if given). CP-conjugate pairs,
  `mesq_backward`, legs in the zero mode of a boson without flavors, custom
  terms (the pair Π⁺, Π⁻ in place of gain and loss), seeding, the step
  control, history (`'rho'`), moments and checkpoints (`hamiltonians=`)
  include species with flavors. The limits are listed in `README4AI.md`.
  `examples/flavor_mixing.py`, `scripts/check_density_matrix.py`.
- With one flavor a run reproduces the run of the species without flavors to
  rounding, and so do flavors that do not mix against one species per flavor
  on the same samples; with `exprb_full` only if every Jacobian entry is kept
  (`J_SIG = 0`) (`scripts/check_density_matrix.py`). Runs without flavors are
  not changed by this; the grid ends below move some of them at the level of
  rounding.
- Fixed: the ends of a logarithmic grid could miss `q_min` and `q_max` in the
  last digit (the grid was `np.logspace` of the rounded logarithms; with
  `q_max = 20` its top node was 20.000000000000004). A table of the initial
  distribution that ends at `q_max` then had its top node filled by the
  extrapolation and not by the table's own value (f ∝ q⁻³ on [0.1, 20]: 0.84
  of it), and likewise at `q_min`. The grids are now
  `np.geomspace(q_min, q_max, n_grid)`: both ends exact, the nodes between
  them the same numbers as before. A run whose end nodes move by this last
  digit changes at the level of rounding (the examples: 1e-15 to 2e-13 of f);
  a grid whose ends were exact is unchanged.
- Fixed: `grid_weights` on a logarithmic grid of exactly four points gave the
  first node 17/24 of h q where the 3/8 rule has 3/8. Every other grid size
  is unchanged.
- Fixed: `exprb_seq` stepped a negative gain or loss without a message. The
  exponential steps make their A and Γ of a gain ≥ 0 and a loss ≥ 0 and clip
  both at zero (`assemble_A_Gamma`). `exprb`, `exprb2` and `exprb_full`
  compared the result with the net rate of the first pass and stopped on a
  difference; `exprb_seq` did not, nor did the second pass of `exprb2`. A
  custom term that returned its net rate as the gain ran through `exprb_seq`
  to a wrong result (a relaxation term: n/n₀ = 1.001 after three steps where
  0.895 is right), and so did a process with a negative reverse |M|² stepped
  on its own (the remainder processes of a CPT pair, in a unit without
  zero-mode terms: f_l − f_l̄ with the wrong sign after two steps). Every
  step that is made of A and Γ now goes through the one check, each unit of
  `exprb_seq` and the second pass of `exprb2` included, and a negative gain
  or loss stops it with a `ValueError` that says so (before:
  `AssertionError: exprb slot alignment broken`, which named the solver as
  the cause). A step of the extended system (zero-mode terms) takes the net
  rate and is as before. Runs that pass the check are unchanged bit for bit.
- Fixed: `evolve_step_analytical` (the step of the semi-analytical 2 → 2
  benchmark) with a `method` other than `'euler'` or `'heun'` took no step
  and still advanced the time and the step count; it now raises a
  `ValueError`. Two statements in `besthep.py` corrected: `exprb_full` makes
  one rate pass per step with one more set of samples per integration (the
  docstring said one extra pass), and the Vegas domain has 3 n − 2
  dimensions for n sampled legs (a comment said 3 n − 1).
- `ExtrapolatingInterp` takes the transformation of its data from a method
  (`_y_from_f`), which the interpolation of a density matrix replaces. The
  smallest occupation that a rate is divided by, 1e-30, has a name
  (`F_CHANGE_FLOOR`).
- `scripts/check_conjugate.py`: two forms on different samples are compared
  by the means of two runs each, one in either direction over the grid,
  against the standard error from the spreads of those runs. The former
  criterion, one run of each against the spread of two runs of the reference
  at the worst node, failed a line by chance in about one run in six (the
  script then ended with 54/55).
- Documentation: `README.md` is now the short introduction. Everything else
  is in one file, `README4AI.md`, written for AI assistants and as the
  reference for a person: the text that the README held on each feature,
  the conventions, the calls of a run script with their arguments, the
  limits, how the solver works (the exact kinematics, the Monte Carlo
  estimate of a rate, the steps), every function, number, attribute and
  message of `besthep.py`, and the known open points.

### v1.3.8
- Fixed: on a grid that spans many decades, the rates of a process with four
  or more legs missed part of the integral, and a run lost particles (seen
  for a hard particle that scatters off a soft thermal bath). The momentum of
  a sampled leg was drawn in equal steps of p up to the top of the grid, and
  almost all of these steps lie far above the momenta that matter. It is now
  drawn along the axis of its species' grid: in equal steps of ln p on a
  logarithmic grid.
- Fixed: a reaction with a threshold, seen from an incoming particle (two
  light particles into heavier ones), came out noisy and too low on the rate
  passes running upwards in momentum. The other incoming particle was sampled
  over all momenta of the grid, although only those above the threshold
  count. The window and the cone of 1.3.4 now bound it too.
- Fixed: the gain rate of a grid point could come out far too low and still
  carry a small error. This happened far from balance (a hard particle that
  scatters off a soft thermal bath), just below a sharp line of a
  distribution, and for a species observed as a product of a reaction. The
  gain was taken from the Vegas map it shares with the loss, and that map
  follows the larger of the two. The gain is now integrated on a map of its
  own wherever the samples common to the two directions take nothing off the
  error of the net rate. Where that map has not adapted to a new grid point,
  the integration is repeated (`Vegas errors - Repeated` in the summary of a
  step). For a product, the backward fallback of earlier versions had
  integrated the loss.
- `gain_fallback_ratio` replaces `bw_fallback_rel_err` (default 1; 0: the
  gain on its own map at every grid point, inf: at none). `gain_repeat_ratio`
  sets when the integration is repeated (default 2; inf: never). In
  `error_stats` the counter `bw_fallback` is now `gain_fallback`.
- Fixed: where a process is observed at two or more of its legs (two species
  that scatter off each other, both evolved; the two products of a decay), a
  rate could come out far off at the first grid points of a leg's rate pass.
  All the observed legs of a process shared its Vegas maps. The maps are now
  kept per observed leg.
- Fixed: where the Vegas samples seldom hit a narrow part of an integrand, a
  rate came out too low on every rate pass (seen for φφ ↔ φφφφ with a mass
  far below the temperature). The iterations of an integration were combined
  with weights from their own errors, and the iteration that missed the
  narrow part decided the result. The iterations are now averaged with equal
  weights. Where the samples are too few, a rate then scatters about its
  value from pass to pass, and more samples per iteration (`neval`) narrow
  the scatter.
- Fixed: with a method that makes more than one rate pass in a step (`heun`,
  the default, `exprb2`, `exprb_seq`), the rates at the first grid points of
  a later pass came out noisy and, next to a sharp line, too low. The passes
  of a step run in the same direction, and a later pass started with the
  Vegas integrators adapted to the other end of the group's grid points. It
  now starts from copies the integrators left at the grid points of their
  first use.

### v1.3.7
- Fixed (since 1.3.0): `exprb_full` could return wrong, even negative,
  values of f where f is small. The matrix whose exponential it takes has
  entries of very different size, and the small ones were lost to rounding.
  The matrix is now rescaled before the exponential and the result scaled
  back. The zero-mode steps of `exprb`, `exprb2` and `exprb_seq` use the
  same routine.

### v1.3.6
- Fixed (since 1.3.0): in the Jacobian of `exprb_full` a momentum above the
  grid counted for the last node, although f is there the tail the rates
  extrapolate and does not follow that node. The last node's own entry lost
  its sign, and a step could diverge. Such a momentum has no weight now.

### v1.3.5
- Kinematics: every sampled leg on the side of the last pair is generated by
  two-body kinematics from the four-momentum that side shares, also where the
  other side has sampled legs of its own (the third product of 2 → 3 seen from
  an incoming particle, two of the four of 2 → 4). 1.3.4 did so only where
  the observed leg alone fixed that four-momentum. Sampled over the momenta of
  the grid remain the legs on the observed leg's side of such a process, where
  every momentum is allowed.
- Fixed (since 1.3.0): sampled over the momenta of the grid, a leg on the
  pair's side fell outside what the kinematics allows for most samples, and
  the rate of a particle facing three or more free legs (what an incoming
  particle of 2 → 3 or 2 → 4 loses, what a product of 4 → 2 gains) came out
  too low.
- q_min: a leg sampled over the momenta of the grid ranges from zero too
  unless its species has a zero mode, as the generated legs do. Every leg of
  a reaction is then cut by the same rule.
- `scripts/check_kinematics.py`: the 2 → 4 check samples uniformly like the
  others; the importance sampling it needed is gone.

### v1.3.4
- Kinematics: a free leg that the kinematics bounds is no longer sampled over
  the momenta of the grid, most of which it does not allow. Where the observed
  leg fixes the total four-momentum of the free legs (every one of them on one
  side: a moving particle on legs at rest, a zero mode decaying or annihilating
  at rest, the parent of a decay), they are all generated by two-body
  kinematics, one after the other, each against the system of those that
  remain, whose mass is drawn between its threshold and what the leg leaves.
  Where a single free leg stands on the other side (the parent, seen from a
  decay product; the particle that meets a leg at rest), it is sampled over the
  window of its momentum and the cone about the observed leg that leave the
  others their threshold, and these follow from it in the same way. Every
  sample is then allowed, at any observed momentum. A leg generated in either
  way is cut at q_min only where its species has a zero mode.
- Fixed (1.3.3): with a leg at rest the allowed region of a sampled leg opens
  from a point at a threshold of the observed momentum (φφ ↔ φφφ, a moving φ
  on one at rest), and a rate pass running upwards in momentum (every other
  step) carried a Vegas map from the grid point below that missed what had
  opened: the grid points just above the threshold came out too low.
- Fixed (since 1.3.0): a decay into three or more had the same defect without
  legs at rest, the allowed region moving with the observed momentum: the
  parent's loss came out too low on the passes running upwards, the daughters'
  gain on those running downwards (with more daughters on the others too).

### v1.3.3
- Zero modes: any number of legs of any process at rest. Every choice of legs
  in their zero modes is one part of the process, integrated with those legs
  at rest: with two legs in motion a line at the momentum the kinematics fixes
  (two or three zero-mode particles annihilating into a pair, a decay with one
  daughter into its zero mode, next to the decay of a zero mode at rest), with
  three one integration (three-body decays and annihilations of zero modes,
  next to a 2 → 2 process with one leg at rest), with four or more the Monte
  Carlo over the legs in motion with the others frozen at rest, each part a
  rate pass of its own (a 2 ↔ 3 process with one leg at rest: φφ ↔ φφφ takes
  six passes instead of two; `solver.zero_mode_sampled = False` leaves these
  parts out). Nothing is left out but the exchange between zero modes of equal
  mass in forward scattering.
  A term carries its derivatives with respect to its zero modes (one
  evaluation instead of two; products of zero modes enter the Jacobian of the
  exponential steps exactly), identical legs are taken once, and a reaction
  that changes no grid (χχ ↔ χχφ with φ at rest) is counted on its incoming
  legs.
  `scripts/check_zero_mode.py` checks the new terms against closed forms, the
  Vegas rate and each other.
- Fixed: a four-leg process other than 2 → 2 (1 → 3, 3 → 1) with a leg at
  rest on the observed leg's side was integrated over the range of the 2 → 2
  topology (over nothing, for a decay with one daughter at rest: the parent's
  grid lost what the daughters' grid never received). A decay at rest of a zero
  mode lighter than the mass difference of its daughters was taken as open.
- Output: the header of a rate pass shows the reaction, the observed leg in
  brackets and a leg at rest in its zero mode as species(0)
  (`2to3: [phi] phi -> phi(0) phi phi`).

### v1.3.2
- Zero mode: a massive boson carries the states p < q_min as one number next
  to its grid, `solver.zero_mode[species]` (comoving), from the initial
  distribution below q_min and `initialize_species(..., n0=)`. Vegas leaves
  p < q_min to it; a 2 → 2 process with a leg in the zero mode is integrated with that
  leg at rest (no Vegas, N₀ consumed, N₀ + V₀ produced), a 1 ↔ 2 process with
  its single leg in the zero mode decays at rest onto a line of two grid spacings
  around p* (number exact, energy while a p* lies on the grid; q_max well above
  a_end p* in an expansion run); a 2 → 2 process
  with both legs of a pair in zero modes (N₀²) is not integrated. The
  exponential steps take the zero mode as
  a state variable coupled to the grid (its reactions counted once, number
  conserved by construction, a fast exchange relaxed within the step; with
  `exprb_full` the zero-mode terms are in
  the full Jacobian with the nodes they couple), the explicit steps give it
  what its terms exchanged. Bose condensation of
  a supercritical boson, its evaporation under expansion and the decay of a
  condensate come out of the run. Moments, history (`'n0'`), checkpoints and
  `scripts/plot.py` include the zero mode. Runs of massive bosons change by the
  legs below q_min (per-cent level where q_min is not small against the momenta).
  `examples/inflaton_bec.py`, `scripts/check_zero_mode.py`, `scripts/plot_bec.py`.
- Fixed: the backward fallback of a grid point is chosen by the error of the
  net rate, not of the backward rate alone (at a Bose-enhanced node the two
  directions nearly cancel on common samples; an independent estimate broke
  the cancellation and gave the node a spurious net rate). The iteration
  weights of a rate are relative (no overflow when an integrand underflows).
  A checkpoint is written to a temporary file and moved into place (a killed
  job leaves no truncated checkpoint), and a load error reaches every rank.
  The quality-control counters of a rate pass are summed over the ranks. An
  |M|² that is nan off shell is masked. A re-initialization clears the empty
  mark of an earlier one. A custom term without a Jacobian enters the
  full-Jacobian step with the exponential steps' diagonal,
  −loss/f + η gain/(1 + ηf) (η = +1, −1, 0 for bosons, fermions,
  Maxwell–Boltzmann), not −loss/f.
- Moments by Simpson's rule in ln q on a log grid (`grid_weights`; the trapezoid
  rule otherwise): `compute_moments`, the initialization printout, the zero mode's
  weights, `examples/Mdecay_cp.py`, `scripts/plot_decay.py`,
  `scripts/check_asymmetry.py`. The trapezoid rule in q overestimated n and e by
  a few 0.1 % on the grids of the examples; history values move by that much.
- Fermion occupations driven past 1 by a step that is not bound by construction
  (heun, the exprb2 correction, exprb_full) are set to `F_FERMION_MAX` = 1 − 1e-8
  and reported, as negative ones are set to the floor; the interpolator takes
  such values. The constant keeps the consistency check of the exponential
  steps within its tolerance.

### v1.3.1
- CP violation: the reverse direction of a process no longer has to carry the
  forward |M|^2. `add_process(..., mesq_backward=func)` gives
  the reverse |M|^2 directly (a process whose reverse is its own CP conjugate, or
  a subtracted remainder); `add_process(..., cp_conjugate='name')` links a process
  to its CP conjugate: the two are integrated on the same Vegas samples slot by
  slot, so that the difference of a particle's and its antiparticle's
  distributions is free of the noise they share, and without a reverse |M|^2 of
  their own each one's reverse is the other's forward |M|^2 (CPT). The backward
  fallback and the quality control of a grid point treat a pair as a whole, its
  iterations are combined with one weight per iteration (as for every process,
  see Fixed below), and in `exprb_seq` a pair is one substep.
  `initialize_species(..., antiparticle=)` declares antiparticles (a
  self-conjugate species names itself); the solver
  checks a pair slot by slot (mass, statistics, dof, grid, identical particles,
  declared antiparticles, same neval/nitn/alpha, species initialized before, a
  reverse |M|^2 for both members or neither), not the physics (CPT consistency,
  unitarity and the real-intermediate-state subtraction are the user's; see the
  README). Jacobian, ledgers and checkpoints work as for any process
  (`matrix_elements_squared={'name': (func, func_backward)}`; a checkpoint
  restores what was there and refuses a reverse |M|^2 for a process saved without
  one). `scripts/check_conjugate.py`.
- Custom collision terms: `add_custom_term(name, func, jacobian=None)` with
  `func(solver) -> {species: (gain, loss)}` on the grid. They take part in every
  rate pass, in the exponential steppers, in the seeding of empty species and
  in the per-process gain/loss ledgers like a process; checkpoints store them by
  function name (`load_checkpoint(..., custom_terms=...)`).
- `solver.step_hook(solver)` is called at the start of every step (medium
  quantities such as thermal or Debye masses computed once per step; mass
  functions and matrix elements may read the solver).
- `solver.compute_rates()` runs a rate pass without stepping (rates and the
  per-process gain/loss ledgers at the current state).
- New method `exprb2` (two-stage exponential Rosenbrock, ETD2RK; `exprb2_update`):
  the `exprb` predictor, a second rate pass at the predicted state and a φ₂
  correction. Second order; a stiff species follows its moving equilibrium with
  the physical lag 1/Γ, where `exprb` lags by one step, so quantities sourced by
  that departure (a CP asymmetry in strong wash-out) no longer need dt ≪ 1/Γ.
- `examples/Mdecay_cp.py`: the CP asymmetry of N ↔ Φ l as a result of the run,
  with the decay and its CP conjugate as a pair (each with its forward |M|^2 as
  the reverse one), l and lbar as species, the plasma coupling of the leptons as
  a custom term with its Jacobian and `exprb_full`, next to the integrated
  reference D1 of Hahn-Woernle, Plümacher & Wong 2009 (README, CP violation);
  `scripts/plot_cp.py` plots its output. `scripts/check_asymmetry.py`:
  the same asymmetry from the linear asymmetry equation (HPW's formulation) with
  the momentum-resolved N, leptons in kinetic equilibrium, `exprb2`, against an
  exact solution of the mode equations. `scripts/check_custom_term.py`: the
  decay written as one-dimensional kernels against the Vegas process (rates,
  Jacobian, evolution, seeding, checkpoint).
- Fixed: a second `BEST` instance in one MPI program took the communicator the
  first one had repointed `MPI.COMM_WORLD` at for Vegas as its world, so under
  `mpirun` every rank ran it alone (and printed); the world communicator is now
  taken once at import. Single-instance scripts are unchanged.
- Fixed: the rates of every process are taken from Vegas' per-iteration
  estimates combined with one weight per iteration (the inverse variance of the
  sum column), the combination the CP pairs use. Vegas' own weighted average of
  the joint columns [FW+BW, FW, BW] inverts a singular covariance through an SVD
  cut, which moved the loss and the gain off their common-sample estimate: in
  the Mdecay runs this was the drift of the conserved numbers and of the
  comoving energy and the step-to-step noise of the soft occupations. Elastic
  conservation is now at the quadrature level of the grid. Unpaired processes
  no longer reproduce 1.3.0 bit for bit, and the quality-control counts can
  differ from 1.3.0, since the σ they act on is now that of the scalar
  combination.
- Fixed: `load_checkpoint` left a species that the resuming script had
  initialized empty marked for seeding, so the first step after the restore
  overwrote its restored distribution with the seed spectrum; a restored
  species is now seeded only if it is still at the floor. `step_hook` is now
  called before the seeding of empty species, so the seed sees the medium of
  the step. An antiparticle declaration that contradicts an earlier one is
  refused before anything is recorded. A custom term's entry for a species
  outside `species_list` is skipped, as a process's is.
- `BEST.J_SIG` (default 1.0): in `exprb_full` an entry of the Monte Carlo
  Jacobian is used only if |J| ≥ J_SIG·σ, σ from the sum of squares of its
  sample contributions (the rate quality-control rule applied to J); the
  verbose line of the step reports the counts zeroed/kept. Unresolved entries
  of a row whose true value is ~0 (tail nodes) otherwise pair with the large
  exact couplings into that node and give the matrix exponential spurious
  eigenvalues, which blew up the self-consistent-bath runs. 0 disables.

### v1.3.0
- Exact kinematics for every process: the last two free legs are generated by
  two-body kinematics in the rest frame of their total four-momentum and
  boosted back (PDG, Kinematics review), so energy and momentum are conserved
  sample by sample. The on-shell projection, `delta_width`, `adapt_width` and
  the `max_rel_err`/`min_rel_err` thresholds are gone; the integration has one
  dimension fewer and a much smaller variance, and the default `neval` is now
  1e5. Checkpoints written by earlier versions are not compatible (different
  integrator maps).
- New method `exprb_full`: exponential Rosenbrock–Euler with the full Jacobian
  of the collision operator (assembled on the Vegas samples), for a bath that a
  slow process feeds or drains while stiff processes keep it thermal.
- `examples/Mdecay.py`: Majorana decay N ↔ Φ l with a self-consistent bath
  (decays, fermions, thermal masses, expansion); `scripts/plot_decay.py`.
- A note is printed when a massless species is initialized (its rates grow as
  1/E in the infrared; a thermal mass m ∝ 1/a caps the stiffness).
- The initialization log prints the number density n with the normalization of
  `compute_moments` (g/(2π²)); it used to print 4π∫f q² dq. Species named
  `times` or `a` are refused (keys of the history dict).

### v1.2.10
- 1↔2 processes (decays and inverse decays): energy conservation is solved
  exactly by the two-body kinematics, one log-sampled variable on the
  closed-form kinematic window; no on-shell projection, `delta_width` unused.

### v1.2.9
- Internal degrees of freedom: `matrix_element_squared` is summed over the
  internal states of every particle, initial and final; the solver divides by
  the observed species' dof (Vegas and analytical paths). Previously the
  solver multiplied by the dof of the other legs, which required an |M|^2
  averaged over all states. Species with dof = 1 are unchanged; user
  matrix elements for fermions or other multi-state species give different
  numbers than in v1.2.8. `initialize_species(..., dof=...)` documented.
- Integrand: samples with a massless leg projected to zero energy no longer
  produce inf (the phase-space factor is evaluated on valid samples only), and
  rate-density values below `rate_flush` = 1e-150 are set to zero so that
  Vegas never divides by an underflowed variance. Both affected only 1→2
  decays and massless legs at large q; other results are unchanged.

### v1.2.8
- Matrix elements: `matrix_element_squared(momenta)` returns the bare |M|^2 with
  the couplings inside; the `coupling` argument of `add_process` is gone. The
  symmetry factor for identical particles, 1/(prod n_in,s! prod n_out,s!), is applied by the
  solver (`symmetry_factor='auto'`, the default; a number overrides it). This
  is the standard convention of particle physics: |M|^2 is the squared Feynman
  amplitude with the couplings of the Lagrangian (lam^2 for
  L = -(lam/4!) phi^4), and the symmetry factors belong to the phase
  space, where the solver puts them. Not compatible with earlier
  matrix-element functions or checkpoints;
  `load_checkpoint(..., matrix_elements_squared={process name: func})`.
  The examples use lam = 1 (lam5 = 1); the paper's figures correspond to
  lam = 2 and lam5 = sqrt(12) in this convention.
- `initialize_species` accepts a tabulated spectrum, `(q, f)` arrays or a
  two-column text file; a species initialized at zero is seeded from its
  production spectrum at the first step (`f_seed`), so freeze-in runs start
  from an empty species.
- Rate quality control: a grid point is skipped only when both directions
  vanish; an empty species in the input slot previously lost its gain.
- Checkpoint: integrator maps restored but not yet re-wrapped were saved as
  their `map()` method (crash on the next resume when a backward fallback
  fired); fixed. A process that cannot be restored is an error, not a warning.
- `n_r_parallel` must divide the number of MPI ranks (was an IndexError later).

### v1.2.7
- History records each species' mass per snapshot (time-dependent masses).

### v1.2.6
- Sampling frame aligned with the observed momentum (target on the polar
  axis) and one azimuth integrated out by rotational symmetry: results
  identical, one fewer integration dimension.
- `adapt_width`: widening capped at `delta_width` = 0.05.

### v1.2.5
- Energy conservation by on-shell projection: each sample is projected onto
  the exact E_in = E_out shell (kinetic energies rescaled by (1 ∓ λ) on the
  initial/final side, λ = ΔE/K_tot, observed leg fixed) and f is read there;
  the Gaussian only weights how far off-shell the sample was. Equilibrium is
  therefore an exact fixed point (gain − loss vanishes sample by sample), and
  the width `delta_width` × K_tot keeps tracking the shell as T drops.

### v1.2.4
- Checkpoints store vegas AdaptiveMaps instead of full Integrators;
  fixes the MPI gather overflow at large neval.

### v1.2.3

- Backward (gain) rates: single joint Vegas evaluation of (FW+BW, FW, BW)
  on common sample points; the net is the correlated difference. Deep-tail
  gains become measurable. Supersedes the v1.2.1 reconstruction gate
  (removed, with `bw_recon_nsigma` and the per-direction width entry).
- BW fallback to its own adaptive map when the joint error is poor;
  unmeasurable modes are held or zeroed (subdominant only). Counts and
  min/max rel. error in the `verbose` step summary.
- `exprb_seq`: stiffness ordering now uses the f-weighted bulk loss rate
  per process (previously the per-mode maximum); mid-step interpolator
  rebuilds use a(t), the final one a(t+dt).
- ~~`2to2m1.py`: docstring documents the `coupling`/`matrix_element` convention
  (symmetry factors assumed included in |M|²).~~ *(superseded in v1.2.8: the
  solver applies the symmetry factor itself)*

### v1.2.2

- Tail extrapolation fits in the comoving energy (scale factor passed to the
  interpolator); removes a slope bias growing with expansion.
- High-side extrapolation slope: Theil–Sen fit, robust against disturbed
  boundary modes; separate `n_high` window.
- Vegas sampling domain extended past the grid top (`domain_extension`,
  default 1.5×); restores the down-scattering resupply of the top modes,
  which was truncated at `q_max` and bent the boundary band after freeze-out.
- `2to2m1.py`: accuracy defaults tightened (neval 10⁵ → 10⁶, fixed narrow
  energy-conservation width).

### v1.2.1

- New `exprb_seq` time integrator: sequential (Gauss–Seidel) exponential
  splitting over processes.
- ~~Near-equilibrium backward rates: direct net-rate integrator with a
  significance-gated reconstruction (BW = FW + net), removing the
  near-cancellation noise of subtracting two gross rates.~~
  *(superseded in v1.2.3)*
- Interior interpolation of log(1/f + η) switched to a monotone (PCHIP)
  cubic — no spline ringing across populated/empty boundaries.
- Representation floors extended and made consistent (f resolved down to
  1e-300 through the interpolator and the rate assembly).
- Checkpoint resume now restores each MPI group's adaptive integration
  widths correctly (previously they reverted to stale values on the next
  save after a resume).
- `evolve_step` rejects unknown `method` strings instead of silently
  skipping the update; overflow guard in the adaptive-dt controller for
  strongly driven Bose-enhanced modes.
- `solver.verbose = True` exposes estimator internals (BW estimator
  selection counts, rel_err statistics).
- Sub-threshold freeze-out example rewritten as the constant-dof protocol
  run (`ann` + elastic, `exprb_seq`), with matching spectra and yield plot
  scripts.
