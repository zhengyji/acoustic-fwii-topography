"""Algebraically assembled existing IBM operator with bounded-memory adjoint.

No change to the finite differences, IBM coefficients, damping, source, or CPML.
Top-only CPML memories are retained only where their input coefficient is nonzero.
The unknown reflectivity is restricted to z>=250 m, outside the top CPML.
"""
import numpy as np
import scipy.sparse as sp
from fwii2024.fd import D1_COEFFS, D2_COEFFS
from fwii2024.topography import topography_forward_step


def rows(matrix, values):
    return matrix.multiply(np.asarray(values).reshape(-1, 1)).tocsr()


def derivative(n, coefficients, spacing, degree):
    radius = len(coefficients) // 2
    return sp.diags(coefficients, np.arange(-radius, radius + 1), shape=(n, n), format="csr") / spacing**degree


class CheckpointSolver:
    def __init__(self, problem, block_size=200):
        self.problem = problem
        self.grid, self.model, self.geometry = problem.grid, problem.model, problem.geometry
        g, m, geo = self.grid, self.model, self.geometry
        self.nspace = g.nx * g.nz
        n = self.nspace
        self.block_size = block_size
        active = geo.active.ravel().astype(float)
        projection = sp.diags(active, format="csr")
        raw_x = sp.kron(sp.eye(g.nz), derivative(g.nx, D1_COEFFS[g.order], g.dx, 1), format="csr")
        raw_z = sp.kron(derivative(g.nz, D1_COEFFS[g.order], g.dz, 1), sp.eye(g.nx), format="csr")
        raw_xx = sp.kron(sp.eye(g.nz), derivative(g.nx, D2_COEFFS[g.order], g.dx, 2), format="csr")
        raw_zz = sp.kron(derivative(g.nz, D2_COEFFS[g.order], g.dz, 2), sp.eye(g.nx), format="csr")
        self.dx = ((raw_x + geo.dx_correction) @ projection).tocsr()
        self.dz = ((raw_z + geo.dz_correction) @ projection).tocsr()
        dxx = ((raw_xx + geo.dxx_correction) @ projection).tocsr()
        dzz = ((raw_zz + geo.dzz_correction) @ projection).tocsr()
        half = .5 * (m.sigmax + m.sigmaz).ravel() * g.dt
        self.c = active * g.dt**2 * m.velocity.ravel()**2 / (1 + half)
        self.previous_coefficient = -active * (1 - half) / (1 + half)
        self.current_coefficient = 2 * active / (1 + half)
        self.set_shot(problem.shot)
        self.receivers = problem.rec[:, 0] * g.nx + problem.rec[:, 1]
        self.memory_ids = np.array([], dtype=int)
        gx, gz = m.gx.ravel(), m.gz.ravel()
        if m.cpml is None:
            spatial = dxx + dzz + rows(self.dx, gx) + rows(self.dz, gz)
            self.pressure_base = rows(spatial, self.c) + sp.diags(self.current_coefficient)
            self.nstate = n
            self.fixed_blocks = None
        else:
            cpml = m.cpml
            assert np.all(cpml.a_x == 0) and np.all(cpml.kappa_x == 1)
            a, b, k = [np.broadcast_to(field, m.velocity.shape).ravel()
                       for field in (cpml.a_z, cpml.b_z, cpml.kappa_z)]
            mask = (abs(a) > 0) | (abs(k - 1) > 0)
            # All unknown cells, including edge-extended padding, must be outside CPML.
            physical_unknown = problem.update.ravel()[problem.mapping]
            assert not np.any(mask & physical_unknown)
            self.memory_ids = np.flatnonzero((a != 0) & (active != 0))
            ids = self.memory_ids
            nm = len(ids)
            insert = sp.csr_matrix((np.ones(nm), (ids, np.arange(nm))), shape=(n, nm))
            bdiag = sp.diags(b[ids], format="csr")
            derivative_extended = raw_z @ geo.extension
            mem1_p = rows(derivative_extended[ids], a[ids])
            first_p = rows(derivative_extended, 1 / k) + insert @ mem1_p
            first_m = insert @ bdiag
            mem2_p = rows((raw_z @ first_p)[ids], a[ids])
            mem2_m = rows((raw_z @ first_m)[ids], a[ids])
            coefficient = 1 / k + active * a
            second_p = rows(raw_z @ first_p, coefficient)
            second_m = rows(raw_z @ first_m, coefficient)
            pz = rows(self.dz, ~mask) + rows(first_p, mask)
            pzz = rows(dzz, ~mask) + rows(second_p, mask)
            spatial = dxx + pzz + rows(self.dx, gx) + rows(pz, gz)
            self.pressure_base = rows(spatial, self.c) + sp.diags(self.current_coefficient)
            pressure_m1 = rows(second_m + rows(first_m, gz), self.c * mask)
            pressure_m2 = rows(first_m, self.c * mask)
            self.fixed_blocks = (pressure_m1, pressure_m2, mem1_p, bdiag, mem2_p, mem2_m)
            self.nstate = n + 2 * nm
        self.pressure_base = self.pressure_base.tocsr()

    def set_shot(self, shot):
        """Reuse the same spatial operator for independently fired sources."""
        self.shot = shot
        self.source_index = shot.iz * self.grid.nx + shot.ix
        self.source = self.c[self.source_index] * shot.scale * shot.wavelet

    def matrix(self, rx, rz):
        pressure = (self.pressure_base - rows(self.dx, 2 * self.c * rx.ravel())
                    - rows(self.dz, 2 * self.c * rz.ravel())).tocsr()
        if self.fixed_blocks is None:
            result = pressure
        else:
            pm1, pm2, m1p, bb, m2p, m2m = self.fixed_blocks
            result = sp.bmat([[pressure, pm1, pm2], [m1p, bb, None], [m2p, m2m, bb]], format="csr")
        result.eliminate_zeros()
        result.sort_indices()
        return result

    def step(self, matrix, previous, state, it):
        new = matrix @ state
        new[:self.nspace] += self.previous_coefficient * previous
        new[self.source_index] += self.source[it]
        return new

    def check_step(self, rx, rz):
        rng = np.random.default_rng(546)
        n, ids = self.nspace, self.memory_ids
        active = self.geometry.active.ravel()
        previous = rng.normal(size=n) * active
        state = rng.normal(size=self.nstate)
        state[:n] *= active
        memory = {key: np.zeros_like(self.model.velocity) for key in ("px", "pxx", "pz", "pzz")}
        if ids.size:
            memory["pz"].ravel()[ids] = state[n:n + len(ids)]
            memory["pzz"].ravel()[ids] = state[n + len(ids):]
        source = np.zeros_like(self.model.velocity)
        it = min(650, self.grid.nt - 1)
        source[self.shot.iz, self.shot.ix] = (
            self.model.velocity[self.shot.iz, self.shot.ix]**2
            * self.shot.scale * self.shot.wavelet[it])
        ref_p, ref_mem, _, _ = topography_forward_step(
            previous.reshape(self.model.velocity.shape), state[:n].reshape(self.model.velocity.shape),
            memory, self.grid, self.model, self.model.gx - 2 * rx, self.model.gz - 2 * rz,
            self.geometry, source)
        reference = np.concatenate([ref_p.ravel(), ref_mem["pz"].ravel()[ids], ref_mem["pzz"].ravel()[ids]])
        fast = self.step(self.matrix(rx, rz), previous, state, it)
        error = float(np.linalg.norm(fast - reference) / np.linalg.norm(reference))
        assert error < 1.e-12, error
        return error

    def forward(self, matrix, nt=None, checkpoints=False):
        nt = self.grid.nt if nt is None else nt
        state = np.zeros(self.nstate)
        previous = np.zeros(self.nspace)
        data = np.empty((nt, len(self.receivers)))
        saved = []
        for it in range(nt):
            if checkpoints and it % self.block_size == 0:
                saved.append((it, previous.copy(), state.copy()))
            data[it] = state[self.receivers]
            new = self.step(matrix, previous, state, it)
            previous, state = state[:self.nspace], new
            if it % 500 == 0 and (not np.isfinite(state).all() or np.max(abs(state[:self.nspace])) > 1.e10):
                raise FloatingPointError("Unbounded trial wavefield")
        if not np.isfinite(data).all() or not np.isfinite(state).all() or np.max(abs(state[:self.nspace])) > 1.e10:
            raise FloatingPointError("Nonfinite or unbounded final trial wavefield")
        return data, saved

    def evaluate(self, rx, rz, observed, loss_scale=1., nt=None):
        matrix = self.matrix(rx, rz)
        data, checkpoints = self.forward(matrix, nt, checkpoints=True)
        nt = len(data)
        raw_residual = (data - observed[:nt]) * self.problem.active_mask_for_shot(self.shot)[None, :]
        objective = self.problem.objective
        # W multiplies residuals in the norm; W.T W is required in the adjoint.
        residual = objective.adjoint_residual(raw_residual, loss_scale)
        loss = objective.loss(raw_residual, self.grid.dt, loss_scale)
        transpose = matrix.T.tocsr()
        adj_state = np.zeros(self.nstate)
        adj_previous = np.zeros(self.nspace)
        grad_x = np.zeros(self.nspace)
        grad_z = np.zeros(self.nspace)
        # Blocks are replayed from complete pressure + CPML states in float64.
        # Only this short pressure block is retained, not the full time history.
        for start, previous, state in reversed(checkpoints):
            stop = min(start + self.block_size, nt)
            pressure = np.empty((stop - start, self.nspace), dtype=np.float64)
            for it in range(start, stop):
                pressure[it - start] = state[:self.nspace]
                new = self.step(matrix, previous, state, it)
                previous, state = state[:self.nspace], new
            for it in range(stop - 1, start - 1, -1):
                q = -2 * self.c * adj_state[:self.nspace]
                grad_x += q * (self.dx @ pressure[it - start])
                grad_z += q * (self.dz @ pressure[it - start])
                old_adjoint = transpose @ adj_state
                old_adjoint[:self.nspace] += adj_previous
                np.add.at(old_adjoint, self.receivers, self.grid.dt * residual[it])
                adj_previous = self.previous_coefficient * adj_state[:self.nspace]
                adj_state = old_adjoint
        return float(loss), (grad_x, grad_z), data
