//! Linear solver for sparse matrices with a few dense rows and columns at the end.

use std::cell::RefCell;

use diffsol::matrix::MatrixCommon;
use diffsol::{FaerContext, FaerSparseMat, FaerVec, LaError, LaLinearOp, Matrix, Vector};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::reborrow::Reborrow;
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::lu::{
    LuRef, LuSymbolicParams, NumericLu, SymbolicLu, factorize_symbolic_lu,
};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Conj, MatMut, Par};

/// Solver for the equations
///
/// ```text
/// A x + B y = f
/// C x + D y = g
/// ```
///
/// where `y` are the last variables, for which `B` and `C` can be dense. Only the sparse block `A` is factorized.
/// Its factors would have many more elements if they had to include the dense rows and columns. The other
/// variables are the solution of `(D - C A^-1 B) y = g - C A^-1 f`, where the matrix is the Schur complement
/// of `A`.
///
/// The solver of `diffsol` for sparse matrices panics if the matrix is singular or not finite. Here, the
/// solution is an error, for which the method tries a smaller step.
#[derive(Default)]
pub(crate) struct Bordered {
    /// Number of variables `y`.
    border: usize,
    /// None if the structure could not be analyzed.
    blocks: Option<Blocks>,
}

struct Blocks {
    /// Number of variables `x`.
    n: usize,
    /// All blocks together.
    matrix: FaerSparseMat<f64>,
    a: SparseColMat<usize, f64>,
    symbolic: SymbolicLu<usize>,
    numeric: NumericLu<usize, f64>,
    factorization_memory: MemBuffer,
    solution_memory: RefCell<MemBuffer>,
    /// The columns of `A^-1 B`, without elements if they are 0.
    coupling: Vec<Vec<f64>>,
    /// Factors of the Schur complement, or None if the matrix could not be factorized.
    schur: Option<SmallLu>,
}

impl Bordered {
    pub(super) fn new(border: usize) -> Self {
        Self {
            border,
            blocks: None,
        }
    }
}

fn failure(reason: &str) -> LaError {
    LaError::Other(reason.into())
}

impl diffsol_la::LinearSolver<FaerSparseMat<f64>> for Bordered {
    fn set_sparsity<C>(&mut self, op: &C)
    where
        C: LaLinearOp<T = f64, V = FaerVec<f64>, M = FaerSparseMat<f64>, C = FaerContext>,
    {
        let size = op.nrows();
        let matrix =
            FaerSparseMat::new_from_sparsity(size, op.ncols(), op.sparsity(), *op.context());
        self.blocks = Blocks::new(matrix, size.saturating_sub(self.border));
    }

    fn set_linearisation<C>(&mut self, op: &C)
    where
        C: LaLinearOp<T = f64, V = FaerVec<f64>, M = FaerSparseMat<f64>, C = FaerContext>,
    {
        if let Some(blocks) = &mut self.blocks {
            op.matrix_inplace(&mut blocks.matrix);
            blocks.schur = blocks.factorize();
        }
    }

    fn solve_in_place(&self, b: &mut FaerVec<f64>) -> Result<(), LaError> {
        let blocks = self.blocks.as_ref();
        let (blocks, schur) = blocks
            .and_then(|blocks| Some((blocks, blocks.schur.as_ref()?)))
            .ok_or_else(|| failure("the matrix cannot be factorized"))?;
        let mut values = b.clone_as_vec();
        blocks.solve(schur, &mut values);
        *b = FaerVec::from_vec(values, *b.context());
        Ok(())
    }

    fn solve_transpose_in_place(&self, _: &mut FaerVec<f64>) -> Result<(), LaError> {
        // Only needed for derivatives with respect to parameters
        Err(failure("the transposed problem is not supported"))
    }
}

impl Blocks {
    fn new(matrix: FaerSparseMat<f64>, n: usize) -> Option<Self> {
        let all = matrix.inner().first()?;
        let (starts, rows) = (all.col_ptr(), all.row_idx());
        let (mut a_starts, mut a_rows) = (vec![0], Vec::new());
        for column in starts.windows(2).take(n) {
            let column = &rows[column[0]..column[1]];
            a_rows.extend(&column[..column.partition_point(|row| *row < n)]);
            a_starts.push(a_rows.len());
        }
        let values = vec![0.0; a_rows.len()];
        let a = SymbolicSparseColMat::new_checked(n, n, a_starts, None, a_rows);
        // The automatic choice is up to 5 times slower for growth and breakage on logarithmic grids
        let parameters = LuSymbolicParams {
            supernodal_flop_ratio_threshold: SupernodalThreshold::FORCE_SUPERNODAL,
            ..LuSymbolicParams::default()
        };
        let symbolic = factorize_symbolic_lu(a.rb(), parameters).ok()?;
        let factorization =
            symbolic.factorize_numeric_lu_scratch::<f64>(Par::Seq, faer::prelude::default());
        let solution = symbolic.solve_in_place_scratch::<f64>(1, Par::Seq);
        Some(Self {
            n,
            a: SparseColMat::new(a, values),
            symbolic,
            numeric: NumericLu::new(),
            factorization_memory: MemBuffer::try_new(factorization).ok()?,
            solution_memory: RefCell::new(MemBuffer::try_new(solution).ok()?),
            coupling: Vec::new(),
            schur: None,
            matrix,
        })
    }

    /// Factorize the block `A`, and return the factors of its Schur complement.
    fn factorize(&mut self) -> Option<SmallLu> {
        let n = self.n;
        let all = self.matrix.inner().first()?;
        let (starts, rows, values) = (all.col_ptr(), all.row_idx(), all.val());
        // After an error in a function of the user, all values are NaN
        if !values.iter().all(|value| value.is_finite()) {
            return None;
        }
        let size = starts.len() - 1;
        let border = size - n;
        let mut schur = vec![0.0; border * border];
        let mut columns = vec![Vec::new(); border];
        let mut a = self.a.val_mut().iter_mut();
        for j in 0..size {
            let column = starts[j]..starts[j + 1];
            let inside = rows[column.clone()].partition_point(|row| *row < n);
            let (upper, lower) = values[column.clone()].split_at(inside);
            if j < n {
                // In this order, because `zip` takes one more element of its first iterator
                for (value, a) in upper.iter().zip(a.by_ref()) {
                    *a = *value;
                }
                continue;
            }
            if upper.iter().any(|value| *value != 0.0) {
                let dense = &mut columns[j - n];
                dense.resize(n, 0.0);
                for (row, value) in rows[column.clone()].iter().zip(upper) {
                    dense[*row] = *value;
                }
            }
            for (row, value) in rows[column].iter().skip(inside).zip(lower) {
                schur[(row - n) * border + j - n] = *value;
            }
        }

        self.symbolic
            .factorize_numeric_lu(
                &mut self.numeric,
                self.a.rb(),
                Par::Seq,
                MemStack::new(&mut self.factorization_memory),
                faer::prelude::default(),
            )
            .ok()?;
        for (k, column) in columns.iter_mut().enumerate() {
            if !column.is_empty() {
                self.solve_block(column);
                self.subtract_rows(column, |row, value| schur[row * border + k] -= value);
            }
        }
        self.coupling = columns;
        SmallLu::new(schur, border)
    }

    /// Solve `A x = f`, where `x` replaces `f`.
    fn solve_block(&self, f: &mut [f64]) {
        LuRef::new_unchecked(&self.symbolic, &self.numeric).solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(f, self.n, 1),
            Par::Seq,
            MemStack::new(&mut self.solution_memory.borrow_mut()),
        );
    }

    /// Give the elements of `C x`, in parts, to `subtract(row, value)`.
    fn subtract_rows(&self, x: &[f64], mut subtract: impl FnMut(usize, f64)) {
        for all in self.matrix.inner() {
            let (starts, rows, values) = (all.col_ptr(), all.row_idx(), all.val());
            for (x, column) in x.iter().zip(starts.windows(2)) {
                // The last rows of each column
                for k in (column[0]..column[1]).rev() {
                    if rows[k] < self.n {
                        break;
                    }
                    subtract(rows[k] - self.n, values[k] * x);
                }
            }
        }
    }

    /// Solve all equations, where the solution replaces the right-hand side.
    fn solve(&self, schur: &SmallLu, values: &mut [f64]) {
        let (x, y) = values.split_at_mut(self.n);
        self.solve_block(x);
        self.subtract_rows(x, |row, value| y[row] -= value);
        schur.solve(y);
        for (column, y) in self.coupling.iter().zip(y) {
            for (x, coupling) in x.iter_mut().zip(column) {
                *x -= coupling * *y;
            }
        }
    }
}

/// LU factorization of a small dense matrix, with partial pivoting.
struct SmallLu {
    n: usize,
    /// Both factors, by rows.
    factors: Vec<f64>,
    /// Row that was exchanged with each row, in order.
    exchanged: Vec<usize>,
}

impl SmallLu {
    /// Factorize a matrix that is stored by rows, or return None if it is singular.
    fn new(mut a: Vec<f64>, n: usize) -> Option<Self> {
        // The variables have different units, so the sizes of the rows cannot be compared directly
        for row in a.chunks(n.max(1)) {
            if row.iter().all(|value| *value == 0.0) {
                return None;
            }
        }
        let mut sizes: Vec<f64> = (a.chunks(n.max(1)))
            .map(|row| row.iter().fold(0.0, |size, value| value.abs().max(size)))
            .collect();
        let mut exchanged = Vec::with_capacity(n);
        for k in 0..n {
            let size = |i: usize| a[i * n + k].abs() / sizes[i];
            let pivot = (k..n).max_by(|&i, &j| size(i).total_cmp(&size(j)))?;
            if !(a[pivot * n + k].is_normal()) {
                return None;
            }
            if pivot != k {
                (0..n).for_each(|j| a.swap(k * n + j, pivot * n + j));
                sizes.swap(k, pivot);
            }
            exchanged.push(pivot);
            for i in k + 1..n {
                let factor = a[i * n + k] / a[k * n + k];
                a[i * n + k] = factor;
                for j in k + 1..n {
                    a[i * n + j] -= factor * a[k * n + j];
                }
            }
        }
        Some(Self {
            n,
            factors: a,
            exchanged,
        })
    }

    fn solve(&self, b: &mut [f64]) {
        let n = self.n;
        let row = |i: usize| &self.factors[i * n..(i + 1) * n];
        for (k, pivot) in self.exchanged.iter().enumerate() {
            b.swap(k, *pivot);
        }
        for i in 0..n {
            b[i] -= product(&row(i)[..i], &b[..i]);
        }
        for i in (0..n).rev() {
            b[i] = (b[i] - product(&row(i)[i + 1..], &b[i + 1..])) / row(i)[i];
        }
    }
}

fn product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
mod tests {
    use diffsol::matrix::sparsity::MatrixSparsity;
    use diffsol_la::LinearSolver;

    use super::*;

    /// Unit of a variable, for `n` cells.
    fn unit(i: usize, n: usize) -> f64 {
        [1e-6, 1.0, 1e6, 1e12, 1e18, 1e24][if i < n { 1 } else { i - n }]
    }

    /// Matrix given by rows, where only the elements in the pattern exist.
    struct Given {
        size: usize,
        values: Vec<f64>,
        context: FaerContext,
    }

    impl Given {
        /// Banded matrix with dense rows and columns at the end, except for two columns that are 0 outside
        /// the diagonal. The dense part is not small, and has very different units.
        fn new(size: usize, border: usize) -> Self {
            let n = size - border;
            let mut values = vec![0.0; size * size];
            let scale = |i| unit(i, n);
            for i in 0..size {
                for j in 0..size {
                    let coupled = j < n || j < size - 2;
                    let value = if i == j {
                        4.0
                    } else if (i >= n || j >= n) && coupled {
                        3.0 * ((7 * i + 3 * j) as f64).sin() * scale(i) / scale(j)
                    } else if i.abs_diff(j) <= 2 && coupled {
                        -1.0 / (1.0 + i as f64)
                    } else {
                        0.0
                    };
                    values[i * size + j] = value;
                }
            }
            Self {
                size,
                values,
                context: FaerContext::default(),
            }
        }

        fn positions(&self) -> Vec<(usize, usize)> {
            // By columns, as the matrix is stored
            let all = (0..self.size).flat_map(|j| (0..self.size).map(move |i| (i, j)));
            all.filter(|(i, j)| i == j || self.values[i * self.size + j] != 0.0)
                .collect()
        }
    }

    impl LaLinearOp for Given {
        type T = f64;
        type V = FaerVec<f64>;
        type M = FaerSparseMat<f64>;
        type C = FaerContext;

        fn nrows(&self) -> usize {
            self.size
        }

        fn ncols(&self) -> usize {
            self.size
        }

        fn context(&self) -> &FaerContext {
            &self.context
        }

        fn matrix_inplace(&self, y: &mut FaerSparseMat<f64>) {
            let positions = self.positions();
            for (value, (i, j)) in y.inner_mut()[0].val_mut().iter_mut().zip(positions) {
                *value = self.values[i * self.size + j];
            }
        }

        fn sparsity(&self) -> Option<<FaerSparseMat<f64> as Matrix>::Sparsity> {
            let (n, positions) = (self.size, self.positions());
            MatrixSparsity::<FaerSparseMat<f64>>::try_from_indices(n, n, positions).ok()
        }
    }

    fn solver(given: &Given, border: usize) -> Bordered {
        let mut solver = Bordered::new(border);
        solver.set_sparsity(given);
        solver.set_linearisation(given);
        solver
    }

    #[test]
    fn solutions() {
        for (size, border) in [(12, 4), (40, 5), (9, 0), (6, 6), (20, 2)] {
            let given = Given::new(size, border);
            let units: Vec<f64> = (0..size).map(|i| unit(i, size - border)).collect();
            let expected: Vec<f64> = (units.iter().enumerate())
                .map(|(i, unit)| unit * (1.0 + (i as f64).cos()))
                .collect();
            let b = given.values.chunks(size).map(|row| product(row, &expected));
            let mut x = FaerVec::from_vec(b.collect(), given.context);
            solver(&given, border).solve_in_place(&mut x).unwrap();
            for ((x, expected), unit) in x.clone_as_vec().iter().zip(&expected).zip(units) {
                let error = (x - expected).abs() / unit;
                assert!(error < 1e-12, "{size}: {x} != {expected}");
            }
        }
    }

    /// Matrices that cannot be factorized give an error, and the next one can be solved.
    #[test]
    fn errors() {
        let (size, border) = (12, 4);
        let mut given = Given::new(size, border);
        let mut solver = solver(&given, border);
        let mut x = FaerVec::from_vec(vec![1.0; size], given.context);
        // Column 1, with all other rows, and the column of an environment variable
        for (column, value) in [(1, f64::NAN), (1, 0.0), (size - border, 0.0)] {
            let original = given.values.clone();
            let positions = given.positions();
            for i in 0..size {
                given.values[i * size + column] = value;
            }
            // The structure has to stay the same
            let values = positions.iter().map(|(i, j)| given.values[i * size + j]);
            let fixed = Fixed(&given, values.collect());
            solver.set_linearisation(&fixed);
            assert!(solver.solve_in_place(&mut x).is_err(), "{column} {value}");
            given.values = original;
            solver.set_linearisation(&given);
            assert!(solver.solve_in_place(&mut x).is_ok());
        }
        assert!(solver.solve_transpose_in_place(&mut x).is_err());
        assert!(Bordered::new(0).solve_in_place(&mut x).is_err());
    }

    /// Other values for the structure of a matrix.
    struct Fixed<'a>(&'a Given, Vec<f64>);

    impl LaLinearOp for Fixed<'_> {
        type T = f64;
        type V = FaerVec<f64>;
        type M = FaerSparseMat<f64>;
        type C = FaerContext;

        fn nrows(&self) -> usize {
            self.0.size
        }

        fn ncols(&self) -> usize {
            self.0.size
        }

        fn context(&self) -> &FaerContext {
            &self.0.context
        }

        fn matrix_inplace(&self, y: &mut FaerSparseMat<f64>) {
            y.inner_mut()[0].val_mut().copy_from_slice(&self.1);
        }
    }
}
