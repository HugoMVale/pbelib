//! The equations as operators of `diffsol`, with their own Jacobian matrix.

use diffsol::matrix::MatrixCommon;
use diffsol::matrix::sparsity::MatrixSparsity;
use diffsol::op::ParameterisedOp;
use diffsol::op::unit::UnitCallable;
use diffsol::{
    ConstantOp, DiffsolError, FaerSparseMat, LinearSolver, Matrix, NalgebraLU, NalgebraMat,
    NonLinearOp, NonLinearOpJacobian, OdeEquations, OdeEquationsRef, Op, Vector,
};

use super::bordered::Bordered;
use super::{Equation, Guard};
use crate::sparse::SparseMatrix;

/// Jacobian matrix of the state, in the form that is suitable for an equation.
pub(crate) trait StateMatrix {
    /// The same matrix for the solver.
    type Matrix: Matrix<T = f64>;
    type LinearSolver: LinearSolver<Self::Matrix>;

    /// Set all elements to 0.
    fn reset(&mut self);

    fn add(&mut self, row: usize, column: usize, value: f64);

    /// Positions of the elements, or None if the matrix is dense.
    fn sparsity(&self) -> Result<Option<<Self::Matrix as Matrix>::Sparsity>, DiffsolError>;

    /// Write all elements, multiplied by a factor.
    fn write(&self, factor: f64, out: &mut Self::Matrix);

    /// Linear solver for a state where the last `border` variables are not those of the cells.
    fn linear_solver(border: usize) -> Self::LinearSolver;
}

/// Dense matrix, stored by rows.
pub(crate) struct DenseMatrix {
    pub(super) size: usize,
    pub(super) values: Vec<f64>,
}

impl StateMatrix for DenseMatrix {
    type Matrix = NalgebraMat<f64>;
    type LinearSolver = NalgebraLU<f64>;

    fn reset(&mut self) {
        self.values.fill(0.0);
    }

    fn add(&mut self, row: usize, column: usize, value: f64) {
        self.values[row * self.size + column] += value;
    }

    fn sparsity(&self) -> Result<Option<<Self::Matrix as Matrix>::Sparsity>, DiffsolError> {
        Ok(None)
    }

    fn write(&self, factor: f64, out: &mut Self::Matrix) {
        // By columns
        for (j, column) in (out.inner_mut().as_mut_slice())
            .chunks_mut(self.size)
            .enumerate()
        {
            let values = self.values[j..].iter().step_by(self.size);
            for (out, value) in column.iter_mut().zip(values) {
                *out = factor * value;
            }
        }
    }

    fn linear_solver(_border: usize) -> Self::LinearSolver {
        NalgebraLU::default()
    }
}

impl StateMatrix for SparseMatrix {
    type Matrix = FaerSparseMat<f64>;
    type LinearSolver = Bordered;

    fn reset(&mut self) {
        self.reset();
    }

    fn add(&mut self, row: usize, column: usize, value: f64) {
        self.add(row, column, value);
    }

    fn sparsity(&self) -> Result<Option<<Self::Matrix as Matrix>::Sparsity>, DiffsolError> {
        let columns = self.starts().windows(2).enumerate();
        let positions = columns.flat_map(|(j, column)| {
            let rows = &self.rows()[column[0]..column[1]];
            rows.iter().map(move |i| (*i, j))
        });
        let n = self.size();
        let sparsity = MatrixSparsity::<Self::Matrix>::try_from_indices(n, n, positions.collect())?;
        Ok(Some(sparsity))
    }

    fn write(&self, factor: f64, out: &mut Self::Matrix) {
        // Both are stored by columns, with increasing rows
        for matrix in out.inner_mut() {
            for (out, value) in matrix.val_mut().iter_mut().zip(self.values()) {
                *out = factor * value;
            }
        }
    }

    fn linear_solver(border: usize) -> Bordered {
        Bordered::new(border)
    }
}

/// Matrix of the solver for an equation.
pub(super) type MatrixOf<E> = <<E as Equation>::Matrix as StateMatrix>::Matrix;
type VectorOf<E> = <MatrixOf<E> as MatrixCommon>::V;
type ContextOf<E> = <MatrixOf<E> as MatrixCommon>::C;

/// The equations of a [`System`](super::System).
pub(super) struct Equations<'g, 'a, E: Equation> {
    guard: &'g Guard<'a, E>,
    state: &'g [f64],
    sparsity: Option<<MatrixOf<E> as Matrix>::Sparsity>,
    context: ContextOf<E>,
}

impl<'g, 'a, E: Equation> Equations<'g, 'a, E> {
    /// Define the problem for an initial state. The structure of the Jacobian is only needed for implicit
    /// methods.
    pub(super) fn new(
        guard: &'g Guard<'a, E>,
        state: &'g [f64],
        sparsity: Option<<MatrixOf<E> as Matrix>::Sparsity>,
    ) -> Self {
        Self {
            guard,
            state,
            sparsity,
            context: ContextOf::<E>::default(),
        }
    }
}

impl<E: Equation> Op for Equations<'_, '_, E> {
    type T = f64;
    type V = VectorOf<E>;
    type M = MatrixOf<E>;
    type C = ContextOf<E>;

    fn context(&self) -> &Self::C {
        &self.context
    }

    fn nstates(&self) -> usize {
        self.state.len()
    }

    fn nout(&self) -> usize {
        self.state.len()
    }

    fn nparams(&self) -> usize {
        0
    }
}

/// Initial state.
impl<E: Equation> ConstantOp for Equations<'_, '_, E> {
    fn call_inplace(&self, _t: f64, y: &mut Self::V) {
        y.for_each_batch_host([], |y, [], _| y.copy_from_slice(self.state));
    }
}

/// Right-hand side.
impl<E: Equation> NonLinearOp for Equations<'_, '_, E> {
    fn call_inplace(&self, x: &Self::V, s: f64, y: &mut Self::V) {
        y.for_each_batch_host([x], |y, [x], _| {
            self.guard.call(y, |system, y| system.rhs(s, x, y));
        });
    }
}

impl<E: Equation> NonLinearOpJacobian for Equations<'_, '_, E> {
    fn jac_mul_inplace(&self, x: &Self::V, s: f64, v: &Self::V, y: &mut Self::V) {
        let mut matrix = Self::M::new_from_sparsity(
            self.nout(),
            self.nstates(),
            self.sparsity.clone(),
            self.context.clone(),
        );
        self.jacobian_inplace(x, s, &mut matrix);
        matrix.gemv(1.0, v, 0.0, y);
    }

    fn jacobian_sparsity(&self) -> Option<<Self::M as Matrix>::Sparsity> {
        self.sparsity.clone()
    }

    fn jacobian_inplace(&self, x: &Self::V, s: f64, y: &mut Self::M) {
        self.guard.write_jacobian(s, &x.clone_as_vec(), y);
    }
}

/// Condition to stop the integration.
pub(super) struct Stop<'b, 'g, 'a, E: Equation>(&'b Equations<'g, 'a, E>);

impl<E: Equation> Op for Stop<'_, '_, '_, E> {
    type T = f64;
    type V = VectorOf<E>;
    type M = MatrixOf<E>;
    type C = ContextOf<E>;

    fn context(&self) -> &Self::C {
        self.0.context()
    }

    fn nstates(&self) -> usize {
        self.0.nstates()
    }

    fn nout(&self) -> usize {
        1
    }

    fn nparams(&self) -> usize {
        0
    }
}

impl<E: Equation> NonLinearOp for Stop<'_, '_, '_, E> {
    fn call_inplace(&self, x: &Self::V, s: f64, y: &mut Self::V) {
        y.for_each_batch_host([x], |y, [x], _| {
            self.0.guard.call(y, |system, y| {
                y[0] = system.stop(s, x)?;
                Ok(())
            });
        });
    }
}

/// Part of a problem that is not used.
type Unused<'b, E> = ParameterisedOp<'b, UnitCallable<MatrixOf<E>>>;

impl<'b, 'g, 'a, E: Equation> OdeEquationsRef<'b> for Equations<'g, 'a, E> {
    type Mass = Unused<'b, E>;
    type Rhs = &'b Self;
    type Root = Stop<'b, 'g, 'a, E>;
    type Init = &'b Self;
    type Out = Unused<'b, E>;
    type Reset = Unused<'b, E>;
}

impl<'g, 'a, E: Equation> OdeEquations for Equations<'g, 'a, E> {
    fn rhs(&self) -> &Self {
        self
    }

    fn mass(&self) -> Option<Unused<'_, E>> {
        None
    }

    fn root(&self) -> Option<Stop<'_, 'g, 'a, E>> {
        Some(Stop(self))
    }

    fn init(&self) -> &Self {
        self
    }

    fn set_params(&mut self, _: &Self::V) {}

    fn get_params(&self, _: &mut Self::V) {}
}
