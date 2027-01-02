//! Sparse matrices for the derivatives with two internal coordinates.

use crate::error::{Error, Result};

/// Square sparse matrix in compressed columns (CSC).
///
/// The values of the column `j` are in the range `starts()[j]..starts()[j + 1]` of [`values`](Self::values),
/// and their rows in the same range of [`rows`](Self::rows), in increasing order. Most libraries for sparse
/// matrices can use these three arrays directly. Some values can be 0.
///
/// # Examples
///
/// ```
/// use pbelib::terms::{Breakage2, Daughters, Daughters2};
/// use pbelib::{Grid1, Grid2, Pbe2};
///
/// let axis = Grid1::linear(0.0, 1.0, 10)?;
/// let mut pbe = Pbe2::builder(Grid2::new(axis.clone(), axis))
///     .breakage(Breakage2::new(
///         |x1, x2, _t, _y| x1 + x2,
///         Daughters2::same_composition(Daughters::uniform()),
///     ))
///     .build()?;
/// let jacobian = pbe.jacobian(0.0, &[1.0; 100], &[])?;
/// assert_eq!(jacobian.size(), 100);
///
/// // Product with a vector
/// let (v, mut product) = ([1.0; 100], [0.0; 100]);
/// for (j, v) in v.iter().enumerate() {
///     let column = jacobian.starts()[j]..jacobian.starts()[j + 1];
///     for (i, value) in jacobian.rows()[column.clone()].iter().zip(&jacobian.values()[column]) {
///         product[*i] += value * v;
///     }
/// }
/// # Ok::<(), pbelib::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct SparseMatrix {
    starts: Vec<usize>,
    rows: Vec<usize>,
    values: Vec<f64>,
}

impl SparseMatrix {
    /// Number of rows and of columns.
    #[must_use]
    pub fn size(&self) -> usize {
        self.starts.len() - 1
    }

    /// Start of each column in the other arrays, and the number of values. It has one more element than
    /// there are columns.
    #[must_use]
    pub fn starts(&self) -> &[usize] {
        &self.starts
    }

    /// Row of each value.
    #[must_use]
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// Values, one column after the other.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Add to an element. Nothing happens if the element is not stored.
    pub(crate) fn add(&mut self, row: usize, column: usize, value: f64) {
        let (start, end) = (self.starts[column], self.starts[column + 1]);
        let position = if end - start == self.size() {
            Ok(row)
        } else {
            self.rows[start..end].binary_search(&row)
        };
        if let Ok(position) = position {
            self.values[start + position] += value;
        }
    }

    #[cfg(feature = "solver")]
    pub(crate) fn reset(&mut self) {
        self.values.fill(0.0);
    }
}

/// Positions of the elements of a square matrix.
pub(crate) struct Pattern {
    size: usize,
    /// One bit for each element, by columns, where each column begins with a new word.
    bits: Vec<u64>,
}

impl Pattern {
    /// Create a pattern that has only the diagonal.
    pub(crate) fn new(size: usize) -> Result<Self> {
        let mut pattern = Self {
            size,
            bits: zeros(size.saturating_mul(size.div_ceil(64)))?,
        };
        for i in 0..size {
            pattern.insert(i, i);
        }
        Ok(pattern)
    }

    pub(crate) fn insert(&mut self, row: usize, column: usize) {
        self.bits[column * self.size.div_ceil(64) + row / 64] |= 1 << (row % 64);
    }

    /// Matrix of zeros with these positions.
    pub(crate) fn matrix(&self) -> Result<SparseMatrix> {
        let count = self
            .bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum();
        let (mut starts, mut rows) = (vec![0], Vec::new());
        rows.try_reserve_exact(count).map_err(|_| no_memory())?;
        for column in self.bits.chunks(self.size.div_ceil(64)) {
            for (k, mut word) in column.iter().copied().enumerate() {
                while word != 0 {
                    rows.push(64 * k + word.trailing_zeros() as usize);
                    word &= word - 1;
                }
            }
            starts.push(rows.len());
        }
        Ok(SparseMatrix {
            starts,
            rows,
            values: zeros(count)?,
        })
    }
}

fn zeros<T: Clone + Default>(n: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| no_memory())?;
    values.resize(n, T::default());
    Ok(values)
}

fn no_memory() -> Error {
    Error::invalid("grid", "not enough memory for the Jacobian matrix")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_and_values() {
        // More than one word for each column
        let n = 130;
        let mut pattern = Pattern::new(n).unwrap();
        for (i, j) in [(129, 0), (3, 2), (3, 2), (64, 2), (63, 2), (0, 129)] {
            pattern.insert(i, j);
        }
        for i in 0..n {
            pattern.insert(i, 5);
        }
        let mut matrix = pattern.matrix().unwrap();
        assert_eq!(matrix.size(), n);
        assert_eq!(matrix.values().len(), n + 5 + n - 1);
        let rows = |j: usize| &matrix.rows()[matrix.starts()[j]..matrix.starts()[j + 1]];
        assert_eq!(rows(0), [0, 129]);
        assert_eq!(rows(1), [1]);
        assert_eq!(rows(2), [2, 3, 63, 64]);
        assert_eq!(rows(5), (0..n).collect::<Vec<_>>());
        assert_eq!(rows(129), [0, 129]);

        matrix.add(63, 2, 1.0);
        matrix.add(63, 2, 2.0);
        matrix.add(100, 5, 4.0);
        // Not stored
        matrix.add(62, 2, 8.0);
        assert_eq!(matrix.values()[matrix.starts()[2] + 2], 3.0);
        assert_eq!(matrix.values()[matrix.starts()[5] + 100], 4.0);
        assert_eq!(matrix.values().iter().sum::<f64>(), 7.0);
    }

    #[test]
    fn too_large() {
        assert!(Pattern::new(usize::MAX / 2).is_err());
    }
}
