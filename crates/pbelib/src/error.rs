//! Errors of the library.

use std::fmt;

/// Result of the functions of this library.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Error of a function of this library.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The value of an argument is not valid.
    InvalidArgument {
        /// Name of the argument.
        name: &'static str,
        /// What is wrong, or which values are valid.
        reason: String,
    },
    /// The length of an array is not the expected one.
    LengthMismatch {
        /// Name of the array.
        name: &'static str,
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// A value is infinite or NaN.
    NotFinite {
        /// Name of the array or function with that value.
        name: &'static str,
        /// Position of the first of these values.
        index: usize,
    },
    /// The integration in time failed.
    Integration {
        /// Time that was reached.
        t: f64,
        /// What happened.
        reason: String,
    },
    /// A function supplied by the user failed.
    Function(Box<dyn std::error::Error + Send + Sync>),
}

impl Error {
    pub(crate) fn invalid(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidArgument {
            name,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument { name, reason } => write!(f, "invalid `{name}`: {reason}"),
            Self::LengthMismatch {
                name,
                expected,
                actual,
            } => write!(f, "`{name}` has length {actual}, expected {expected}"),
            Self::NotFinite { name, index } => {
                write!(f, "`{name}` is not finite at index {index}")
            }
            Self::Integration { t, reason } => {
                write!(f, "the integration failed at t = {t:?}: {reason}")
            }
            Self::Function(source) => write!(f, "a function of the user failed: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Function(source) => Some(source.as_ref()),
            _ => None,
        }
    }
}

/// Check that all values are finite.
pub(crate) fn check_finite(name: &'static str, values: &[f64]) -> Result<()> {
    match values.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(Error::NotFinite { name, index }),
        None => Ok(()),
    }
}

/// Check the length of an array.
pub(crate) fn check_len(name: &'static str, values: &[f64], expected: usize) -> Result<()> {
    if values.len() == expected {
        Ok(())
    } else {
        Err(Error::LengthMismatch {
            name,
            expected,
            actual: values.len(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error as _;

    #[test]
    fn messages() {
        let cases = [
            (Error::invalid("n", "n >= 1"), "invalid `n`: n >= 1"),
            (
                check_len("u", &[1.0], 2).unwrap_err(),
                "`u` has length 1, expected 2",
            ),
            (
                check_finite("u", &[1.0, f64::NAN]).unwrap_err(),
                "`u` is not finite at index 1",
            ),
            (
                Error::Integration {
                    t: 1.5,
                    reason: "boom".into(),
                },
                "the integration failed at t = 1.5: boom",
            ),
            (
                Error::Integration {
                    t: 1.5e-11,
                    reason: "boom".into(),
                },
                "the integration failed at t = 1.5e-11: boom",
            ),
            (
                Error::Function("boom".into()),
                "a function of the user failed: boom",
            ),
        ];
        for (error, message) in cases {
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn source_is_the_error_of_the_user() {
        let error = Error::Function("boom".into());
        assert_eq!(error.source().unwrap().to_string(), "boom");
        assert!(Error::invalid("n", "").source().is_none());
    }
}
