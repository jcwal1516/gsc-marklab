/// Preserve the concrete request type and field order used to identify the worker input.
macro_rules! refit_request {
    (
        request: $request:ident,
        source: $source:ty,
        format: $format:expr,
        invalid: $invalid:literal $(,)?
    ) => {
        #[derive(Clone, Debug, serde::Serialize)]
        pub struct $request {
            pub format: &'static str,
            pub version: u32,
            pub backend: $crate::BackendContract,
            pub jax_version: &'static str,
            pub source_request_sha256: String,
            pub source_request: $source,
        }

        impl $request {
            pub fn new(
                source_request: $source,
                environment_lock_sha256: String,
                worker_sha256: String,
            ) -> Result<Self, $crate::BayesError> {
                let (backend, source_request_sha256) = $crate::model::numpyro_refit(
                    $invalid,
                    environment_lock_sha256,
                    worker_sha256,
                    &source_request,
                )?;
                Ok(Self {
                    format: $format,
                    version: 1,
                    backend,
                    jax_version: $crate::backend_versions::JAX_VERSION,
                    source_request_sha256,
                    source_request,
                })
            }
        }
    };
}

pub(crate) use refit_request;

/// `worker_only` fields are validated but omitted from both backend summaries.
macro_rules! refit_payload {
    (
        new_reply: $reply:ident,
        request: $request:ident,
        fit: $fit:ident,
        format: $format:expr,
        mismatch: $mismatch:literal,
        summary: $summary:ident { $($field:ident: $ty:ty,)+ }
        $(worker_only: { $($extra:ident: $extra_ty:ty,)+ })?
    ) => {
        #[derive(Debug, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $reply {
            format: String,
            version: u32,
            backend: $crate::WorkerBackend,
            jax_version: String,
            request_sha256: String,
            source_request_sha256: String,
            fit_state: $crate::FitState,
            sampling: $crate::SamplingSummary,
            $($field: $ty,)+
            $($($extra: $extra_ty,)+)?
        }

        refit_payload! {
            reply: $reply,
            request: $request,
            fit: $fit,
            format: $format,
            mismatch: $mismatch,
            summary: $summary { $($field: $ty,)+ }
            $(worker_only: [$($extra),+],)?
        }

        impl $crate::cross_check::BackendFit for $fit {
            type Summary = $summary;

            fn fit_state(&self) -> $crate::FitState {
                self.fit_state
            }

            fn into_summary(self) -> $summary {
                $summary::from_fit(self)
            }
        }
    };
    (
        reply: $reply:ident,
        request: $request:ident,
        fit: $fit:ident,
        format: $format:expr,
        mismatch: $mismatch:literal,
        summary: $summary:ident { $($field:ident: $ty:ty,)+ }
        $(worker_only: [$($extra:ident),+],)?
    ) => {
        impl $reply {
            pub fn into_validated_payload(
                self,
                request: &$request,
                request_sha256: &str,
            ) -> Result<$fit, $crate::BayesError> {
                if self.format != $format
                    || self.version != 1
                    || self.jax_version != $crate::backend_versions::JAX_VERSION
                    || self.source_request_sha256 != request.source_request_sha256
                {
                    return Err($crate::BayesError::WorkerContract($mismatch.into()));
                }
                let payload = $fit {
                    format: self.format,
                    version: self.version,
                    backend: self.backend,
                    request_sha256: self.request_sha256,
                    fit_state: self.fit_state,
                    sampling: self.sampling,
                    $($field: self.$field,)+
                    $($($extra: self.$extra,)+)?
                };
                payload.validate_for_backend(
                    &request.source_request,
                    request_sha256,
                    $format,
                    &request.backend,
                )?;
                Ok(payload)
            }
        }

        #[derive(Debug, serde::Serialize)]
        pub struct $summary {
            pub backend: $crate::WorkerBackend,
            pub request_sha256: String,
            pub fit_state: $crate::FitState,
            pub sampling: $crate::SamplingSummary,
            $(pub $field: $ty,)+
        }

        impl $summary {
            fn from_fit(fit: $fit) -> Self {
                Self {
                    backend: fit.backend,
                    request_sha256: fit.request_sha256,
                    fit_state: fit.fit_state,
                    sampling: fit.sampling,
                    $($field: fit.$field,)+
                }
            }
        }
    };
}

pub(crate) use refit_payload;
