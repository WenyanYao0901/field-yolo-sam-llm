# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Changed

- The default detector and training initialization changed from YOLOv8s to
  YOLO26s; Ultralytics is now constrained to the YOLO26-capable 8.4 series.
- Batch directory inference now uses one streaming YOLO predictor invocation,
  reducing repeated predictor setup while keeping memory bounded.
- LLM configuration is validated before credential lookup or network access.
- LLM endpoints accept API roots, `/v1` roots, or complete chat-completions
  URLs, and malformed non-JSON responses now produce stable diagnostic errors.

### Tests

- Added regression coverage for streaming batch order/count, complete endpoint
  URLs, invalid LLM options, and non-JSON provider responses.

## [0.1.0] - 2026-09-23

### Added

- Formal Apache-2.0 licensing, attribution, citation, and publication status.
- Hash-based train/validation/test leakage checker with unit tests.
- Reproducible synthetic inference smoke-test artifact.
- Security guidance for credential handling and incident response.

### Changed

- Clarified the research prototype's scope, authorship, contact route, and
  limitations.
- Preserved nested input paths in outputs to prevent filename collisions.
- Hardened inference parameter validation, SAM device handling, and LLM API
  endpoint construction.

### Removed

- Duplicated training/validation image and generated dataset caches.
- Placeholder result figures that could be mistaken for measured results.
- The leaked credential from all reachable Git history. The credential must
  still be revoked at its issuing provider.
