# T-IGX-227-A: provenance on segmentation and OCR tool results (FC-3 closure gap)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

Independent closure review of `governance/tickets/T-IGX-043-C.md` (Part D, DP-28, Q-FC3-04 option 1,
plan section 3.4 row "Tool output"): `VisionSegmentOutput` and `VisionOcrRegionsOutput` did not carry
`provenance`, so a stub segmentation or OCR result was indistinguishable at the tool boundary.

- Both outputs carry a typed `provenance`, copied from the inference result.
- `provenance` is required on all three vision tool outputs (detect, segment, OCR): an output built
  without it is refused instead of claiming `engine`.

## Lifecycle state

quality_gate

## Write set

- `governance/tickets/T-IGX-227-A.md`
- `intergrax/tools/providers/vision/contracts.py`
- `intergrax/tools/providers/vision/service.py`
- `tests/unit/model_inference/test_fc3_vision_fail_closed.py`

## Sibling check

- `vision.detect` already propagated provenance; its output default is removed here.
- Modality executors and `ModalityJobResult` pass the typed results through unchanged.

## Residuals (decided in the FC-3 plan, not changed here)

- The three inference result contracts keep the `engine` default (plan section 3.4, Q-FC3-04).
- The OpenCV OCR placeholder text stays (Q-FC3-06 option 2).

## Review

Pending.

Review: PASS @ c5f01d3de7546be3de61027edfbfcdfda5aad8e5
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
