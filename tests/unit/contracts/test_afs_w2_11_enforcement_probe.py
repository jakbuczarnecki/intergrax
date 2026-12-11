"""AFS-W2-11 enforcement probe. Deliberately failing smoke test. DO NOT MERGE."""


def test_afs_w2_11_seeded_defect() -> None:
    raise AssertionError("AFS-W2-11 seeded defect: this probe must be blocked")
