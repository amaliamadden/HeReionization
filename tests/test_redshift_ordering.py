import numpy as np
import pytest

from core.redshift_ordering import (
    align_redshift_axis,
    assert_redshift_alignment,
    label_redshift_axis,
    redshift_axis_signature,
    redshift_axis_signatures,
    redshift_orientation,
)


def test_orientation_signature_flips_when_coordinate_is_reversed():
    redshifts = np.array([4.1, 3.3, 2.6])
    labelled = label_redshift_axis(np.arange(6).reshape(3, 2), redshifts)

    assert redshift_orientation(labelled.redshift) == +1

    reversed_array = labelled.isel(redshift=slice(None, None, -1))

    assert redshift_orientation(reversed_array.redshift) == -1
    np.testing.assert_array_equal(reversed_array.values, labelled.values[::-1])


def test_singleton_redshift_has_no_intrinsic_orientation():
    assert redshift_orientation([3.2]) == 0


def test_signature_records_and_rechecks_an_exact_ordered_coordinate():
    redshifts = np.array([4.1, 3.3, 2.6])
    values = np.arange(6).reshape(3, 2)

    signature = redshift_axis_signature(values, redshifts, name="example")
    reversed_signature = redshift_axis_signature(
        values[::-1],
        redshifts[::-1],
        name="reversed example",
    )

    assert signature.orientation == +1
    assert signature.convention == "earliest_first"
    assert reversed_signature.orientation == -1
    assert reversed_signature.coordinate_digest != signature.coordinate_digest
    assert signature.assert_matches(values, redshifts)
    with pytest.raises(AssertionError, match="strictly decreasing"):
        signature.assert_matches(values[::-1], redshifts[::-1])


def test_signature_collection_supports_a_nonzero_redshift_axis():
    redshifts = np.array([2.6, 3.3, 4.1])
    signatures = redshift_axis_signatures(
        redshifts,
        axis=1,
        convention="latest_first",
        first=np.zeros((2, 3)),
        second=np.ones((4, 3, 5)),
    )

    assert signatures["first"].orientation == -1
    assert signatures["second"].axis == 1


@pytest.mark.parametrize("redshifts", [[], [3.0, 3.0], [3.0, 2.0, 2.5]])
def test_orientation_rejects_invalid_coordinates(redshifts):
    with pytest.raises(AssertionError):
        redshift_orientation(redshifts)


def test_align_redshift_axis_reorders_rows_by_their_labels():
    source_redshifts = np.array([2.6, 3.3, 4.1])
    target_redshifts = source_redshifts[::-1]
    values = np.stack([np.array([z, z**2]) for z in source_redshifts])

    aligned = align_redshift_axis(values, source_redshifts, target_redshifts)

    np.testing.assert_array_equal(aligned.redshift, target_redshifts)
    np.testing.assert_allclose(
        aligned.values,
        np.stack([np.array([z, z**2]) for z in target_redshifts]),
    )
    assert redshift_orientation(aligned.redshift) == +1


def test_align_redshift_axis_requires_the_exact_same_labels():
    with pytest.raises(AssertionError, match="do not match exactly"):
        align_redshift_axis(
            np.zeros((3, 2)),
            [2.6, 3.3, 4.0],
            [4.1, 3.3, 2.6],
        )


def test_accepts_project_earliest_first_convention():
    redshifts = np.array([4.1, 3.3, 2.6])
    values = np.zeros((3, 5))

    assert assert_redshift_alignment(values, redshifts)
    assert assert_redshift_alignment(values, redshifts, convention="descending")


def test_accepts_latest_first_when_explicitly_requested():
    redshifts = np.array([2.6, 3.3, 4.1])
    values = np.zeros((3, 5))

    assert assert_redshift_alignment(
        values,
        redshifts,
        convention="latest_first",
    )


@pytest.mark.parametrize(
    "redshifts",
    [
        np.array([2.6, 3.3, 4.1]),
        np.array([4.1, 2.6, 3.3]),
        np.array([4.1, 3.3, 3.3]),
    ],
)
def test_rejects_non_descending_project_redshifts(redshifts):
    with pytest.raises(AssertionError, match="strictly decreasing"):
        assert_redshift_alignment(np.zeros((3, 2)), redshifts)


def test_supports_a_redshift_axis_other_than_zero():
    redshifts = np.array([4.1, 3.3, 2.6])
    values = np.zeros((2, 3, 4))

    assert assert_redshift_alignment(values, redshifts, axis=1)


def test_rejects_a_redshift_axis_length_mismatch():
    with pytest.raises(AssertionError, match="length mismatch"):
        assert_redshift_alignment(np.zeros((2, 4)), [4.1, 3.3, 2.6])


def test_reference_callback_proves_rows_match_their_labels():
    redshifts = np.array([4.1, 3.3, 2.6])
    k = np.array([0.1, 0.3, 0.8])

    def singleton_reference(z):
        return z**2 + k

    values = np.stack([singleton_reference(z) for z in redshifts])

    assert assert_redshift_alignment(
        values,
        redshifts,
        reference_at_redshift=singleton_reference,
    )


def test_reference_callback_detects_mislabelled_rows():
    redshifts = np.array([4.1, 3.3, 2.6])
    k = np.array([0.1, 0.3, 0.8])

    def singleton_reference(z):
        return z**2 + k

    correctly_ordered = np.stack([singleton_reference(z) for z in redshifts])
    mislabelled = correctly_ordered[::-1]

    # The labels are descending, so the structural check alone cannot see the
    # mislabelling. The independent reference check must catch it.
    assert assert_redshift_alignment(mislabelled, redshifts)
    with pytest.raises(AssertionError, match="z=4.1"):
        assert_redshift_alignment(
            mislabelled,
            redshifts,
            reference_at_redshift=singleton_reference,
        )
