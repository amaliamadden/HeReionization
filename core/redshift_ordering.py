"""Utilities for labelling and checking redshift-indexed arrays."""

from dataclasses import dataclass
import hashlib
from typing import Callable, Optional

import numpy as np
import xarray as xr


_ORDER_ALIASES = {
    "earliest_first": "earliest_first",
    "descending": "earliest_first",
    "latest_first": "latest_first",
    "ascending": "latest_first",
}


@dataclass(frozen=True)
class RedshiftAxisSignature:
    """Immutable description of a checked redshift axis."""

    name: str
    axis: int
    redshifts: tuple
    orientation: int
    convention: str
    coordinate_digest: str

    def assert_matches(self, values, redshifts=None):
        """Assert that values still use this exact ordered redshift axis."""

        current_redshifts = self.redshifts if redshifts is None else redshifts
        current = redshift_axis_signature(
            values,
            current_redshifts,
            axis=self.axis,
            convention=self.convention,
            name=self.name,
        )
        if current.redshifts != self.redshifts:
            raise AssertionError(
                f"{self.name} redshift labels changed from "
                f"{self.redshifts} to {current.redshifts}"
            )
        if current.coordinate_digest != self.coordinate_digest:
            raise AssertionError(f"{self.name} redshift coordinate signature changed")
        return True


def redshift_orientation(redshifts):
    """Return the orientation of a strictly monotonic redshift coordinate.

    The result is ``+1`` for the project's earliest-first convention
    (decreasing numerical redshift), ``-1`` for latest-first (increasing
    numerical redshift), and ``0`` for a singleton coordinate whose
    orientation is undefined. Reversing a multi-element coordinate therefore
    flips the sign.
    """

    z = np.asarray(redshifts, dtype=float)
    if z.ndim != 1:
        raise AssertionError(f"redshifts must be one-dimensional; got shape {z.shape}")
    if z.size == 0:
        raise AssertionError("redshifts must contain at least one value")
    if not np.all(np.isfinite(z)):
        raise AssertionError("redshifts must contain only finite values")
    if z.size == 1:
        return 0

    differences = np.diff(z)
    if np.all(differences < 0):
        return +1
    if np.all(differences > 0):
        return -1

    first = int(np.flatnonzero(differences == 0)[0]) if np.any(differences == 0) else None
    if first is not None:
        detail = f"duplicate values at indices {first} and {first + 1}"
    else:
        detail = "the direction changes along the coordinate"
    raise AssertionError(f"redshifts must be strictly monotonic; {detail}")


def redshift_axis_signature(
    values,
    redshifts,
    *,
    axis=0,
    convention=None,
    name=None,
):
    """Validate a redshift-indexed array and return its immutable signature.

    If ``convention`` is omitted, either monotonic direction is accepted and
    recorded. This is useful for interpolation tables that intentionally use
    ascending redshift. A singleton coordinate has orientation zero and is
    accepted under either explicit convention.
    """

    array = np.asarray(values)
    z = np.asarray(redshifts, dtype=float)
    orientation = redshift_orientation(z)

    if convention is None:
        normalized_convention = (
            "latest_first" if orientation == -1 else "earliest_first"
        )
    else:
        try:
            normalized_convention = _ORDER_ALIASES[convention]
        except KeyError as exc:
            choices = ", ".join(sorted(_ORDER_ALIASES))
            raise AssertionError(
                f"unknown redshift convention {convention!r}; "
                f"choose one of {choices}"
            ) from exc

    assert_redshift_alignment(
        array,
        z,
        axis=axis,
        convention=normalized_convention,
    )

    normalized_axis = int(axis)
    if normalized_axis < 0:
        normalized_axis += array.ndim
    ordered_z = np.ascontiguousarray(z, dtype=np.float64)
    digest = hashlib.sha256(ordered_z.tobytes()).hexdigest()
    return RedshiftAxisSignature(
        name=name or "redshift-indexed array",
        axis=normalized_axis,
        redshifts=tuple(float(value) for value in z),
        orientation=orientation,
        convention=normalized_convention,
        coordinate_digest=digest,
    )


def redshift_axis_signatures(
    redshifts,
    *,
    axis=0,
    convention=None,
    **named_values,
):
    """Validate several arrays sharing one redshift axis."""

    return {
        name: redshift_axis_signature(
            values,
            redshifts,
            axis=axis,
            convention=convention,
            name=name,
        )
        for name, values in named_values.items()
    }


def label_redshift_axis(
    values,
    redshifts,
    *,
    axis=0,
    name=None,
    dimension="redshift",
):
    """Bind an array axis to its redshift labels in an xarray DataArray."""

    array = np.asarray(values)
    z = np.asarray(redshifts, dtype=float)
    redshift_orientation(z)

    if array.ndim == 0:
        raise AssertionError("values must have at least one dimension")
    if not isinstance(axis, (int, np.integer)):
        raise AssertionError(f"axis must be an integer; got {type(axis).__name__}")

    normalized_axis = int(axis)
    if normalized_axis < 0:
        normalized_axis += array.ndim
    if not 0 <= normalized_axis < array.ndim:
        raise AssertionError(
            f"axis {axis} is invalid for values with {array.ndim} dimensions"
        )
    if array.shape[normalized_axis] != z.size:
        raise AssertionError(
            "redshift-axis length mismatch: "
            f"values.shape[{normalized_axis}]={array.shape[normalized_axis]} "
            f"but len(redshifts)={z.size}"
        )

    dimensions = [f"dim_{index}" for index in range(array.ndim)]
    dimensions[normalized_axis] = dimension
    return xr.DataArray(
        array,
        dims=dimensions,
        coords={dimension: z},
        name=name,
    )


def align_redshift_axis(
    values,
    source_redshifts,
    target_redshifts,
    *,
    axis=0,
    name=None,
    dimension="redshift",
):
    """Label and reorder an array to an exact earliest-first redshift grid.

    The source and target coordinates must contain exactly the same labels.
    This explicit check is performed before reindexing so that a missing label
    cannot be converted into a row of NaNs.
    """

    source = np.asarray(source_redshifts, dtype=float)
    target = np.asarray(target_redshifts, dtype=float)
    labelled = label_redshift_axis(
        values,
        source,
        axis=axis,
        name=name,
        dimension=dimension,
    )

    assert_redshift_alignment(
        np.empty(target.size),
        target,
        convention="earliest_first",
    )
    if source.size != target.size or not np.array_equal(
        np.sort(source),
        np.sort(target),
    ):
        missing = target[~np.isin(target, source)]
        unexpected = source[~np.isin(source, target)]
        raise AssertionError(
            "source and target redshift labels do not match exactly: "
            f"missing from source={missing.tolist()}, "
            f"unexpected in source={unexpected.tolist()}"
        )

    aligned = labelled.reindex({dimension: target})
    assert_redshift_alignment(
        aligned.values,
        aligned.coords[dimension].values,
        axis=axis,
        convention="earliest_first",
    )
    return aligned


def assert_redshift_alignment(
    values,
    redshifts,
    *,
    axis=0,
    convention="earliest_first",
    reference_at_redshift: Optional[Callable[[float], object]] = None,
    rtol=1.0e-7,
    atol=0.0,
    equal_nan=False,
):
    """Assert that an array's redshift axis has the declared ordering.

    The project convention ``earliest_first`` means highest redshift first,
    so the redshift labels must be strictly decreasing. ``latest_first``
    means strictly increasing numerical redshift. The aliases ``descending``
    and ``ascending`` are also accepted.

    Ordering labels alone cannot prove that the data rows contain the values
    claimed by those labels. When ``reference_at_redshift`` is supplied, it
    is called once for every redshift and its result is compared with the
    corresponding slice of ``values``. For CAMB, this callback should perform
    an independent singleton-redshift calculation.

    Parameters
    ----------
    values : array-like
        Array containing one axis indexed by redshift.
    redshifts : array-like
        One-dimensional redshift labels for ``values``.
    axis : int, optional
        Axis of ``values`` indexed by ``redshifts``. Default is 0.
    convention : {"earliest_first", "latest_first", "descending", "ascending"}
        Required ordering of the redshift labels.
    reference_at_redshift : callable, optional
        Callable receiving one scalar redshift and returning the expected
        array slice at that redshift.
    rtol, atol, equal_nan : optional
        Passed to :func:`numpy.testing.assert_allclose` for reference checks.

    Returns
    -------
    bool
        ``True`` when all requested checks pass.

    Raises
    ------
    AssertionError
        If the axis, labels, ordering, or optional reference comparison fails.
    """

    array = np.asarray(values)
    z = np.asarray(redshifts, dtype=float)

    if array.ndim == 0:
        raise AssertionError("values must have at least one dimension")
    if z.ndim != 1:
        raise AssertionError(f"redshifts must be one-dimensional; got shape {z.shape}")
    if z.size == 0:
        raise AssertionError("redshifts must contain at least one value")
    if not np.all(np.isfinite(z)):
        raise AssertionError("redshifts must contain only finite values")

    if not isinstance(axis, (int, np.integer)):
        raise AssertionError(f"axis must be an integer; got {type(axis).__name__}")
    normalized_axis = int(axis)
    if normalized_axis < 0:
        normalized_axis += array.ndim
    if not 0 <= normalized_axis < array.ndim:
        raise AssertionError(
            f"axis {axis} is invalid for values with {array.ndim} dimensions"
        )

    if array.shape[normalized_axis] != z.size:
        raise AssertionError(
            "redshift-axis length mismatch: "
            f"values.shape[{normalized_axis}]={array.shape[normalized_axis]} "
            f"but len(redshifts)={z.size}"
        )

    try:
        normalized_convention = _ORDER_ALIASES[convention]
    except KeyError as exc:
        choices = ", ".join(sorted(_ORDER_ALIASES))
        raise AssertionError(
            f"unknown redshift convention {convention!r}; choose one of {choices}"
        ) from exc

    differences = np.diff(z)
    if normalized_convention == "earliest_first":
        incorrect = differences >= 0
        expected_description = "strictly decreasing (highest redshift first)"
    else:
        incorrect = differences <= 0
        expected_description = "strictly increasing (lowest redshift first)"

    if np.any(incorrect):
        first = int(np.flatnonzero(incorrect)[0])
        raise AssertionError(
            f"redshifts are not {expected_description}: "
            f"z[{first}]={z[first]} and z[{first + 1}]={z[first + 1]}"
        )

    if reference_at_redshift is not None:
        if not callable(reference_at_redshift):
            raise AssertionError("reference_at_redshift must be callable")

        for index, redshift in enumerate(z):
            actual = np.take(array, index, axis=normalized_axis)
            expected = np.asarray(reference_at_redshift(float(redshift)))
            try:
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=rtol,
                    atol=atol,
                    equal_nan=equal_nan,
                )
            except AssertionError as exc:
                raise AssertionError(
                    "array values do not match the independent reference at "
                    f"redshift index {index} (z={redshift})"
                ) from exc

    return True
