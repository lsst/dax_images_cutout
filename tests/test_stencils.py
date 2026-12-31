# This file is part of dax_images_cutout.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

from __future__ import annotations

import unittest

import astropy.coordinates
import astropy.io.fits
import astropy.units as u
import astropy.wcs
import numpy as np

import lsst.sphgeom
from lsst.dax.images.cutout.stencils import (
    MaskBackend,
    SkyCircle,
    SkyPolygon,
    SkyStencil,
    StencilNotContainedError,
)
from lsst.images import Box, GeneralFrame, Mask, MaskPlane, MaskSchema, SkyProjection
from lsst.sphgeom import Angle, LonLat, UnitVector3d  # noqa: F401  (used by eval(repr))

# Bounding box for the cutout tests, in [y, x] (stop exclusive).  Slightly
# bigger in x to catch x<->y transposition bugs.
TEST_BOX = Box.factory[-13:28, -16:27]


def _arcsec(value: float) -> Angle:
    """Return a `lsst.sphgeom.Angle` for ``value`` arcseconds."""
    return Angle((value * u.arcsec).to_value(u.rad))


def _make_wcs() -> astropy.wcs.WCS:
    """Build a gnomonic FITS WCS with 0.1 arcsec pixels at (12, 13) deg.

    The reference pixel is placed at 0-based pixel position (5.2, 7.19) so the
    stencils land at an arbitrary nonzero offset within `TEST_BOX`.

    The fractional offset keeps every pixel center at least 0.026 pixels away
    from the boundary of the 1 arcsec (10 pixel) circle centered on the
    reference position, and from the edges of its default 16-vertex polygon
    approximation.  With an integer reference pixel, 12 pixel centers would
    lie exactly on that circle (and 4 of them on polygon vertices), so whether
    they are covered would be decided by floating-point rounding in the
    projection code and could change with the WCS library version.  That
    margin lets the tests below require exact agreement between each mask
    backend and brute force; `test_pixel_centers_clear_of_circle` checks it.
    """
    wcs = astropy.wcs.WCS(naxis=2)
    # FITS CRPIX is 1-based, so 0-based pixel (5.2, 7.19) is CRPIX
    # (6.2, 8.19).
    wcs.wcs.crpix = [6.2, 8.19]
    wcs.wcs.crval = [12.0, 13.0]
    scale = 0.1 / 3600.0
    wcs.wcs.cd = [[-scale, 0.0], [0.0, scale]]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return wcs


def _make_car_wcs() -> astropy.wcs.WCS:
    """Build a plate-carree (CAR) WCS referenced on the equator.

    CAR is non-gnomonic, so great circles do not map to straight lines in
    pixel space.  The equatorial reference keeps pixel coordinates a simple
    (lon, lat) grid; a polygon placed at high declination then has edges that
    bow well away from the straight chords joining its projected vertices.
    """
    wcs = astropy.wcs.WCS(naxis=2)
    wcs.wcs.crpix = [1.0, 1.0]
    wcs.wcs.crval = [0.0, 0.0]
    scale = 0.02
    wcs.wcs.cd = [[-scale, 0.0], [0.0, scale]]
    wcs.wcs.ctype = ["RA---CAR", "DEC--CAR"]
    return wcs


class ModuleHelpersTestCase(unittest.TestCase):
    """Tests for module-level helpers that survive the rewrite."""

    def test_mask_backend_members(self) -> None:
        self.assertEqual({b.name for b in MaskBackend}, {"AST", "SPHGEOM"})


class SkyCircleTestCase(unittest.TestCase):
    """Tests for `SkyCircle`."""

    def setUp(self) -> None:
        self.center = LonLat.fromDegrees(12.0, 13.0)
        self.instance = SkyCircle(self.center, _arcsec(1.0))

    def test_from_astropy(self) -> None:
        other = SkyCircle.from_astropy(
            astropy.coordinates.SkyCoord(
                frame="icrs", ra=12.0 * astropy.units.deg, dec=13.0 * astropy.units.deg
            ),
            astropy.coordinates.Angle(1.0 * astropy.units.arcsec),
        )
        self.assertEqual(self.instance.region, other.region)

    def test_repr(self) -> None:
        self.assertEqual(eval(repr(self.instance)).region, self.instance.region)

    def test_pixel_centers_clear_of_circle(self) -> None:
        """No pixel center lies close enough to the circle's boundary for
        rounding to decide whether it is covered (see `_make_wcs`), which the
        exact comparisons in the other tests rely on.
        """
        wcs = _make_wcs()
        grid = TEST_BOX.meshgrid()
        sky = wcs.pixel_to_world(grid.x.ravel(), grid.y.ravel())
        center = astropy.coordinates.SkyCoord(ra=12.0 * u.deg, dec=13.0 * u.deg, frame="icrs")
        margin = np.abs(sky.separation(center).to_value(u.arcsec) - 1.0)
        # 0.002 arcsec is 0.02 pixels.
        self.assertGreater(float(margin.min()), 0.002)

    def test_to_pixel(self) -> None:
        _check_to_pixel(self, self.instance, _make_wcs(), backend=MaskBackend.AST, max_missing=0, max_extra=0)

    def test_to_polygon(self) -> None:
        polygon_stencil = self.instance.to_polygon()
        self.assertNotEqual(
            self.instance.region.relate(polygon_stencil.region.getBoundingCircle()), lsst.sphgeom.DISJOINT
        )
        _check_to_pixel(
            self, polygon_stencil, _make_wcs(), backend=MaskBackend.AST, max_missing=0, max_extra=0
        )

    def test_ast_sky_region_circle_contains_center(self) -> None:
        region = self.instance._ast_sky_region()
        self.assertTrue(
            region.pointinregion([self.center.getLon().asRadians(), self.center.getLat().asRadians()])
        )

    def test_to_pixel_sphgeom(self) -> None:
        _check_to_pixel(
            self, self.instance, _make_wcs(), backend=MaskBackend.SPHGEOM, max_missing=0, max_extra=0
        )

    def test_to_pixel_sphgeom_polygon(self) -> None:
        polygon_stencil = self.instance.to_polygon()
        _check_to_pixel(
            self, polygon_stencil, _make_wcs(), backend=MaskBackend.SPHGEOM, max_missing=0, max_extra=0
        )


class SkyPolygonTestCase(unittest.TestCase):
    """Tests for `SkyPolygon` orientation handling."""

    def setUp(self) -> None:
        self.instance = SkyCircle(LonLat.fromDegrees(12.0, 13.0), _arcsec(2.0)).to_polygon(n_vertices=8)

    def test_ast_sky_region_polygon_contains_centroid(self) -> None:
        region = self.instance._ast_sky_region()
        lonlat = lsst.sphgeom.LonLat(self.instance.region.getCentroid())
        self.assertTrue(region.pointinregion([lonlat.getLon().asRadians(), lonlat.getLat().asRadians()]))

    def test_not_convex(self) -> None:
        """The mask of a polygon that is not convex is right for both vertex
        orders, also if the centroid of its convex hull is outside of it.
        """
        wcs = _make_wcs()
        projection = SkyProjection.from_fits_wcs(wcs, GeneralFrame(unit=u.pix))
        # An L shape, with vertices between pixel centers.
        x = [-10.5, 20.5, 20.5, 17.5, 17.5, -10.5]
        y = [-8.5, -8.5, 22.5, 22.5, -5.5, -5.5]
        expected = np.zeros(TEST_BOX.shape, dtype=bool)
        grid = TEST_BOX.meshgrid()
        expected[(grid.x > -10.5) & (grid.x < 20.5) & (grid.y > -8.5) & (grid.y < -5.5)] = True
        expected[(grid.x > 17.5) & (grid.x < 20.5) & (grid.y > -8.5) & (grid.y < 22.5)] = True
        for step in (1, -1):
            with self.subTest(step=step):
                vertices = wcs.pixel_to_world(x[::step], y[::step])
                pixel_stencil = SkyPolygon.from_astropy(vertices).to_pixels(projection, TEST_BOX)
                mask = Mask(schema=MaskSchema([MaskPlane("STENCIL", "stencil coverage")]), bbox=TEST_BOX)
                pixel_stencil.set_mask(mask, "STENCIL")
                np.testing.assert_array_equal(mask.get("STENCIL"), expected)


class BackendComparisonTestCase(unittest.TestCase):
    """Assert the AST and sphgeom backends agree on bbox and masked pixels."""

    def setUp(self) -> None:
        self.center = LonLat.fromDegrees(12.0, 13.0)
        self.projection = SkyProjection.from_fits_wcs(_make_wcs(), GeneralFrame(unit=u.pix))
        self.box = TEST_BOX

    def _masked_array(self, stencil: SkyStencil, backend: MaskBackend) -> tuple[np.ndarray, Box]:
        pixel_stencil = stencil.to_pixels(self.projection, self.box, backend=backend)
        mask = Mask(schema=MaskSchema([MaskPlane("STENCIL", "stencil coverage")]), bbox=self.box)
        pixel_stencil.set_mask(mask, "STENCIL")
        return mask.get("STENCIL"), pixel_stencil.bbox

    def test_backends_agree_circle(self) -> None:
        circle = SkyCircle(self.center, _arcsec(1.0))
        ast_mask, ast_box = self._masked_array(circle, MaskBackend.AST)
        sph_mask, sph_box = self._masked_array(circle, MaskBackend.SPHGEOM)
        self.assertEqual(ast_box, sph_box)
        self.assertEqual(int(np.sum(ast_mask != sph_mask)), 0)

    def test_backends_agree_polygon(self) -> None:
        polygon = SkyCircle(self.center, _arcsec(1.0)).to_polygon()
        ast_mask, ast_box = self._masked_array(polygon, MaskBackend.AST)
        sph_mask, sph_box = self._masked_array(polygon, MaskBackend.SPHGEOM)
        self.assertEqual(ast_box, sph_box)
        self.assertEqual(int(np.sum(ast_mask != sph_mask)), 0)

    def test_set_mask_covered_false_marks_outside(self) -> None:
        """``set_mask(covered=False)`` flags exactly the pixels the stencil
        does not cover, including the region of the mask outside the stencil's
        bounding box.
        """
        circle = SkyCircle(self.center, _arcsec(1.0))
        pixel_stencil = circle.to_pixels(self.projection, self.box)

        inside = Mask(schema=MaskSchema([MaskPlane("STENCIL", "stencil coverage")]), bbox=self.box)
        pixel_stencil.set_mask(inside, "STENCIL")

        outside = Mask(schema=MaskSchema([MaskPlane("STENCIL", "stencil coverage")]), bbox=self.box)
        pixel_stencil.set_mask(outside, "STENCIL", covered=False)

        inside_arr = inside.get("STENCIL")
        outside_arr = outside.get("STENCIL")
        # The two planes partition the mask: every pixel is flagged in exactly
        # one of them.
        np.testing.assert_array_equal(outside_arr, np.logical_not(inside_arr))
        # The stencil covers some pixels but not the whole box, so neither
        # plane is empty.
        self.assertTrue(inside_arr.any())
        self.assertTrue(outside_arr.any())


class GreatCircleCurvatureTestCase(unittest.TestCase):
    """Polygon stencils whose great-circle edges curve in pixel space.

    The other tests use a gnomonic (TAN) projection, which maps great circles
    to exactly straight lines and so cannot exercise edge curvature.  These
    tests use a plate-carree (CAR) projection referenced on the equator with a
    polygon at high declination, where the great-circle edges bow well away
    from the straight pixel-space chords joining the projected vertices.  Both
    mask backends must follow the true great circle rather than the chord.

    The vertices land exactly on pixel centers in this geometry (lon ``+/-4``
    and ``0`` degrees, dec ``70`` and ``66`` degrees map to integer pixels at
    this reference and scale), so the handful of pixels of residual
    disagreement allowed by the tolerances below are the vertex pixels
    themselves: their centers sit exactly on the polygon boundary, where
    containment is a tie that each backend's edge test resolves differently.
    Vertices at generic sub-pixel positions would typically agree exactly.
    """

    def setUp(self) -> None:
        self.wcs = _make_car_wcs()
        self.projection = SkyProjection.from_fits_wcs(self.wcs, GeneralFrame(unit=u.pix))
        self.polygon = SkyPolygon(
            [
                LonLat.fromDegrees(-4.0, 70.0),
                LonLat.fromDegrees(4.0, 70.0),
                LonLat.fromDegrees(0.0, 66.0),
            ]
        )
        # The tight pixel bounding box is backend-independent, so any backend
        # may be used to obtain it from a generous reference box.
        self.box = self.polygon.to_pixels(self.projection, Box.factory[-10000:10000, -10000:10000]).bbox

    def _coverage(self, backend: MaskBackend) -> np.ndarray:
        pixel_stencil = self.polygon.to_pixels(self.projection, self.box, backend=backend)
        mask = Mask(schema=MaskSchema([MaskPlane("STENCIL", "stencil coverage")]), bbox=self.box)
        pixel_stencil.set_mask(mask, "STENCIL")
        return mask.get("STENCIL")

    def test_scenario_exercises_curvature(self) -> None:
        """The true spherical coverage differs substantially from a straight-
        edged pixel-space approximation, so the backend checks below are a
        meaningful test of great-circle handling rather than vacuously true.
        """
        truth = _brute_force_stencil_array(self.polygon, self.wcs, self.box)
        cartesian = _cartesian_pixel_coverage(self.polygon, self.wcs, self.box)
        self.assertGreater(int(np.sum(truth != cartesian)), 500)

    def test_ast_backend_follows_great_circle(self) -> None:
        # Only the three vertex pixels may disagree (see class docstring); a
        # larger count would mean the edges were rasterized as straight pixel
        # chords, as happens under AST's default ``SimpVertices=1``.
        truth = _brute_force_stencil_array(self.polygon, self.wcs, self.box)
        got = self._coverage(MaskBackend.AST)
        self.assertLessEqual(int(np.sum(got != truth)), 3)

    def test_sphgeom_backend_follows_great_circle(self) -> None:
        truth = _brute_force_stencil_array(self.polygon, self.wcs, self.box)
        got = self._coverage(MaskBackend.SPHGEOM)
        self.assertLessEqual(int(np.sum(got != truth)), 3)


def _brute_force_stencil_array(sky_stencil: SkyStencil, wcs: astropy.wcs.WCS, box: Box) -> np.ndarray:
    """Make a boolean ``(ny, nx)`` array, `True` where a center is inside.

    The pixel grid is transformed to the sky with the FITS WCS (independent of
    the `SkyProjection` under test) and tested against the stencil's sphgeom
    region.
    """
    grid = box.meshgrid()
    sky = wcs.pixel_to_world(grid.x.ravel(), grid.y.ravel())
    contained = sky_stencil.region.contains(sky.ra.rad, sky.dec.rad)
    return contained.reshape(box.shape)


def _cartesian_pixel_coverage(polygon: SkyPolygon, wcs: astropy.wcs.WCS, box: Box) -> np.ndarray:
    """Make a boolean ``(ny, nx)`` array for the polygon with straight edges.

    The vertices are projected to pixels and joined by straight chords (a
    convex point-in-polygon test).  This models the cartesian rasterization
    that ignores great-circle curvature, so it can be compared against the
    true spherical coverage to show the curved scenario is non-trivial.
    """
    vertices = polygon._boundary_skycoord()
    vx, vy = wcs.world_to_pixel_values(vertices.ra.deg, vertices.dec.deg)
    grid = box.meshgrid()
    px = grid.x.ravel().astype(float)
    py = grid.y.ravel().astype(float)
    n = len(vx)
    cross = np.array(
        [
            (vx[(i + 1) % n] - vx[i]) * (py - vy[i]) - (vy[(i + 1) % n] - vy[i]) * (px - vx[i])
            for i in range(n)
        ]
    )
    inside = np.all(cross >= 0.0, axis=0) | np.all(cross <= 0.0, axis=0)
    return inside.reshape(box.shape)


def _check_to_pixel(
    test_case: unittest.TestCase,
    sky_stencil: SkyStencil,
    wcs: astropy.wcs.WCS,
    *,
    box: Box = TEST_BOX,
    expected_bbox: Box | None = None,
    backend: MaskBackend = MaskBackend.AST,
    max_missing: int = 0,
    max_extra: int = 0,
    plot: bool = False,
) -> None:
    """Check a `SkyStencil.to_pixels` result against brute force.

    ``box`` is the reference bounding box passed to `to_pixels`; when it does
    not fully contain the stencil the result is clipped to it.  Brute force is
    evaluated over ``box`` too, which yields the correct expected coverage for
    a clipped stencil: a pixel that is inside the region and inside ``box`` is
    necessarily inside the clipped bounding box, since the region is contained
    by its own tight bounding box.  ``expected_bbox``, if given, is asserted to
    equal the clipped result bounding box.
    """
    projection = SkyProjection.from_fits_wcs(wcs, GeneralFrame(unit=u.pix))
    pixel_stencil = sky_stencil.to_pixels(projection, box, backend=backend)
    test_case.assertTrue(box.contains(pixel_stencil.bbox))
    if expected_bbox is not None:
        test_case.assertEqual(pixel_stencil.bbox, expected_bbox)
    mask = Mask(schema=MaskSchema([MaskPlane("STENCIL", "stencil coverage")]), bbox=box)
    pixel_stencil.set_mask(mask, "STENCIL")
    got = mask.get("STENCIL")
    check_array = _brute_force_stencil_array(sky_stencil, wcs, box)
    missing = np.logical_and(check_array, np.logical_not(got))
    extra = np.logical_and(got, np.logical_not(check_array))
    if plot:
        from matplotlib import pyplot

        display_array = np.zeros((box.shape.y, box.shape.x, 3), dtype=np.uint8)
        display_array[:, :, 0] = 255 * check_array
        display_array[:, :, 1] = 255 * got
        pyplot.imshow(display_array, origin="lower", interpolation="nearest")
        pyplot.title("red=check, green=SkyStencil.to_pixel, yellow=both")
        pyplot.show()
    test_case.assertLessEqual(int(missing.sum()), max_missing)
    test_case.assertLessEqual(int(extra.sum()), max_extra)


class StencilContainmentTestCase(unittest.TestCase):
    """Clipping and raising when a stencil only partially overlaps, or does not
    overlap at all, the reference bounding box passed to `to_pixels`.

    The 1 arcsec circle used throughout has the fixed tight pixel bounding box
    ``Box.factory[-3:18, -5:16]`` under `_make_wcs`, so the reference boxes
    below produce exactly predictable intersections.
    """

    # Reference boxes relative to the circle's tight pixel bbox
    # [y=-3:18, x=-5:16].
    PARTIAL_BOX = Box.factory[5:30, 5:30]
    PARTIAL_CLIPPED = Box.factory[5:18, 5:16]
    INSIDE_STENCIL_BOX = Box.factory[12:18, 12:16]
    TOUCHING_BOX = Box.factory[-3:18, 16:30]
    DISJOINT_BOX = Box.factory[100:120, 100:120]

    def setUp(self) -> None:
        self.center = LonLat.fromDegrees(12.0, 13.0)
        self.wcs = _make_wcs()
        self.projection = SkyProjection.from_fits_wcs(self.wcs, GeneralFrame(unit=u.pix))

    def _circle(self, *, clip: bool) -> SkyCircle:
        return SkyCircle(self.center, _arcsec(1.0), clip=clip)

    # Box resolution happens in `to_pixels` before any mask backend is
    # selected, so the raising behavior is backend-independent; the default
    # backend is sufficient for the raising tests below.

    def test_clip_false_raises_on_partial_overlap(self) -> None:
        with self.assertRaises(StencilNotContainedError):
            self._circle(clip=False).to_pixels(self.projection, self.PARTIAL_BOX)

    def test_clip_false_raises_when_box_inside_stencil(self) -> None:
        with self.assertRaises(StencilNotContainedError):
            self._circle(clip=False).to_pixels(self.projection, self.INSIDE_STENCIL_BOX)

    def test_clip_false_raises_when_disjoint(self) -> None:
        with self.assertRaises(StencilNotContainedError):
            self._circle(clip=False).to_pixels(self.projection, self.DISJOINT_BOX)

    def test_clip_true_raises_when_touching(self) -> None:
        # The box starts one pixel beyond the tight bbox's max x, so the two
        # share no pixel and clipping cannot produce an overlap.
        with self.assertRaises(StencilNotContainedError):
            self._circle(clip=True).to_pixels(self.projection, self.TOUCHING_BOX)

    def test_clip_true_raises_when_disjoint(self) -> None:
        with self.assertRaises(StencilNotContainedError):
            self._circle(clip=True).to_pixels(self.projection, self.DISJOINT_BOX)

    def test_clip_true_unchanged_when_contained(self) -> None:
        # A fully contained stencil keeps its tight bbox even when clipping.
        for backend in MaskBackend:
            with self.subTest(backend=str(backend)):
                _check_to_pixel(
                    self,
                    self._circle(clip=True),
                    self.wcs,
                    box=TEST_BOX,
                    expected_bbox=Box.factory[-3:18, -5:16],
                    backend=backend,
                )

    def test_clip_true_clips_to_intersection_on_partial_overlap(self) -> None:
        for backend in MaskBackend:
            with self.subTest(backend=str(backend)):
                _check_to_pixel(
                    self,
                    self._circle(clip=True),
                    self.wcs,
                    box=self.PARTIAL_BOX,
                    expected_bbox=self.PARTIAL_CLIPPED,
                    backend=backend,
                )

    def test_clip_true_clips_to_box_when_box_inside_stencil(self) -> None:
        for backend in MaskBackend:
            with self.subTest(backend=str(backend)):
                _check_to_pixel(
                    self,
                    self._circle(clip=True),
                    self.wcs,
                    box=self.INSIDE_STENCIL_BOX,
                    expected_bbox=self.INSIDE_STENCIL_BOX,
                    backend=backend,
                )

    def test_boundary_beyond_projection(self) -> None:
        """A gnomonic projection has no pixel positions for points more than
        90 degrees away from its reference point.
        """
        # The boundary of the second circle passes through the reference pixel
        # (5.2, 7.19), and the circle covers what is south of it.
        for center, radius, expected in (
            (LonLat.fromDegrees(12.0, 13.0), 100.0, TEST_BOX),
            (LonLat.fromDegrees(12.0, -82.0), 95.0, Box.factory[-13:8, -16:27]),
            (LonLat.fromDegrees(192.0, -13.0), 60.0, None),
        ):
            with self.subTest(center=center, radius=radius):
                clipped = SkyCircle(center, Angle.fromDegrees(radius), clip=True)
                if expected is None:
                    with self.assertRaises(StencilNotContainedError):
                        clipped.to_pixels(self.projection, TEST_BOX)
                else:
                    self.assertEqual(clipped.to_pixels(self.projection, TEST_BOX).bbox, expected)
                with self.assertRaises(StencilNotContainedError):
                    SkyCircle(center, Angle.fromDegrees(radius)).to_pixels(self.projection, TEST_BOX)


class StencilFitsMetadataTestCase(unittest.TestCase):
    """`SkyStencil.to_fits_metadata` returns an `astropy.io.fits.Header` whose
    cards carry the descriptive comments.
    """

    def test_circle(self) -> None:
        circle = SkyCircle(LonLat.fromDegrees(12.0, 13.0), _arcsec(1.0))
        header = circle.to_fits_metadata()
        self.assertIsInstance(header, astropy.io.fits.Header)
        self.assertEqual(header["ST_TYPE"], "CIRCLE")
        self.assertEqual(header.comments["ST_TYPE"], "Type of stencil used to create this cutout")
        self.assertAlmostEqual(header["ST_RA"], 12.0)
        self.assertAlmostEqual(header["ST_DEC"], 13.0)
        self.assertAlmostEqual(header["ST_RAD"], (1.0 * u.arcsec).to_value(u.deg))
        self.assertEqual(header.comments["ST_RAD"], "[deg] Circle radius")

    def test_polygon(self) -> None:
        polygon = SkyCircle(LonLat.fromDegrees(12.0, 13.0), _arcsec(2.0)).to_polygon(n_vertices=4)
        header = polygon.to_fits_metadata()
        self.assertIsInstance(header, astropy.io.fits.Header)
        self.assertEqual(header["ST_TYPE"], "POLYGON")
        self.assertEqual(header.comments["ST_TYPE"], "Type of stencil used to create this cutout")
        self.assertIn("ST_RA00", header)
        self.assertIn("ST_DEC00", header)
        self.assertEqual(header.comments["ST_RA00"], "[deg] Vertex 0 Right Ascension")
        self.assertEqual(header.comments["ST_DEC00"], "[deg] Vertex 0 Declination")


if __name__ == "__main__":
    unittest.main()
