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
from unittest.mock import MagicMock

from lsst.dax.images.cutout.projection_finders import UseSkyMap

try:
    from lsst.skymap.discreteSkyMap import DiscreteSkyMap

    HAVE_SKYMAP = True
except ImportError:
    HAVE_SKYMAP = False


@unittest.skipUnless(HAVE_SKYMAP, "lsst.skymap is needed.")
class UseSkyMapTestCase(unittest.TestCase):
    """Tests for `UseSkyMap`."""

    def test_cache(self) -> None:
        """Each sky map is read once by a finder."""
        config = DiscreteSkyMap.ConfigClass()
        config.raList, config.decList, config.radiusList = [10.0], [-5.0], [0.1]
        butler = MagicMock()
        butler.get.return_value = DiscreteSkyMap(config)
        finder = UseSkyMap()
        for skymap, n_reads in (("a", 1), ("a", 1), ("b", 2), ("a", 2)):
            ref = MagicMock()
            ref.dataId.dimensions = {"skymap", "tract", "patch"}
            ref.dataId.__getitem__.side_effect = {"skymap": skymap, "tract": 0, "patch": 0}.__getitem__
            result = finder.find_projection(ref, butler)
            self.assertIsNotNone(result)
            self.assertEqual(butler.get.call_count, n_reads)
            self.assertEqual(butler.get.call_args.kwargs["skymap"], "a" if n_reads == 1 else "b")


if __name__ == "__main__":
    unittest.main()
