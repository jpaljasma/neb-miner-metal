import math
import unittest

from solo_odds import chance_of_block, decode_target


class SoloOdds(unittest.TestCase):
    def test_neb_compact_target(self):
        self.assertEqual(decode_target("a7800000"), 1 << 190)
        self.assertEqual(decode_target("E8FFFFFF"), (1 << 256) - (1 << 232))
        self.assertEqual(decode_target("00800000"), 1 << 23)
        for bits in ("e9800000", "007fffff", "abc", "0x800000", " 00800000", "", None, 0):
            with self.subTest(bits=bits):
                self.assertIsNone(decode_target(bits))

    def test_tiny_odds_preserve_the_inclusive_target(self):
        p = ((1 << 23) + 1) / 2**256
        self.assertEqual(chance_of_block(1 << 23, 1, 1), p)
        self.assertAlmostEqual(chance_of_block(1 << 23, 23, 43200) / (p * 23 * 43200), 1)

    def test_horizon_and_extreme_rates(self):
        target = 1 << 220
        p = (target + 1) / 2**256
        first = chance_of_block(target, 1e6, 86400)
        self.assertAlmostEqual(first, -math.expm1(1e6 * 86400 * math.log1p(-p)))
        self.assertAlmostEqual(chance_of_block(target, 1e6, 172800), 1 - (1 - first)**2)
        self.assertEqual(chance_of_block(target, 1e308), 1)
        self.assertEqual(chance_of_block(target, 0), 0)
