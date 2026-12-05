"""Run independently with: python -m unittest discover -s snooker_vision_overlay/tests -v."""

import math
import random
import unittest

from snooker_vision_overlay.models import Ball, BallColor, Rect, TableGeometry
from snooker_vision_overlay.physics import solve


def cue(x=100.0, y=250.0, radius=10.0):
    return Ball(x, y, radius, BallColor.CUE)


def red(x, y, radius=10.0):
    return Ball(x, y, radius, BallColor.RED)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.table = TableGeometry(Rect(0, 0, 1000, 500))

    def assertPoint(self, actual, expected, places=7):
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(actual[0], expected[0], places=places)
        self.assertAlmostEqual(actual[1], expected[1], places=places)

    def segments(self, solution, kind):
        return [segment for segment in solution.segments if segment.segment_type == kind]

    def test_head_on_contact_normal_and_no_deflection(self):
        white, target = cue(), red(300, 250)
        result = solve(self.table, [target, white], (9, 0))
        self.assertIs(result.cue_ball, white)
        self.assertIs(result.target_ball, target)
        self.assertPoint(result.ghost_ball_pos, (280, 250))
        self.assertAlmostEqual(result.cut_angle_deg, 0)
        self.assertEqual([s.segment_type for s in result.segments], ["cue_aim", "target_path"])
        self.assertPoint(result.segments[0].start, white.center)
        self.assertPoint(result.segments[1].start, target.center)
        self.assertPoint(result.segments[1].end, (990, 250))

    def test_cut_uses_contact_normal_and_tangential_cue_velocity(self):
        result = solve(self.table, [cue(100, 200), red(300, 210)], (1, 0))
        contact_x = 300 - math.sqrt(300)
        self.assertPoint(result.ghost_ball_pos, (contact_x, 200))
        self.assertAlmostEqual(result.cut_angle_deg, 30)
        self.assertEqual([s.segment_type for s in result.segments],
                         ["cue_aim", "target_path", "cue_deflection"])
        target_path = self.segments(result, "target_path")[0]
        self.assertPoint(target_path.end, (300 + 280 * math.sqrt(3), 490))
        deflection = self.segments(result, "cue_deflection")[0]
        self.assertPoint(deflection.start, result.ghost_ball_pos)
        self.assertPoint(deflection.end, (contact_x + 60, 200 - 60 * math.sqrt(3)))
        target_vector = (target_path.end[0] - target_path.start[0],
                         target_path.end[1] - target_path.start[1])
        cue_vector = (deflection.end[0] - deflection.start[0],
                      deflection.end[1] - deflection.start[1])
        self.assertAlmostEqual(sum(a * b for a, b in zip(target_vector, cue_vector)), 0)

    def test_miss_stops_at_radius_inset_wall_without_target(self):
        result = solve(self.table, [cue(), red(300, 300)], (1, 0), max_bounces=0)
        self.assertIsNone(result.target_ball)
        self.assertIsNone(result.ghost_ball_pos)
        self.assertIsNone(result.cut_angle_deg)
        self.assertEqual(len(result.segments), 1)
        self.assertPoint(result.segments[0].end, (990, 250))

    def test_nearest_blocker_wins_regardless_of_input_order(self):
        nearest = red(250, 250)
        result = solve(self.table, [red(600, 250), cue(), nearest, red(400, 250)], (1, 0))
        self.assertIs(result.target_ball, nearest)
        self.assertPoint(result.ghost_ball_pos, (230, 250))
        self.assertPoint(self.segments(result, "target_path")[0].end, (380, 250))

    def test_collision_behind_cue_is_ignored(self):
        result = solve(self.table, [cue(200, 250), red(100, 250)], (1, 0), max_bounces=0)
        self.assertIsNone(result.target_ball)
        self.assertPoint(result.segments[0].end, (990, 250))

    def test_prior_cushion_bounce_can_reach_target(self):
        target = red(400, 100)
        result = solve(self.table, [cue(200, 100), target], (-1, 0), max_bounces=1)
        self.assertEqual([s.segment_type for s in result.segments],
                         ["cue_aim", "cue_bounce", "target_path"])
        paths = [s for s in result.segments
                 if s.segment_type in ("cue_aim", "cue_bounce")]
        self.assertEqual(len(paths), 2)
        self.assertPoint(paths[0].end, (10, 100))
        self.assertPoint(paths[1].start, paths[0].end)
        self.assertPoint(paths[1].end, (380, 100))
        self.assertIs(result.target_ball, target)
        self.assertAlmostEqual(result.cut_angle_deg, 0)
        self.assertFalse(self.segments(result, "cue_deflection"))
        limited = solve(self.table, [cue(200, 100), target], (-1, 0), max_bounces=0)
        self.assertIsNone(limited.target_ball)

    def test_bounce_limit_counts_reflections_strictly(self):
        for count in range(4):
            with self.subTest(count=count):
                result = solve(self.table, [cue()], (1, 0), max_bounces=count)
                self.assertEqual(len(result.segments), count + 1)
                self.assertEqual([s.segment_type for s in result.segments],
                                 ["cue_aim"] + ["cue_bounce"] * count)
                for index, segment in enumerate(result.segments):
                    self.assertPoint(segment.end, (990 if index % 2 == 0 else 10, 250))

    def test_corner_reflects_both_axes_as_one_bounce(self):
        square = TableGeometry(Rect(0, 0, 500, 500))
        result = solve(square, [cue(100, 100)], (-1, -1), max_bounces=1)
        self.assertEqual(len(result.segments), 2)
        self.assertEqual([s.segment_type for s in result.segments], ["cue_aim", "cue_bounce"])
        self.assertPoint(result.segments[0].end, (10, 10))
        self.assertPoint(result.segments[1].end, (490, 490))

    def test_outward_start_at_cushion_consumes_one_bounce(self):
        stopped = solve(self.table, [cue(10, 250)], (-1, 0), max_bounces=0)
        self.assertEqual(stopped.segments, [])
        reflected = solve(self.table, [cue(10, 250)], (-1, 0), max_bounces=1)
        self.assertEqual(len(reflected.segments), 1)
        self.assertEqual(reflected.segments[0].segment_type, "cue_bounce")
        self.assertPoint(reflected.segments[0].end, (990, 250))

    def test_direct_cue_pocket_precedes_inset_cushion(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        result = solve(table, [cue(500, 250)], (0, -1))
        self.assertTrue(result.cue_scratch_hint)
        self.assertFalse(result.is_pocketed_hint)
        self.assertIsNone(result.target_ball)
        self.assertEqual(len(result.segments), 1)
        self.assertPoint(result.segments[0].end, (500, 0))

    def test_oblique_entry_crosses_finite_mouth_at_boundary(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        result = solve(table, [cue(400, 200)], (0.57, -1), max_bounces=0)
        self.assertTrue(result.cue_scratch_hint)
        self.assertPoint(result.segments[0].end, (514, 0))

    def test_outside_mouth_hits_cushion(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        result = solve(table, [cue(519, 250)], (0, -1), max_bounces=0)
        self.assertFalse(result.cue_scratch_hint)
        self.assertPoint(result.segments[0].end, (519, 10))

    def test_tolerance_controls_mouth_width(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        for tolerance, pocketed in [(10, False), (14, True), (18, True)]:
            with self.subTest(tolerance=tolerance):
                result = solve(table, [cue(514, 250)], (0, -1), max_bounces=0,
                               pocket_hit_tolerance_px=tolerance)
                self.assertEqual(result.cue_scratch_hint, pocketed)
        exact = solve(table, [cue(500, 250)], (0, -1), pocket_hit_tolerance_px=0)
        self.assertTrue(exact.cue_scratch_hint)

    def test_corner_pocket_opens_both_cushions(self):
        table = TableGeometry(self.table.inner_rect, [(0, 0)])
        result = solve(table, [cue(100, 100)], (-1, -1))
        self.assertTrue(result.cue_scratch_hint)
        self.assertEqual(len(result.segments), 1)
        self.assertPoint(result.segments[0].end, (0, 0))

    def test_pockets_on_all_four_edges(self):
        cases = [((0, 250), (-1, 0)), ((1000, 250), (1, 0)),
                 ((500, 0), (0, -1)), ((500, 500), (0, 1))]
        for pocket, direction in cases:
            with self.subTest(pocket=pocket):
                table = TableGeometry(self.table.inner_rect, [pocket])
                result = solve(table, [cue(500, 250)], direction)
                self.assertTrue(result.cue_scratch_hint)
                self.assertPoint(result.segments[0].end, pocket)

    def test_interior_pocket_does_not_open_a_wall(self):
        table = TableGeometry(self.table.inner_rect, [(500, 20)])
        result = solve(table, [cue(500, 250)], (0, -1), max_bounces=0)
        self.assertFalse(result.cue_scratch_hint)
        self.assertPoint(result.segments[0].end, (500, 10))

    def test_offset_table_coordinates(self):
        table = TableGeometry(Rect(100, 200, 1000, 500), [(600, 200)])
        result = solve(table, [cue(600, 450)], (0, -1))
        self.assertTrue(result.cue_scratch_hint)
        self.assertPoint(result.segments[0].end, (600, 200))

    def test_target_pocket_hint(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        target = red(500, 200)
        result = solve(table, [cue(500, 400), target], (0, -1))
        self.assertIs(result.target_ball, target)
        self.assertTrue(result.is_pocketed_hint)
        self.assertFalse(result.cue_scratch_hint)
        self.assertPoint(self.segments(result, "target_path")[0].end, (500, 0))

    def test_blocked_pocket_stops_target_at_other_ball(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        target = red(500, 300)
        result = solve(table, [red(500, 150, 15), target, cue(500, 450)], (0, -1))
        self.assertIs(result.target_ball, target)
        self.assertFalse(result.is_pocketed_hint)
        self.assertPoint(self.segments(result, "target_path")[0].end, (500, 175))

    def test_ball_before_pocket_blocks_cue_scratch(self):
        table = TableGeometry(self.table.inner_rect, [(500, 0)])
        target = red(500, 40)
        result = solve(table, [cue(500, 250), target], (0, -1))
        self.assertIs(result.target_ball, target)
        self.assertFalse(result.cue_scratch_hint)
        self.assertTrue(result.is_pocketed_hint)
        self.assertPoint(result.ghost_ball_pos, (500, 60))

    def test_different_radii_in_ray_circle_and_outgoing_wall(self):
        result = solve(self.table, [cue(100, 250, 5), red(300, 265, 20)], (1, 0))
        self.assertPoint(result.ghost_ball_pos, (280, 250))
        self.assertAlmostEqual(result.cut_angle_deg, math.degrees(math.acos(0.8)))
        self.assertPoint(self.segments(result, "target_path")[0].end, (300 + 215 * 4 / 3, 480))
        self.assertPoint(self.segments(result, "cue_deflection")[0].end, (352, 154))

    def test_deflection_is_clipped_by_another_ball(self):
        contact_x = 300 - math.sqrt(300)
        blocker = red(contact_x + 30, 200 - 30 * math.sqrt(3))
        target = red(300, 210)
        result = solve(self.table, [cue(100, 200), target, blocker], (1, 0))
        self.assertIs(result.target_ball, target)
        self.assertPoint(self.segments(result, "cue_deflection")[0].end,
                         (contact_x + 20, 200 - 20 * math.sqrt(3)))

    def test_deflection_is_clipped_by_wall(self):
        result = solve(self.table, [cue(100, 200), red(300, 210)], (1, 0),
                       deflection_line_length=1000)
        contact_x = 300 - math.sqrt(300)
        self.assertPoint(self.segments(result, "cue_deflection")[0].end,
                         (contact_x + 190 / math.sqrt(3), 10))

    def test_deflection_pocket_sets_scratch_hint(self):
        contact_x = 300 - math.sqrt(300)
        pocket = (contact_x + 200 / math.sqrt(3), 0)
        table = TableGeometry(self.table.inner_rect, [pocket])
        result = solve(table, [cue(100, 200), red(300, 210)], (1, 0),
                       deflection_line_length=300)
        self.assertTrue(result.cue_scratch_hint)
        self.assertFalse(result.is_pocketed_hint)
        self.assertPoint(self.segments(result, "cue_deflection")[0].end, pocket)

    def test_zero_deflection_length_disables_line(self):
        result = solve(self.table, [cue(100, 200), red(300, 210)], (1, 0),
                       deflection_line_length=0)
        self.assertFalse(self.segments(result, "cue_deflection"))

    def test_touching_approaching_contact_is_immediate(self):
        target = red(120, 250)
        result = solve(self.table, [cue(), target], (1, 0))
        self.assertIs(result.target_ball, target)
        self.assertPoint(result.ghost_ball_pos, (100, 250))
        self.assertFalse(self.segments(result, "cue_aim"))
        self.assertTrue(self.segments(result, "target_path"))

    def test_touching_separating_and_tangent_are_ignored(self):
        for target, direction in [(red(120, 250), (-1, 0)),
                                  (red(100, 270), (1, 0))]:
            with self.subTest(target=target):
                result = solve(self.table, [cue(), target], direction, max_bounces=0)
                self.assertIsNone(result.target_ball)

    def test_positive_distance_tangent_contact_has_no_target_motion(self):
        target = red(300, 270)
        result = solve(self.table, [cue(), target], (1, 0))
        self.assertIs(result.target_ball, target)
        self.assertAlmostEqual(result.cut_angle_deg, 90)
        self.assertPoint(result.ghost_ball_pos, (300, 250))
        self.assertFalse(self.segments(result, "target_path"))
        self.assertPoint(self.segments(result, "cue_deflection")[0].end, (420, 250))

    def test_overlapping_detections_do_not_loop(self):
        for target in [red(115, 250), red(100, 250), red(85, 250)]:
            with self.subTest(target=target):
                result = solve(self.table, [cue(), target], (1, 0), max_bounces=2)
                self.assertLessEqual(len(result.segments), 3)
                self.assertTrue(all(math.isfinite(v) for s in result.segments
                                    for p in (s.start, s.end) for v in p))
                if target.x == 115:
                    self.assertIs(result.target_ball, target)
                    self.assertPoint(result.ghost_ball_pos, (100, 250))
                elif target.x == 100:
                    self.assertIsNone(result.target_ball)

    def test_invalid_directions_are_rejected(self):
        for direction in [(0, 0), (math.nan, 1), (1, math.inf), (-math.inf, 0)]:
            with self.subTest(direction=direction):
                with self.assertRaises(ValueError):
                    solve(self.table, [cue()], direction)

    def test_extremely_large_and_small_finite_directions_are_normalized(self):
        for direction in [(1.7e308, 1.7e308), (1e-320, 1e-320), (1, 1)]:
            with self.subTest(direction=direction):
                result = solve(self.table, [cue(100, 100)], direction, max_bounces=0)
                self.assertPoint(result.segments[0].end, (490, 490))

    def test_missing_cue_returns_empty_solution(self):
        result = solve(self.table, [red(200, 250)], (1, 0))
        self.assertIsNone(result.cue_ball)
        self.assertEqual(result.segments, [])

    def test_invalid_options_and_geometry_are_rejected(self):
        for options in [{"max_bounces": -1}, {"max_bounces": 1.5},
                        {"pocket_hit_tolerance_px": -1},
                        {"pocket_hit_tolerance_px": math.inf},
                        {"deflection_line_length": -1},
                        {"deflection_line_length": math.nan}]:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    solve(self.table, [cue()], (1, 0), **options)
        for ball in [cue(radius=0), cue(radius=-2), cue(radius=300),
                     cue(math.nan, 250)]:
            with self.subTest(ball=ball):
                with self.assertRaises(ValueError):
                    solve(self.table, [ball], (1, 0))
        with self.assertRaises(ValueError):
            solve(TableGeometry(Rect(0, 0, 0, 500)), [cue()], (1, 0))

    def test_inputs_are_not_mutated(self):
        pockets = [(500, 0)]
        table = TableGeometry(self.table.inner_rect, pockets)
        balls = [cue(), red(300, 250)]
        original = list(balls)
        solve(table, balls, (1, 0))
        self.assertEqual(balls, original)
        self.assertEqual(pockets, [(500, 0)])

    def test_many_empty_table_rays_stay_finite_inside_inset_bounds(self):
        rng = random.Random(193)
        for _ in range(200):
            white = cue(rng.uniform(10, 990), rng.uniform(10, 490), rng.uniform(2, 9))
            direction = (rng.uniform(-1, 1), rng.uniform(-1, 1))
            result = solve(self.table, [white], direction, max_bounces=4)
            self.assertEqual(len(result.segments), 5)
            for segment in result.segments:
                for x, y in (segment.start, segment.end):
                    self.assertTrue(math.isfinite(x) and math.isfinite(y))
                    self.assertGreaterEqual(x, white.radius - 1e-7)
                    self.assertLessEqual(x, 1000 - white.radius + 1e-7)
                    self.assertGreaterEqual(y, white.radius - 1e-7)
                    self.assertLessEqual(y, 500 - white.radius + 1e-7)


if __name__ == "__main__":
    unittest.main()
