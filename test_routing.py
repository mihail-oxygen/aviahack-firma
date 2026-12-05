import math
import unittest

from routing import Grid, Limits, plan, validate


def grid(elevations):
    rows, cols = len(elevations), len(elevations[0])
    return Grid(elevations,
                [[c * 100.0 for c in range(cols)] for _ in range(rows)],
                [[r * 100.0 for _ in range(cols)] for r in range(rows)])


class RoutingTests(unittest.TestCase):
    def test_astar_matches_dijkstra_and_avoids_ridge(self):
        terrain = grid([[0, 0, 0, 0, 0],
                        [0, 500, 500, 500, 0],
                        [0, 0, 0, 0, 0]])
        limits = Limits(50, 150, 200, 50)
        a = plan(terrain, (1, 0), (1, 4), limits)
        d = plan(terrain, (1, 0), (1, 4), limits, algorithm="dijkstra")
        self.assertAlmostEqual(a.length_m, d.length_m)
        self.assertTrue(all(terrain.elevation_m[round(y / 100)][round(x / 100)] == 0
                            for x, y, _ in a.points))

    def test_missing_data_blocks_route(self):
        terrain = grid([[0, None, 0]])
        with self.assertRaisesRegex(ValueError, "No route"):
            plan(terrain, (0, 0), (0, 2), Limits(50, 100, 150, 50))

    def test_climb_gradient_changes_feasibility(self):
        terrain = grid([[0, 0, 100]])
        with self.assertRaisesRegex(ValueError, "No route"):
            plan(terrain, (0, 0), (0, 2), Limits(50, 100, 250, 50,
                                                max_climb_gradient=0.1))

    def test_native_dem_validation_catches_hidden_obstacle(self):
        terrain = grid([[0, 0, 0]])
        limits = Limits(50, 100, 150, 50)
        route = plan(terrain, (0, 0), (0, 2), limits)
        def original_dem(x, y):
            return 100 if 90 <= x <= 110 else 0
        with self.assertRaisesRegex(ValueError, "Terrain clearance"):
            validate(terrain, route, limits, original_dem, sample_spacing_m=10)


if __name__ == "__main__":
    unittest.main()
