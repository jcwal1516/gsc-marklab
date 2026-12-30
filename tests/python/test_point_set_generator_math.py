import math
import unittest

from scipy.stats import norm, poisson

from worker_loading import load_worker

EPSILON = 1e-4
WINDOW = [-200.0, 800.0, 50.0, 250.0]


def pattern(points, split="train"):
    return {"split": split, "window": WINDOW, "context": [0.0], "points": points}


def logit_coordinate(value, low, high):
    """The flow's coordinate map: position in the window, held inside [epsilon, 1 - epsilon]."""
    unit = min(max((value - low) / (high - low), EPSILON), 1.0 - EPSILON)
    return math.log(unit / (1.0 - unit))


def log_density(value, low, high, mean, variance):
    """Change of variables with the map's slope taken numerically instead of from its formula."""
    edge = EPSILON * (high - low)
    inside = min(max(value, low + edge), high - edge)
    # At a clip bound the map has a slope only toward the interior, so the difference is one-sided.
    left = max(inside - 1e-4 * edge, low + edge)
    right = min(inside + 1e-4 * edge, high - edge)
    slope = (logit_coordinate(right, low, high) - logit_coordinate(left, low, high)) / (
        right - left
    )
    return norm.logpdf(
        logit_coordinate(value, low, high), mean, math.sqrt(variance)
    ) + math.log(slope)


class PointSetGeneratorMathTest(unittest.TestCase):
    def test_log_likelihood_is_the_change_of_variables_density_up_to_the_window_edge(
        self,
    ):
        worker = load_worker("marklab_scipy_point_set_generators_worker")
        train = [
            pattern([[-50.0, 90.0], [300.0, 160.0], [610.0, 200.0]]),
            pattern([[120.0, 75.0], [420.0, 220.0]]),
        ]
        request = {
            "patterns": train,
            "flow": {"boundary_epsilon": EPSILON, "variance_floor": 0.01},
        }
        flow = worker.Flow(request, train)
        means = flow.coefficients[0]
        for points in (
            [[250.0, 120.0], [-40.0, 230.0]],
            [[-200.0, 120.0], [-40.0, 230.0]],
            [[800.0, 250.0], [-200.0, 50.0]],
        ):
            with self.subTest(points=points):
                expected = poisson.logpmf(len(points), 2.5) + sum(
                    log_density(
                        point[axis], *WINDOW[2 * axis : 2 * axis + 2], mean, var
                    )
                    for point in points
                    for axis, (mean, var) in enumerate(
                        zip(means, flow.variances, strict=True)
                    )
                )
                self.assertAlmostEqual(
                    flow.log_likelihood(pattern(points, "test")), expected, places=3
                )


if __name__ == "__main__":
    unittest.main()
