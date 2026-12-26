import unittest
from unittest import mock

from worker_loading import load_worker

worker = load_worker("marklab_sbi_neural_estimators_worker")


class NeuralSbiVersionTests(unittest.TestCase):
    def test_pinned_torch_distribution_accepts_platform_build_label(self):
        with (
            mock.patch.object(worker.torch, "__version__", "2.13.0+cu130"),
            mock.patch.object(worker, "version", return_value="2.13.0"),
        ):
            worker.validate_backend_versions()

    def test_torch_release_drift_is_rejected(self):
        with (
            mock.patch.object(worker.torch, "__version__", "2.12.0+cu130"),
            mock.patch.object(worker, "version", return_value="2.12.0"),
            self.assertRaisesRegex(worker.ContractError, "backend version drift"),
        ):
            worker.validate_backend_versions()


if __name__ == "__main__":
    unittest.main()
