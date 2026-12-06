"""Basic repeatability and requirement checks for the analysis pipeline."""
import unittest
from analysis.pipeline import run_pipeline

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_pipeline()

    def test_filter_is_explicit_and_pending_approval(self):
        self.assertEqual(self.result['filter']['column'], 'school')
        self.assertEqual(self.result['filter']['value'], 'GP')
        self.assertIn('approval required', self.result['filter']['status'])

    def test_required_outputs_exist(self):
        self.assertEqual(len(self.result['graph_files']), 3)
        self.assertEqual(len(self.result['animation_files']), 2)

    def test_statistics_and_groups_exist(self):
        self.assertGreaterEqual(len(self.result['statistics']), 2)
        self.assertGreaterEqual(len(self.result['metrics']['group_results']), 2)
        self.assertGreater(self.result['model']['test_records'], 0)

if __name__ == '__main__':
    unittest.main()
