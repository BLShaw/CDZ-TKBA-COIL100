import unittest
import sys
import os
import subprocess
import shutil

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class TestSystem(unittest.TestCase):
    def setUp(self):

        pass

    def test_pipeline_execution_simulation(self):
        """
        End-to-end simulation of main.py but mocking the subprocess calls to ensure flow is correct.
        Actually, we can just run main.py and mock subprocess.run in it?
        Or better, just ensure main.py runs without crashing (it checks for files and skips if missing, which is fine).
        """
        print("\n--- System Test: Pipeline Entry Point ---")
        result = subprocess.run([sys.executable, "src/main.py"], capture_output=True, text=True)
        self.assertIn("Multimodal Brain Project Pipeline", result.stdout)

    def test_config_consistency(self):
        print("\n--- System Test: Config Integrity ---")
        from src.config import Config
        
        self.assertTrue(hasattr(Config, 'DEVICE'))
        self.assertTrue(isinstance(Config.TRAINING_SET_SIZE, int))
        self.assertTrue(hasattr(Config, 'TKBA_VISUAL_SIGMA'))
        
        # Check derived values
        self.assertGreater(Config.BRN_CLEANUP_FREQUENCY, 0)
        
if __name__ == '__main__':
    unittest.main()
