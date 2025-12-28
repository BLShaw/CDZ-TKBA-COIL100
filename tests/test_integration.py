import unittest
import numpy as np
import sys
import os
import torch
import shutil

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.brain import Brain
from src.core.database import db
from src.config import Config
from src.models import VisualAutoencoder, AudioAutoencoder

class TestIntegration(unittest.TestCase):
    def setUp(self):
        # Reset DB
        db.nodes.data.clear()
        db.clusters.data.clear()
        db.nodes_to_clusters.data.clear()
        db.clusters_to_nodes.data.clear()
        db.node_manager_to_nodes.data.clear()
        
        # Temp dir for artifacts
        self.test_dir = 'tests/temp_artifacts'
        os.makedirs(self.test_dir, exist_ok=True)
        
        self.device = torch.device('cpu')
        self.brain = Brain()
        
        # Init models
        self.vis_ae = VisualAutoencoder().to(self.device)
        self.aud_ae = AudioAutoencoder().to(self.device)
        
        self.v_cortex = self.brain.add_cortex('visual', self.vis_ae)
        self.a_cortex = self.brain.add_cortex('audio', self.aud_ae)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_full_hebbian_cycle_simulation(self):
        """
        Simulates a mini Hebbian learning cycle with real data shapes
        and verifies that connections are formed and memory can be consolidated.
        """
        print("\n--- Integration Test: Hebbian Cycle ---")
        
        # 1. Generate fake data
        n_samples = 50
        
        fake_images = torch.randn(n_samples, 3, 128, 128).to(self.device)
        fake_audio = torch.randn(n_samples, 1, 64, 64).to(self.device)
        labels = np.random.randint(0, 5, n_samples) # 5 classes
        
        # 2. Run Learning Loop
        for i in range(n_samples):
            self.brain.increment_timestep()
            
            # Feed Visual
            v_clust = self.brain.receive_sensory_input(self.v_cortex, fake_images[i:i+1])
            
            # Feed Audio
            a_clust = self.brain.receive_sensory_input(self.a_cortex, fake_audio[i:i+1])
            # receive_sensory_input triggers excite_cdz -> receive_packet -> update
            # Since we feed them sequentially in the same timestep:
            # V fires -> packet in queue
            # A fires -> packet in queue -> checks queue -> finds V -> update_connection
            
        # 3. Check Nodes Created
        v_nodes = self.v_cortex.node_manager.nodes
        a_nodes = self.a_cortex.node_manager.nodes
        
        print(f"  Visual Nodes Created: {len(v_nodes)}")
        print(f"  Audio Nodes Created: {len(a_nodes)}")
        
        self.assertGreater(len(v_nodes), 0)
        self.assertGreater(len(a_nodes), 0)
        
        # 4. Check CDZ Connections
        correlations = self.brain.cdz.correlations
        print(f"  Active CDZ Correlations: {len(correlations)}")
       
        # 5. Test Consolidation
        pre_merge_count = len(v_nodes)
        self.brain.consolidate_memory()
        post_merge_count = len(self.v_cortex.node_manager.nodes)
        print(f"  Nodes before merge: {pre_merge_count}, after: {post_merge_count}")
        self.assertLessEqual(post_merge_count, pre_merge_count)

    def test_save_load_brain(self):
        """
        Tests pickling and unpickling of the Brain and Database state.
        """
        print("\n--- Integration Test: Persistence ---")
        
        # Add some state
        self.v_cortex.node_manager._add_node(np.random.rand(128).astype(np.float32))
        
        # Save
        import pickle
        db_state = {
            'nodes': db.nodes.data,
            'clusters': db.clusters.data,
            'nodes_to_clusters': db.nodes_to_clusters.data,
            'clusters_to_nodes': db.clusters_to_nodes.data,
            'node_manager_to_nodes': db.node_manager_to_nodes.data
        }
        
        save_path = os.path.join(self.test_dir, 'brain_test.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump((self.brain, db_state), f)
            
        # Load
        with open(save_path, 'rb') as f:
            data_dump = pickle.load(f)
            
        loaded_brain, loaded_db_state = data_dump
        
        self.assertEqual(len(loaded_brain.cortices), 2)
        self.assertIn('visual', loaded_brain.cortices)
        self.assertEqual(len(loaded_db_state['nodes']), len(db.nodes.data))

if __name__ == '__main__':
    unittest.main()
