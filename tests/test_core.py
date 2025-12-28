import unittest
import numpy as np
import sys
import os
import torch

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.brain import Brain
from src.core.cortex import Cortex
from src.core.database import db
from src.config import Config

class TestCoreComponents(unittest.TestCase):
    def setUp(self):
        # Reset DB before each test
        db.nodes.data.clear()
        db.clusters.data.clear()
        db.nodes_to_clusters.data.clear()
        db.clusters_to_nodes.data.clear()
        db.node_manager_to_nodes.data.clear()
        
        self.brain = Brain()

    def test_brain_initialization(self):
        self.assertEqual(self.brain.timestep, 0)
        self.assertEqual(len(self.brain.cortices), 0)

    def test_add_cortex(self):
        # Mock Autoencoder (can be None for this test)
        cortex = self.brain.add_cortex("Visual", None)
        self.assertIsInstance(cortex, Cortex)
        self.assertIn("Visual", self.brain.cortices)
        self.assertEqual(self.brain.get_cortex("Visual"), cortex)

    def test_node_manager_add_node(self):
        cortex = self.brain.add_cortex("TestCortex", None)
        manager = cortex.node_manager
        
        # Fake encoding
        encoding = np.random.rand(128).astype(np.float32)
        
        # First input should create a node
        cluster = manager.receive_encoding(encoding, learn=True)
        
        self.assertEqual(len(manager.nodes), 1)
        self.assertIsNotNone(cluster)
        self.assertEqual(manager.nodes[0].last_encoding.shape, (128,))

    def test_database_integration(self):
        cortex = self.brain.add_cortex("DB_Test_Cortex", None)
        manager = cortex.node_manager
        encoding = np.zeros(128, dtype=np.float32)
        
        # Add node via manager
        cluster = manager.receive_encoding(encoding, learn=True)
        node = manager.nodes[0]
        
        # Check DB
        self.assertIn(node.name, db.nodes.data)
        self.assertIn(cluster.name, db.clusters.data)
        
        # Check Relationships
        self.assertTrue(db.nodes_to_clusters.is_related(node, cluster))
        self.assertTrue(db.clusters_to_nodes.is_related(cluster, node))

    def test_cdz_basic_packet(self):
        # Create two cortices and link them via CDZ
        c1 = self.brain.add_cortex("C1", None)
        c2 = self.brain.add_cortex("C2", None)
        
        enc1 = np.random.rand(128).astype(np.float32)
        enc2 = np.random.rand(128).astype(np.float32)
        
        # Fire C1
        clust1 = c1.receive_sensory_input(enc1, learn=True)
        # Fire C2
        clust2 = c2.receive_sensory_input(enc2, learn=True)
        
        # Manually trigger CDZ update (simulate Hebbian learning)
        
        self.brain.cdz.update_competitive(clust1, clust2)
        
        # Check correlation
        self.assertIn(clust1.name, self.brain.cdz.correlations)
        conn = self.brain.cdz.correlations[clust1.name]
        self.assertIn(clust2.name, conn.connections)
        self.assertGreater(conn.connections[clust2.name], 0)

if __name__ == '__main__':
    unittest.main()
