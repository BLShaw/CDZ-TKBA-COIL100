import numpy as np
import torch
from src.core.node_manager import NodeManager
from src.core.database import db
from src.config import Config

class Cortex:
    def __init__(self, brain, name, autoencoder):
        self.name = name
        self.autoencoder = autoencoder
        self.brain = brain

        self.node_manager = NodeManager(self)
        db.node_manager_to_nodes.add(self.node_manager, [], [])
        
        if 'visual' in name.lower():
            l2_sig = Config.TKBA_VISUAL_SIGMA
            l2_vig = Config.TKBA_VISUAL_VIGILANCE_L2
        else:
            l2_sig = Config.TKBA_AUDIO_SIGMA
            l2_vig = Config.TKBA_AUDIO_VIGILANCE_L2
            
        self.l2_manager = NodeManager(self, name=f"{name}_L2", sigma=l2_sig, vigilance=l2_vig)
        db.node_manager_to_nodes.add(self.l2_manager, [], [])

    @property
    def cdz(self):
        return self.brain.cdz

    @property
    def timestep(self):
        return self.brain.timestep

    def receive_sensory_input(self, data, learn=True):
        encoding = None
        
        if isinstance(data, torch.Tensor):
            if hasattr(self.autoencoder, 'get_encoding'):
                with torch.no_grad():
                    device = next(self.autoencoder.parameters()).device
                    if data.device != device:
                        data = data.to(device)
                        
                    encoded_tensor = self.autoencoder.get_encoding(data)
                    encoding = encoded_tensor.cpu().numpy().flatten()
            else:
                encoding = data.cpu().numpy().flatten()
                
        elif isinstance(data, np.ndarray):
            encoding = data.flatten()
            
        else:
            raise ValueError(f"Unsupported data type for cortex input: {type(data)}")

        strongest_cluster = self.node_manager.receive_encoding(encoding, learn=learn)
        l1_node = self.node_manager.last_fired_node
        
        _ = self.l2_manager.receive_encoding(encoding, learn=learn)
        l2_node = self.l2_manager.last_fired_node
        
        if learn and l1_node and l2_node:
            l1_node.parent_node = l2_node
            
        return strongest_cluster

    def cleanup(self, delete_new_items=False):
        self.node_manager.cleanup(delete_new_items=delete_new_items)
        self.l2_manager.cleanup(delete_new_items=delete_new_items)

    def consolidate(self):
        self.node_manager.merge_similar_nodes()
        self.l2_manager.merge_similar_nodes()

    def dream(self, num_dreams=1):
        if self.autoencoder is None:
            return

        nodes = self.node_manager.nodes
        if not nodes:
            return

        for _ in range(num_dreams):
            idx = np.random.randint(0, len(nodes))
            node = nodes[idx]
            
            with torch.no_grad():
                latent = torch.from_numpy(node.position).float().unsqueeze(0)
                if hasattr(self.autoencoder, 'decode'):
                    sensory_reconstruction = self.autoencoder.decode(latent)
                    
                    self.receive_sensory_input(sensory_reconstruction, learn=True)

    def create_new_nodes(self):
        self.node_manager.create_new_nodes()
        self.l2_manager.create_new_nodes()
