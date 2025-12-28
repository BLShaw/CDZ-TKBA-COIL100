import numpy as np
import torch
from src.core.node import Node
from src.core.cluster import Cluster
from src.core.database import db
from src.config import Config
from src.core.core_utils import name_generator
from src.core.tkba_utils import cim, cim_torch

class NodeManager:
    def __init__(self, cortex, name=None, sigma=None, vigilance=None):
        self.cortex = cortex
        self.name = name_generator(cortex, name)
        self.last_fired_node = None
        self.nn_index = None
        
        self.sigma = sigma
        self.vigilance = vigilance
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tensor_cache = None

    @property
    def nodes(self):
        return db.get_node_managers_nodes(self)

    def build_nrnd_index(self):
        pass

    def _rebuild_tensor_cache(self):
        nodes = self.nodes
        if not nodes:
            self.tensor_cache = torch.empty((0, 0)).to(self.device)
            return
            
        positions = np.array([n.position for n in nodes], dtype=np.float32)
        self.tensor_cache = torch.from_numpy(positions).to(self.device)

    def receive_encoding(self, encoding, learn=True):
        if self.sigma is not None and self.vigilance is not None:
             sigma = self.sigma
             default_vigilance = self.vigilance
        elif 'visual' in self.cortex.name.lower():
            sigma = Config.TKBA_VISUAL_SIGMA
            default_vigilance = Config.TKBA_VISUAL_VIGILANCE
        else:
            sigma = Config.TKBA_AUDIO_SIGMA
            default_vigilance = Config.TKBA_AUDIO_VIGILANCE

        if not self.nodes:
            self._add_node(encoding, default_vigilance)
            new_node = self.nodes[-1]
            new_node.last_encoding = encoding
            cluster = new_node.get_strongest_cluster()
            cluster.excite_cdz(1.0, new_node, learn=learn)
            return cluster

        if self.tensor_cache is None or self.tensor_cache.shape[0] != len(self.nodes):
            self._rebuild_tensor_cache()

        enc_tensor = torch.from_numpy(encoding).float().to(self.device).unsqueeze(0)
        
        dists = cim_torch(enc_tensor, self.tensor_cache, sigma)
        
        min_dist, winner_idx = torch.min(dists, dim=0)
        min_dist = min_dist.item()
        winner_idx = winner_idx.item()
        
        winner_node = self.nodes[winner_idx]
        winner_node.last_encoding = encoding
        self.last_fired_node = winner_node
        
        node_vigilance = getattr(winner_node, 'vigilance', default_vigilance)
        
        if min_dist <= node_vigilance:
            if learn:
                winner_node.learn(encoding)
                self.tensor_cache[winner_idx] = torch.from_numpy(winner_node.position).float().to(self.device)

            strongest_cluster = winner_node.get_strongest_cluster()
            strength = 1.0 
            strongest_cluster.excite_cdz(strength, winner_node, learn=learn)
            return strongest_cluster
            
        else:
            if learn and len(self.nodes) < Config.MAX_NODES:
                new_node, new_cluster = self._add_node(encoding, default_vigilance)
                new_node.last_encoding = encoding
                self.last_fired_node = new_node
                
                new_cluster.excite_cdz(1.0, new_node, learn=learn)
                return new_cluster
            else:
                if learn:
                    winner_node.learn(encoding)
                    self.tensor_cache[winner_idx] = torch.from_numpy(winner_node.position).float().to(self.device)
                
                strongest_cluster = winner_node.get_strongest_cluster()
                strongest_cluster.excite_cdz(1.0, winner_node, learn=learn)
                return strongest_cluster

    def receive_feedback_packet(self, packet):
        if self.last_fired_node:
            self.last_fired_node.receive_feedback_packet(packet)

    def cleanup(self, delete_new_items=False):
        self._delete_underutilized_items()
        if delete_new_items:
            self._delete_new_items()
        
        self.tensor_cache = None
            
    def merge_similar_nodes(self, threshold=None):
        if threshold is None:
            threshold = Config.MERGE_THRESHOLD

        self._rebuild_tensor_cache()
        if self.tensor_cache.shape[0] < 2: return

        nodes = self.nodes[:]
        
        if self.sigma is not None:
            sigma = self.sigma
        elif 'visual' in self.cortex.name.lower():
            sigma = Config.TKBA_VISUAL_SIGMA
        else:
            sigma = Config.TKBA_AUDIO_SIGMA

        positions = np.array([n.position for n in nodes])
        merged_indices = set()
        
        for i in range(len(nodes)):
            if i in merged_indices: continue
            node_a = nodes[i]
            
            for j in range(i + 1, len(nodes)):
                if j in merged_indices: continue
                node_b = nodes[j]
                
                d = cim(node_a.position, node_b.position.reshape(1, -1), sigma)[0]
                
                if d < threshold:
                    new_pos = (node_a.position + node_b.position) / 2.0
                    node_a.position = new_pos
                    db.delete_node(node_b)
                    merged_indices.add(j)

        self.tensor_cache = None

    def create_new_nodes(self):
        
        if len(self.nodes) >= Config.MAX_NODES:
            return

        num_nodes_added = 0
        sorted_nodes = sorted(self.nodes, key=lambda node: node.correlation_variance(), reverse=True)

        for node in sorted_nodes:
            if num_nodes_added >= Config.NODE_SPLIT_MAX_QTY: break
            if node.is_new() or node.is_underutilized(): continue
            
            if node.correlation_variance() > Config.NODE_SPLIT_MAX_CORRELATION_VARIANCE:
                clusters, strengths, positions, counts = db.get_nodes_clusters(node, include_all=True)
                
                if self.vigilance is not None:
                    default_vigilance = self.vigilance
                elif 'visual' in self.cortex.name.lower():
                    default_vigilance = Config.TKBA_VISUAL_VIGILANCE
                else:
                    default_vigilance = Config.TKBA_AUDIO_VIGILANCE

                created = False
                for idx, cluster in enumerate(clusters):
                    if counts[idx] > 3:
                        new_node, _ = self._add_node(positions[idx], default_vigilance)
                        created = True
                        num_nodes_added += 1
                
                if created:
                    node.teardown()
                    num_nodes_added -= 1

    def _delete_underutilized_items(self):
        for node in self.nodes[:]:
            if node.is_underutilized():
                node.teardown()

    def _delete_new_items(self):
        for node in self.nodes[:]:
            if node.is_new():
                node.teardown()

    def _add_node(self, position, vigilance=0.85):
        new_node = Node(self.cortex, self, position, vigilance=vigilance)
        new_cluster = Cluster(self.cortex, 'c_' + new_node.name)
        db.add_node(new_node, new_cluster)
        
        if self.tensor_cache is not None:
             pos_tensor = torch.from_numpy(position).float().to(self.device).unsqueeze(0)
             self.tensor_cache = torch.cat((self.tensor_cache, pos_tensor), dim=0)
             
        return new_node, new_cluster
