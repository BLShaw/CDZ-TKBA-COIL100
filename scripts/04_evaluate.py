import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score, homogeneity_score, completeness_score, confusion_matrix
from collections import Counter

def plot_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap='Blues', fmt='d')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(filename)
    plt.close()

def evaluate():
    print("=== Step 4: Evaluation ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    enc_dir = 'data/encodings'
    plots_dir = 'data/plots'
    os.makedirs(plots_dir, exist_ok=True)
    
    X_v_train = np.load(os.path.join(enc_dir, 'visual_train_encodings.npy'))
    y_v_train = np.load(os.path.join(enc_dir, 'visual_train_labels.npy'))
    X_v_test = np.load(os.path.join(enc_dir, 'visual_test_encodings.npy'))
    y_v_test = np.load(os.path.join(enc_dir, 'visual_test_labels.npy'))
    
    has_audio = os.path.exists(os.path.join(enc_dir, 'audio_train_encodings.npy'))
    if has_audio:
        X_a_train = np.load(os.path.join(enc_dir, 'audio_train_encodings.npy'))
        y_a_train = np.load(os.path.join(enc_dir, 'audio_train_labels.npy'))
        X_a_test = np.load(os.path.join(enc_dir, 'audio_test_encodings.npy'))
        y_a_test = np.load(os.path.join(enc_dir, 'audio_test_labels.npy'))

    print("\n--- Supervised Baseline (Linear Probe) ---")
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(X_v_train, y_v_train)
    preds = clf.predict(X_v_test)
    print(f"Visual Supervised Accuracy: {accuracy_score(y_v_test, preds):.4f}")
    
    if has_audio:
        clf_a = LogisticRegression(max_iter=1000, n_jobs=-1)
        clf_a.fit(X_a_train, y_a_train)
        preds_a = clf_a.predict(X_a_test)
        print(f"Audio Supervised Accuracy:  {accuracy_score(y_a_test, preds_a):.4f}")

    print("\n--- Unsupervised Evaluation (Brain Clusters) ---")
    if not os.path.exists('data/brain.pkl'):
        print("Brain state not found. Skipping.")
        return

    from src.core.database import db
    with open('data/brain.pkl', 'rb') as f:
        data_dump = pickle.load(f)
        
    if isinstance(data_dump, tuple):
        brain, db_state = data_dump
        db.nodes.data = db_state['nodes']
        db.clusters.data = db_state['clusters']
        db.nodes_to_clusters.data = db_state['nodes_to_clusters']
        db.clusters_to_nodes.data = db_state['clusters_to_nodes']
        db.node_manager_to_nodes.data = db_state['node_manager_to_nodes']
    else:
        brain = data_dump

    def analyze_cortex(cortex, encodings, labels, name):
        print(f"\nAnalyzing {name} Cortex...")
        if not cortex.node_manager.nodes:
            print(f"  No nodes found.")
            return

        sample_cluster_ids = []
        cluster_labels_map = {} 
        
        cluster_name_to_id = {}
        next_id = 0
        
        unassigned_count = 0
        
        print(f"  Manager: {cortex.node_manager.name}")
        if cortex.node_manager.nodes:
             vigs = [n.vigilance for n in cortex.node_manager.nodes[:5]]
             print(f"  Sample Vigilances: {vigs}")

        for i in range(len(encodings)):
            cluster = cortex.receive_sensory_input(encodings[i], learn=False)
            
            if cluster:
                c_name = cluster.name
                if c_name not in cluster_name_to_id:
                    cluster_name_to_id[c_name] = next_id
                    next_id += 1
                
                c_id = cluster_name_to_id[c_name]
                sample_cluster_ids.append(c_id)
                
                if c_id not in cluster_labels_map:
                    cluster_labels_map[c_id] = []
                cluster_labels_map[c_id].append(labels[i])
            else:
                sample_cluster_ids.append(-1) 
                unassigned_count += 1
        
        print(f"  Unassigned Samples: {unassigned_count} ({unassigned_count/len(encodings)*100:.1f}%)")

        y_pred = []
        mapped_cluster_to_label = {}
        
        for c_id, true_lbls in cluster_labels_map.items():
            if not true_lbls: continue
            most_common = Counter(true_lbls).most_common(1)[0][0]
            mapped_cluster_to_label[c_id] = most_common
            
        for i, c_id in enumerate(sample_cluster_ids):
            if c_id != -1 and c_id in mapped_cluster_to_label:
                y_pred.append(mapped_cluster_to_label[c_id])
            else:
                y_pred.append(-1) 
                
        y_pred = np.array(y_pred)
        
        acc = accuracy_score(labels, y_pred)
        ari = adjusted_rand_score(labels, sample_cluster_ids)
        nmi = normalized_mutual_info_score(labels, sample_cluster_ids)
        homog = homogeneity_score(labels, sample_cluster_ids)
        compl = completeness_score(labels, sample_cluster_ids)
        
        print(f"  Accuracy (Purity):      {acc:.4f}")
        print(f"  Adjusted Rand Index:    {ari:.4f}")
        print(f"  Norm. Mutual Info:      {nmi:.4f}")
        print(f"  Homogeneity (Purity):   {homog:.4f} (Do clusters contain only one class?)")
        print(f"  Completeness:           {compl:.4f} (Are classes put in one cluster?)")
        print(f"  Active Clusters:        {len(cluster_name_to_id)}")
        
        sizes = [len(lbls) for lbls in cluster_labels_map.values()]
        if sizes:
            print(f"  Cluster Sizes: Min={min(sizes)}, Max={max(sizes)}, Avg={np.mean(sizes):.1f}")
            total_samples = len(encodings)
            super_clusters = [s for s in sizes if s > total_samples * 0.1]
            if super_clusters:
                print(f"  WARNING: {len(super_clusters)} Super-Clusters found (>10% of data). Dominant!")

        top_classes = [x[0] for x in Counter(labels).most_common(20)]
        mask = np.isin(labels, top_classes)
        
        if np.any(mask):
            plot_confusion_matrix(labels[mask], y_pred[mask], f'{name} Cortex Confusion Matrix (Top 20)', os.path.join(plots_dir, f'{name}_confusion.png'))
            print(f"  Saved confusion matrix to {plots_dir}/{name}_confusion.png")

    v_cortex = brain.get_cortex('visual')
    analyze_cortex(v_cortex, X_v_test, y_v_test, 'visual')

    if has_audio:
        a_cortex = brain.get_cortex('audio')
        analyze_cortex(a_cortex, X_a_test, y_a_test, 'audio')

if __name__ == "__main__":
    evaluate()
