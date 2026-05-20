#!/usr/bin/env python
"""
Inference Test for Book-Turning LEWM Model
Loads the best model and tests prediction on validation samples.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import h5py
import numpy as np
import sys, os, json
from torchvision import transforms as T

# Import model from training script
sys.path.insert(0, os.getcwd())
from train_book_turning import SimpleLEWM, BookTurningDataset

def main():
    device = torch.device('cuda:0')
    
    # Load config from best model
    model_path = '/home/bjtc/workspace/le-wm/book_turning_results/best_model.pt'
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    
    args = checkpoint['args']
    print(f"Model config: seq_len={args['seq_len']}, embed_dim={args['embed_dim']}, "
          f"num_layers={args['num_layers']}, num_heads={args['num_heads']}")
    print(f"Trained epoch: {checkpoint['epoch']}, val_sim: {checkpoint['val_sim']:.4f}")
    
    # Create model and load weights
    model = SimpleLEWM(
        seq_len=args['seq_len'],
        embed_dim=args['embed_dim'],
        num_actions=3,
        num_heads=args['num_heads'],
        num_layers=args['num_layers'],
        state_dim=4,
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully!")
    
    # Load a sample from dataset
    data_path = args['data']
    transform = T.Compose([
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    dataset = BookTurningDataset(data_path, seq_len=args['seq_len'], transform=transform)
    
    # Test on 5 random samples
    action_names = {0: 'UP (翻上一页)', 1: 'DOWN (翻下一页)', 2: 'STAY (不变)'}
    
    print(f"\n{'='*60}")
    print("Inference Test Results")
    print(f"{'='*60}")
    
    correct = 0
    total = 5
    
    for sample_idx in [100, 300, 500, 700, 900]:
        if sample_idx >= len(dataset):
            continue
        
        sample = dataset[sample_idx]
        
        # Prepare inputs
        pixels = sample['pixels'].unsqueeze(0).to(device)  # [1, seq_len, 3, H, W]
        action = sample['action'].unsqueeze(0).to(device)  # [1]
        state = sample['state'].unsqueeze(0).to(device)    # [1, 4]
        target = sample['target'].unsqueeze(0).to(device)  # [1, 3, H, W]
        
        # Forward pass
        with torch.no_grad():
            pred_embed = model(pixels, action, state)  # [1, embed_dim]
            target_embed = model.encode_target(target)  # [1, embed_dim]
            
            pred_embed = F.normalize(pred_embed, dim=-1)
            target_embed = F.normalize(target_embed, dim=-1)
            
            cosine_sim = (pred_embed * target_embed).sum(dim=-1).item()
        
        true_action = sample['action'].item()
        
        print(f"\nSample {sample_idx}:")
        print(f"  Input: {args['seq_len']} frames, action={action_names.get(true_action, true_action)}")
        print(f"  Predicted embedding cosine similarity: {cosine_sim:.4f}")
        print(f"  Embedding norm: pred={pred_embed.norm().item():.4f}, target={target_embed.norm().item():.4f}")
        
        # Simple accuracy check: if cosine_sim > 0.95, consider it correct
        if cosine_sim > 0.95:
            correct += 1
            print(f"  Result: PASS (similarity > 0.95)")
        else:
            print(f"  Result: NEEDS IMPROVEMENT")
    
    print(f"\n{'='*60}")
    print(f"Summary: {correct}/{total} samples with cosine_sim > 0.95")
    print(f"{'='*60}")
    
    # Test action embedding
    print(f"\nAction embedding test:")
    for a in range(3):
        act_tensor = torch.tensor([a]).to(device)
        act_embed = model.action_embed(act_tensor)
        print(f"  Action {a} ({action_names[a]}): embedding norm = {act_embed.norm().item():.4f}")
    
    # GPU memory check
    print(f"\nGPU memory: {torch.cuda.memory_allocated(device)/1e6:.1f} MB allocated")
    print(f"GPU memory: {torch.cuda.max_memory_allocated(device)/1e6:.1f} MB max allocated")
    
    print("\nInference test completed successfully!")

if __name__ == '__main__':
    main()
