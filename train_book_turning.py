#!/usr/bin/env python
"""
LEWM Book-Turning Model - Minimal Training Script
"""

import os
import sys
import json
import math
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from pathlib import Path
import argparse
import time


class BookTurningDataset(Dataset):
    def __init__(self, h5_path, seq_len=4, transform=None):
        self.seq_len = seq_len
        self.transform = transform
        
        with h5py.File(h5_path, 'r') as f:
            self.pixels = f['pixels'][:]  # [N, H, W, 3]
            self.actions_raw = f['action'][:]  # [N, 2]
            self.states = f['state'][:]  # [N, 4]
            self.ep_len = f['ep_len'][()]
            self.ep_offset = f['ep_offset'][()]
        
        # Convert continuous 2D actions to discrete 3-class
        self.actions = np.zeros(len(self.actions_raw), dtype=np.int64)
        for i in range(len(self.actions_raw)):
            a = self.actions_raw[i][0]
            if a > 0.5:
                self.actions[i] = 1  # down
            elif a < -0.5:
                self.actions[i] = 0  # up
            else:
                self.actions[i] = 2  # stay
        
        # Build valid indices
        self.indices = []
        for ep_idx in range(len(self.ep_len)):
            ep_start = self.ep_offset[ep_idx]
            ep_length = self.ep_len[ep_idx]
            for i in range(ep_start, ep_start + ep_length - seq_len - 1):
                self.indices.append(i)
        
        print(f"Dataset: {len(self.indices)} valid samples from {len(self.pixels)} frames")
        print(f"Action distribution: up={np.sum(self.actions==0)}, down={np.sum(self.actions==1)}, stay={np.sum(self.actions==2)}")
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        start_idx = self.indices[idx]
        
        # Get sequence of frames [seq_len, H, W, 3]
        frames = self.pixels[start_idx:start_idx + self.seq_len]
        action = self.actions[start_idx + self.seq_len - 1]
        state = self.states[start_idx + self.seq_len - 1]
        target_frame = self.pixels[start_idx + self.seq_len]
        
        # Convert to tensors and permute to [C, H, W]
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0  # [seq_len, 3, H, W]
        target = torch.from_numpy(target_frame).permute(2, 0, 1).float() / 255.0  # [3, H, W]
        
        # Apply transform
        if self.transform is not None:
            frames = torch.stack([self.transform(f) for f in frames])
            target = self.transform(target)
        
        return {
            'pixels': frames,
            'action': torch.tensor(action, dtype=torch.long),
            'state': torch.from_numpy(state).float(),
            'target': target,
        }


class SimpleLEWM(nn.Module):
    def __init__(self, seq_len=4, embed_dim=512, num_actions=3, 
                 num_heads=8, num_layers=4, state_dim=4):
        super().__init__()
        
        self.seq_len = seq_len
        self.embed_dim = embed_dim
        
        # Image encoder
        from torchvision.models import resnet18
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        
        # Action embedding
        self.action_embed = nn.Embedding(num_actions, embed_dim)
        
        # State projection
        self.state_proj = nn.Linear(state_dim, embed_dim)
        
        # Positional encoding
        self.pos_embed = nn.Parameter(torch.randn(seq_len + 1, embed_dim) * 0.02)
        
        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Prediction head
        self.pred_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
    def forward(self, pixels, action, state):
        B = pixels.shape[0]
        
        # Encode each frame
        frames_flat = pixels.flatten(0, 1)  # [B*seq_len, 3, H, W]
        frame_embeds = self.encoder(frames_flat)  # [B*seq_len, 512]
        frame_embeds = frame_embeds.reshape(B, self.seq_len, self.embed_dim)
        
        # Action + State embedding
        act_embed = self.action_embed(action)
        st_embed = self.state_proj(state)
        query = act_embed + st_embed
        
        # Concatenate
        sequence = torch.cat([frame_embeds, query.unsqueeze(1)], dim=1)
        sequence = sequence + self.pos_embed
        
        # Transformer
        sequence = self.transformer(sequence)
        
        # Prediction
        pred_embed = self.pred_head(sequence[:, -1, :])
        
        return pred_embed
    
    def encode_target(self, target_pixels):
        return self.encoder(target_pixels)


def train_epoch(model, loader, optimizer, device, scheduler=None):
    model.train()
    total_loss = 0
    total_cosine_sim = 0
    n_samples = 0
    
    for batch in loader:
        pixels = batch['pixels'].to(device)
        action = batch['action'].to(device)
        state = batch['state'].to(device)
        target = batch['target'].to(device)
        
        pred_embed = model(pixels, action, state)
        target_embed = model.encode_target(target)
        
        pred_embed = F.normalize(pred_embed, dim=-1)
        target_embed = F.normalize(target_embed, dim=-1)
        
        cosine_sim = (pred_embed * target_embed).sum(dim=-1).mean()
        mse_loss = F.mse_loss(pred_embed, target_embed)
        loss = -cosine_sim + 0.1 * mse_loss
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()
        
        total_loss += loss.item() * len(pixels)
        total_cosine_sim += cosine_sim.item() * len(pixels)
        n_samples += len(pixels)
    
    return total_loss / n_samples, total_cosine_sim / n_samples


def evaluate(model, loader, device):
    model.eval()
    total_loss = 0
    total_cosine_sim = 0
    n_samples = 0
    
    with torch.no_grad():
        for batch in loader:
            pixels = batch['pixels'].to(device)
            action = batch['action'].to(device)
            state = batch['state'].to(device)
            target = batch['target'].to(device)
            
            pred_embed = model(pixels, action, state)
            target_embed = model.encode_target(target)
            
            pred_embed = F.normalize(pred_embed, dim=-1)
            target_embed = F.normalize(target_embed, dim=-1)
            
            cosine_sim = (pred_embed * target_embed).sum(dim=-1).mean()
            mse_loss = F.mse_loss(pred_embed, target_embed)
            loss = -cosine_sim + 0.1 * mse_loss
            
            total_loss += loss.item() * len(pixels)
            total_cosine_sim += cosine_sim.item() * len(pixels)
            n_samples += len(pixels)
    
    return total_loss / n_samples, total_cosine_sim / n_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='/home/bjtc/.stable_worldmodel/test_train.h5')
    parser.add_argument('--output_dir', type=str, default='/home/bjtc/workspace/le-wm/book_turning_results')
    parser.add_argument('--seq_len', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--embed_dim', type=int, default=512)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=4)
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Data transforms
    img_transform = T.Compose([
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = T.Compose([
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Create datasets
    train_dataset = BookTurningDataset(args.data, seq_len=args.seq_len, transform=img_transform)
    
    # Split
    n_total = len(train_dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_subset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    
    print(f"Train samples: {n_train}, Val samples: {n_val}")
    
    # Create model
    model = SimpleLEWM(
        seq_len=args.seq_len,
        embed_dim=args.embed_dim,
        num_actions=3,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        state_dim=4,
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Training
    best_cosine_sim = -1.0
    history = []
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        train_loss, train_sim = train_epoch(model, train_loader, optimizer, device, scheduler)
        val_loss, val_sim = evaluate(model, val_loader, device)
        
        elapsed = time.time() - start_time
        
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_sim': train_sim,
            'val_loss': val_loss,
            'val_sim': val_sim,
            'lr': scheduler.get_last_lr()[0],
            'time': elapsed,
        })
        
        print(f"Epoch {epoch}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} Sim: {train_sim:.4f} | "
              f"Val Loss: {val_loss:.4f} Sim: {val_sim:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f} | "
              f"Time: {elapsed:.1f}s")
        
        if val_sim > best_cosine_sim:
            best_cosine_sim = val_sim
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_sim': val_sim,
                'args': vars(args),
            }, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"  -> Saved best model (val_sim={val_sim:.4f})")
        
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_sim': val_sim,
                'args': vars(args),
            }, os.path.join(args.output_dir, f'checkpoint_{epoch}.pt'))
    
    with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_sim': val_sim,
        'args': vars(args),
    }, os.path.join(args.output_dir, 'final_model.pt'))
    
    print(f"\nTraining complete!")
    print(f"Best val cosine similarity: {best_cosine_sim:.4f}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
