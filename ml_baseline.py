#!/usr/bin/env python3
"""
ML Baseline for Pose Prediction - ML Intern Assignment Part 2

This script implements a simple neural network to predict height from pose parameters
(theta_1, theta_2, theta_3) using the provided pose_params.csv dataset.

Usage:
    python ml_baseline.py --csv_path data/pose_params.csv --output_dir output
"""

import argparse
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np
from typing import Tuple, List


class PoseDataset(Dataset):
    """Custom dataset for pose parameters and height."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Initialize dataset.
        
        Args:
            X: Input features (theta_1, theta_2, theta_3)
            y: Target values (height)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    
    def __len__(self) -> int:
        return len(self.y)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class SimpleMLP(nn.Module):
    """Simple Multi-Layer Perceptron for pose prediction."""
    
    def __init__(self, input_size: int = 3, hidden_size: int = 16, output_size: int = 1):
        """
        Initialize the MLP model.
        
        Args:
            input_size: Number of input features (3 for theta_1, theta_2, theta_3)
            hidden_size: Size of hidden layer
            output_size: Number of output values (1 for height)
        """
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def load_data(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and preprocess the pose parameters data.
    
    Args:
        csv_path: Path to the CSV file
        
    Returns:
        Tuple of (features, targets)
    """
    df = pd.read_csv(csv_path)
    print(f"Loaded data shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Extract features and target
    feature_cols = ['theta_1', 'theta_2', 'theta_3']
    X = df[feature_cols].values
    y = df['height'].values
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Feature ranges: theta_1=[{X[:, 0].min():.2f}, {X[:, 0].max():.2f}], "
          f"theta_2=[{X[:, 1].min():.2f}, {X[:, 1].max():.2f}], "
          f"theta_3=[{X[:, 2].min():.2f}, {X[:, 2].max():.2f}]")
    print(f"Height range: [{y.min()}, {y.max()}]")
    
    return X, y


def train_model(model: nn.Module, dataloader: DataLoader, num_epochs: int = 50) -> List[float]:
    """
    Train the model and return training losses.
    
    Args:
        model: The neural network model
        dataloader: DataLoader for training data
        num_epochs: Number of training epochs
        
    Returns:
        List of average losses per epoch
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    losses = []
    model.train()
    
    print(f"\nTraining for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1:3d}/{num_epochs}: Loss = {avg_loss:.6f}')
        
        scheduler.step()
    
    return losses


def plot_loss_curve(losses: List[float], output_dir: str) -> None:
    """
    Plot and save the training loss curve.
    
    Args:
        losses: List of training losses
        output_dir: Directory to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, 'b-', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.title('Training Loss Curve - Pose Prediction Model', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save plot
    plot_path = os.path.join(output_dir, 'loss_curve.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Loss curve saved to: {plot_path}")
    
    # Show final loss
    print(f"Final training loss: {losses[-1]:.6f}")


def evaluate_model(model: nn.Module, dataloader: DataLoader) -> None:
    """
    Evaluate the model and print performance metrics.
    
    Args:
        model: Trained model
        dataloader: DataLoader for evaluation
    """
    model.eval()
    predictions = []
    targets = []
    
    with torch.no_grad():
        for inputs, target in dataloader:
            outputs = model(inputs)
            predictions.extend(outputs.squeeze().numpy())
            targets.extend(target.numpy())
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # Calculate metrics
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(predictions - targets))
    
    print(f"\n=== Model Evaluation ===")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    
    # Show some predictions vs actual
    print(f"\nSample predictions:")
    for i in range(min(5, len(predictions))):
        print(f"Actual: {targets[i]:.1f}, Predicted: {predictions[i]:.1f}, "
              f"Error: {abs(predictions[i] - targets[i]):.1f}")


def main():
    """Main function to run the ML baseline pipeline."""
    parser = argparse.ArgumentParser(description='Train ML model for pose prediction')
    parser.add_argument('--csv_path', default='data/pose_params.csv',
                       help='Path to pose parameters CSV file')
    parser.add_argument('--output_dir', default='output',
                       help='Directory to save outputs')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size for training')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    print("=== ML Baseline for Pose Prediction ===")
    print(f"CSV path: {args.csv_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Random seed: {args.seed}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Load data
        X, y = load_data(args.csv_path)
        
        # Create dataset and dataloader
        dataset = PoseDataset(X, y)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
        
        # Initialize model
        model = SimpleMLP(input_size=3, hidden_size=16, output_size=1)
        print(f"\nModel architecture:")
        print(model)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
        # Train model
        losses = train_model(model, dataloader, args.epochs)
        
        # Plot loss curve
        plot_loss_curve(losses, args.output_dir)
        
        # Evaluate model
        evaluate_model(model, dataloader)
        
        print(f"\n=== Training Complete ===")
        print(f"Model trained successfully!")
        print(f"Outputs saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
