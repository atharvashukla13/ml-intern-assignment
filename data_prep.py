#!/usr/bin/env python3
"""
3D Mesh Preprocessing Script for ML Intern Assignment - Part 1

This script processes .obj mesh files to:
1. Extract key statistics (vertices, faces, bounding box)
2. Normalize meshes (center to origin, scale to unit size)
3. Export normalized meshes as .ply files
4. Save statistics to CSV

Usage:
    python data_prep.py --input_dir data --output_dir output
"""

import argparse
import os
import pandas as pd
import trimesh
import numpy as np
from typing import Dict, List, Tuple


def load_mesh(file_path: str) -> trimesh.Trimesh:
    """
    Load a mesh from file path.
    
    Args:
        file_path: Path to the .obj file
        
    Returns:
        Trimesh object
    """
    try:
        mesh = trimesh.load(file_path)
        print(f"Loaded mesh: {os.path.basename(file_path)}")
        return mesh
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        raise


def extract_mesh_stats(mesh: trimesh.Trimesh, filename: str) -> Dict:
    """
    Extract key statistics from a mesh.
    
    Args:
        mesh: Trimesh object
        filename: Name of the file
        
    Returns:
        Dictionary containing mesh statistics
    """
    n_vertices = len(mesh.vertices)
    n_faces = len(mesh.faces)
    
    # Get bounding box
    bbox_min = mesh.bounds[0]  # [min_x, min_y, min_z]
    bbox_max = mesh.bounds[1]  # [max_x, max_y, max_z]
    
    # Convert to comma-separated strings for CSV compatibility
    bbox_min_str = ','.join(map(str, bbox_min))
    bbox_max_str = ','.join(map(str, bbox_max))
    
    return {
        'filename': filename,
        'n_vertices': n_vertices,
        'n_faces': n_faces,
        'bbox_min': bbox_min_str,
        'bbox_max': bbox_max_str
    }


def normalize_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    Normalize mesh by centering to origin and scaling to unit size.
    
    Args:
        mesh: Input mesh
        
    Returns:
        Normalized mesh
    """
    # Create a copy to avoid modifying the original
    normalized_mesh = mesh.copy()
    
    # Center to origin by subtracting centroid
    centroid = normalized_mesh.centroid
    normalized_mesh.vertices -= centroid
    
    # Scale to unit size (max dimension = 1)
    extents = normalized_mesh.extents
    max_extent = max(extents)
    if max_extent > 0:
        scale_factor = 1.0 / max_extent
        normalized_mesh.apply_scale(scale_factor)
    
    return normalized_mesh


def process_meshes(input_dir: str, output_dir: str) -> List[Dict]:
    """
    Process all .obj files in the input directory.
    
    Args:
        input_dir: Directory containing .obj files
        output_dir: Directory to save processed files
        
    Returns:
        List of statistics dictionaries
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all meshes
    meshes = {}
    obj_files = [f for f in os.listdir(input_dir) if f.endswith('.obj')]
    
    if not obj_files:
        print(f"No .obj files found in {input_dir}")
        return []
    
    print(f"Found {len(obj_files)} .obj files: {obj_files}")
    
    for filename in obj_files:
        file_path = os.path.join(input_dir, filename)
        meshes[filename] = load_mesh(file_path)
    
    # Extract statistics from original meshes
    stats = []
    for filename, mesh in meshes.items():
        stat = extract_mesh_stats(mesh, filename)
        stats.append(stat)
        print(f"Stats for {filename}: {stat['n_vertices']} vertices, {stat['n_faces']} faces")
    
    # Normalize meshes and save as .ply
    print("\nNormalizing meshes...")
    for filename, mesh in meshes.items():
        normalized_mesh = normalize_mesh(mesh)
        
        # Save as .ply file
        ply_filename = filename.replace('.obj', '.ply')
        output_path = os.path.join(output_dir, ply_filename)
        normalized_mesh.export(output_path)
        print(f"Saved normalized mesh: {ply_filename}")
    
    return stats


def save_stats_to_csv(stats: List[Dict], output_dir: str) -> None:
    """
    Save mesh statistics to CSV file.
    
    Args:
        stats: List of statistics dictionaries
        output_dir: Output directory
    """
    if not stats:
        print("No statistics to save")
        return
    
    df = pd.DataFrame(stats)
    csv_path = os.path.join(output_dir, 'stats.csv')
    df.to_csv(csv_path, index=False)
    print(f"\nSaved statistics to: {csv_path}")
    print("\nStatistics summary:")
    print(df.to_string(index=False))


def main():
    """Main function to run the mesh preprocessing pipeline."""
    parser = argparse.ArgumentParser(description='Process 3D mesh files and extract statistics')
    parser.add_argument('--input_dir', default='data', 
                       help='Directory containing .obj files (default: data)')
    parser.add_argument('--output_dir', default='output', 
                       help='Directory to save processed files (default: output)')
    
    args = parser.parse_args()
    
    print("=== 3D Mesh Preprocessing Pipeline ===")
    print(f"Input directory: {args.input_dir}")
    print(f"Output directory: {args.output_dir}")
    
    # Check if input directory exists
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        return
    
    try:
        # Process meshes
        stats = process_meshes(args.input_dir, args.output_dir)
        
        # Save statistics to CSV
        save_stats_to_csv(stats, args.output_dir)
        
        print("\n=== Processing Complete ===")
        print(f"Processed {len(stats)} mesh files")
        print(f"Output files saved to: {args.output_dir}")
        
    except Exception as e:
        print(f"Error during processing: {e}")
        raise


if __name__ == "__main__":
    main()
