# ML Intern Assignment - 3D Mesh Processing & Pose Prediction

This repository contains the solution for a Machine Learning Intern assignment consisting of two parts:

- **Part 1 (Mandatory)**: 3D mesh preprocessing and statistics extraction
- **Part 2 (Bonus)**: Simple ML model for pose prediction

## Project Structure

```
ML_Assignment/
├── data/                          # Input data directory
│   ├── cube.obj                   # Cube mesh (8 vertices, 12 faces)
│   ├── pyramid.obj                # Pyramid mesh (5 vertices, 6 faces)
│   ├── triangle.obj               # Triangle mesh (3 vertices, 1 face)
│   └── pose_params.csv           # Pose parameters dataset (10 samples)
├── output/                        # Output directory (created automatically)
│   ├── cube.ply                   # Normalized cube mesh
│   ├── pyramid.ply                # Normalized pyramid mesh
│   ├── triangle.ply               # Normalized triangle mesh
│   ├── stats.csv                  # Mesh statistics
│   └── loss_curve.png             # ML training loss curve
├── data_prep.py                   # Part 1: Mesh preprocessing script
├── ml_baseline.py                 # Part 2: ML baseline script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd ML_Assignment
   ```

2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Dependencies

The following Python packages are required:

- `numpy>=1.21.0` - Numerical computing
- `pandas>=1.3.0` - Data manipulation and analysis
- `torch>=1.9.0` - Deep learning framework
- `trimesh>=3.9.0` - 3D mesh processing
- `matplotlib>=3.4.0` - Plotting and visualization

## Usage

### Part 1: 3D Mesh Preprocessing (Mandatory)

Process the provided .obj mesh files to extract statistics, normalize them, and save in .ply format.

```bash
python data_prep.py --input_dir data --output_dir output
```

**What it does:**

1. Loads all .obj files from the input directory
2. Extracts key statistics (vertices, faces, bounding box)
3. Normalizes meshes (centers to origin, scales to unit size)
4. Exports normalized meshes as .ply files
5. Saves statistics to `stats.csv`

**Output files:**

- `cube.ply`, `pyramid.ply`, `triangle.ply` - Normalized mesh files
- `stats.csv` - Statistics table with columns: filename, n_vertices, n_faces, bbox_min, bbox_max

### Part 2: ML Baseline for Pose Prediction (Bonus)

Train a simple neural network to predict height from pose parameters (theta_1, theta_2, theta_3).

```bash
python ml_baseline.py --csv_path data/pose_params.csv --output_dir output
```

**What it does:**

1. Loads pose parameters from CSV file
2. Creates a simple MLP (Multi-Layer Perceptron) model
3. Trains the model using MSE loss and Adam optimizer
4. Plots and saves the training loss curve
5. Evaluates model performance

**Output files:**

- `loss_curve.png` - Training loss visualization

## Dataset Description

### Mesh Files (.obj)

- **cube.obj**: Simple cube with 8 vertices and 12 triangular faces
- **pyramid.obj**: Square pyramid with 5 vertices and 6 triangular faces
- **triangle.obj**: Basic triangle with 3 vertices and 1 triangular face

### Pose Parameters (pose_params.csv)

Contains 10 samples with the following columns:

- `pose_id`: Unique identifier (1-10)
- `theta_1`, `theta_2`, `theta_3`: Pose parameters (float values 0-1)
- `height`: Target height values (integer, range: 165-182)

## Technical Details

### Mesh Normalization Process

1. **Centering**: Subtract the centroid (average of all vertices) from each vertex
2. **Scaling**: Scale the mesh so that the maximum dimension equals 1
3. **Preservation**: Maintains the original shape and proportions

### ML Model Details

- **Architecture**: 3-layer MLP with ReLU activation
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam with learning rate 0.01
- **Training**: 10 epochs (configurable)
- **Reproducibility**: Fixed random seed (42)

## Expected Results

### Part 1 Results

| Filename     | Vertices | Faces | Bbox Min       | Bbox Max    |
| ------------ | -------- | ----- | -------------- | ----------- |
| cube.obj     | 8        | 12    | 0.0,0.0,0.0    | 1.0,1.0,1.0 |
| pyramid.obj  | 5        | 6     | 0.0,0.0,0.0    | 1.0,1.0,1.0 |
| triangle.obj | 3        | 1     | 0.0,0.0,0.0    | 1.0,1.0,0.0 |

### Part 2 Results

The model should achieve:

- Training loss decreasing over epochs
- Loss curve visualization saved as PNG
- Reproducible results with fixed seed

## Troubleshooting

### Common Issues

1. **ImportError**: Make sure all dependencies are installed with `pip install -r requirements.txt`
2. **FileNotFoundError**: Ensure the data files are in the correct directory
3. **CUDA errors**: The code uses CPU by default; no GPU required

## License

This project is created for educational purposes as part of an ML intern assignment.