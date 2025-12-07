import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d import Axes3D   # enables 3D plotting
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes


# =========================
# 1. Synthetic 3D Shape Generator
# =========================

def generate_random_box_volume(size: int = 32) -> np.ndarray:
    """
    Generate a single 3D binary volume containing one random axis-aligned box.
    Volume shape: (size, size, size), values in {0, 1}
    """
    vol = np.zeros((size, size, size), dtype=np.float32)

    # Random box corners (ensure at least 4 voxels in each dim).
    x1, x2 = sorted(random.sample(range(0, size - 3), 2))
    y1, y2 = sorted(random.sample(range(0, size - 3), 2))
    z1, z2 = sorted(random.sample(range(0, size - 3), 2))

    # Expand a bit to avoid very tiny shapes
    x2 = min(size - 1, x2 + 2)
    y2 = min(size - 1, y2 + 2)
    z2 = min(size - 1, z2 + 2)

    vol[x1:x2, y1:y2, z1:z2] = 1.0
    return vol


def add_random_box(vol: np.ndarray, fill_value: float = 1.0, min_extent: int = 4) -> None:
    """
    In-place: add (or carve) an axis-aligned box into 'vol'.

    fill_value = 1.0  → add solid (set to 1)
    fill_value = 0.0  → carve out (set to 0)
    """
    size = vol.shape[0]
    assert vol.shape == (size, size, size)

    # Choose a random corner and a minimum size
    x1 = random.randint(0, size - min_extent)
    y1 = random.randint(0, size - min_extent)
    z1 = random.randint(0, size - min_extent)

    x2 = random.randint(x1 + min_extent, size)
    y2 = random.randint(y1 + min_extent, size)
    z2 = random.randint(z1 + min_extent, size)

    vol[x1:x2, y1:y2, z1:z2] = fill_value

def generate_random_part_volume(size: int = 32) -> np.ndarray:
    """
    Generate a more complex 3D binary volume:

    - Union of several random boxes (2–5)
    - With some probability, carve out 1–3 internal 'hole' boxes.

    This already gives irregular shapes, L/T pieces, and cavities.
    """
    vol = np.zeros((size, size, size), dtype=np.float32)

    # 1) Add 2–5 solid boxes (union)
    num_solid_boxes = random.randint(2, 5)
    for _ in range(num_solid_boxes):
        add_random_box(vol, fill_value=1.0, min_extent=4)

    # 2) Optionally carve out holes inside the filled region
    if random.random() < 0.8:  # 80% chance to add holes
        filled_coords = np.argwhere(vol > 0.5)
        if filled_coords.size > 0:
            mins = filled_coords.min(axis=0)  # [x_min, y_min, z_min]
            maxs = filled_coords.max(axis=0)  # [x_max, y_max, z_max]

            # Slightly shrink bounds so holes stay inside
            x_min, y_min, z_min = (mins + 1).tolist()
            x_max, y_max, z_max = (maxs - 1).tolist()

            if x_min + 2 < x_max and y_min + 2 < y_max and z_min + 2 < z_max:
                num_holes = random.randint(1, 3)
                for _ in range(num_holes):
                    x1 = random.randint(x_min, max(x_min + 1, x_max - 2))
                    y1 = random.randint(y_min, max(y_min + 1, y_max - 2))
                    z1 = random.randint(z_min, max(z_min + 1, z_max - 2))

                    x2 = random.randint(x1 + 1, x_max)
                    y2 = random.randint(y1 + 1, y_max)
                    z2 = random.randint(z1 + 1, z_max)

                    vol[x1:x2, y1:y2, z1:z2] = 0.0

    return vol



def volume_to_projections(vol: np.ndarray) -> np.ndarray:
    """
    Given a 3D volume (D, H, W),
    return 3 projections (front, top, side) each as (H, W) binary images.

    - front: max over z (depth)
    - top:   max over y
    - side:  max over x
    """
    # Assuming vol shape (D, H, W)
    D, H, W = vol.shape

    front = vol.max(axis=0)      # (H, W) looking along -z
    top = vol.max(axis=1)        # (D, W) looking along -y
    side = vol.max(axis=2)       # (D, H) looking along -x

    # For consistency, resize top & side to (H, W) by simple transpose
    top = top                    # (D, W) = (H, W) if D == H
    side = side.T                # (D, H) -> (H, D) = (H, W) if D == W

    # Stack into (3, H, W)
    projections = np.stack([front, top, side], axis=0).astype(np.float32)
    return projections


def projections_to_blueprint(proj: np.ndarray, canvas_size: int = 96) -> np.ndarray:
    """
    proj: (3, H, W) = (front, top, side)
    Returns a single-channel 'blueprint' image (1, canvas_size, canvas_size)
    where the three views are laid out like on a drawing sheet.
    """
    _, H, W = proj.shape
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)

    # Simple layout: 3 views in a 2x2 grid
    # Front:  top-left
    # Top:    top-right
    # Side:   bottom-left

    margin = 8  # padding from borders and between views

    # Front
    y0, x0 = margin, margin
    canvas[y0:y0+H, x0:x0+W] = np.maximum(canvas[y0:y0+H, x0:x0+W], proj[0])

    # Top
    y1, x1 = margin, 2 * margin + W
    canvas[y1:y1+H, x1:x1+W] = np.maximum(canvas[y1:y1+H, x1:x1+W], proj[1])

    # Side
    y2, x2 = 2 * margin + H, margin
    canvas[y2:y2+H, x2:x2+W] = np.maximum(canvas[y2:y2+H, x2:x2+W], proj[2])

    # Add channel dim → (1, H_big, W_big)
    return canvas[None, :, :]


# =========================
# 2. Dataset
# =========================

class BoxReconstructionDataset(Dataset):
    """
    Dataset of random box volumes and their blueprint-like 2D inputs.
    Each __getitem__ generates a fresh random sample.
    """

    def __init__(self, num_samples: int = 1000, size: int = 32):
        self.num_samples = num_samples
        self.size = size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Generate a richer 'mechanical part' volume
        vol = generate_random_part_volume(self.size)               # (D, H, W)
        proj = volume_to_projections(vol)                          # (3, H, W)
        blueprint = projections_to_blueprint(proj, canvas_size=96) # (1, 96, 96)

        # Add channel dimension to vol → (1, D, H, W)
        vol = vol[None, :, :, :]                                   # (1, D, H, W)

        # Convert to torch tensors
        proj_t = torch.from_numpy(blueprint)                       # (1, 96, 96)
        vol_t = torch.from_numpy(vol)                              # (1, D, H, W)
        return proj_t, vol_t



def visualize_random_dataset_sample(size: int = 32):
    """
    Generate one random volume, its projections, and the blueprint layout,
    and visualize them to understand the synthetic data.
    """
    vol = generate_random_part_volume(size)
    proj = volume_to_projections(vol)                  # (3, H, W)
    blueprint = projections_to_blueprint(proj, 96)[0]  # (96, 96), drop channel dim

    # Choose a middle slice along z-axis to visualize the 3D volume
    mid_z = size // 2
    vol_slice = vol[mid_z, :, :]  # (H, W)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))

    axes[0, 0].imshow(blueprint, cmap="gray")
    axes[0, 0].set_title("Blueprint (front/top/side)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(proj[0], cmap="gray")
    axes[0, 1].set_title("Front projection")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(proj[1], cmap="gray")
    axes[1, 0].set_title("Top projection")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(vol_slice, cmap="gray")
    axes[1, 1].set_title("Volume mid-z slice")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.show()


# =========================
# 3. Model: 2D Encoder → 3D Decoder
# =========================

class Encoder2D(nn.Module):
    def __init__(self, in_channels: int = 1, latent_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),      # 96 -> 96
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),     # 96 -> 48
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),    # 48 -> 24
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, 3, stride=2, padding=1),   # 24 -> 12
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, stride=2, padding=1),   # 12 -> 6
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, stride=2, padding=1),   # 6 -> 3
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        # final feature map is roughly (256, 3, 3) = 2304 features
        self.fc = nn.Linear(256 * 3 * 3, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 96, 96)
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        z = self.fc(h)
        return z


class Decoder3D(nn.Module):
    def __init__(self, latent_dim: int = 128, base_channels: int = 64, size: int = 32):
        super().__init__()
        self.size = size

        # Project latent to a small 3D feature map, say (base_channels, 4, 4, 4)
        self.fc = nn.Linear(latent_dim, base_channels * 4 * 4 * 4)

        self.deconv = nn.Sequential(
            # (C, 4, 4, 4) -> (C, 8, 8, 8)
            nn.ConvTranspose3d(base_channels, base_channels, 4, stride=2, padding=1),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),

            # (C, 8, 8, 8) -> (C/2, 16, 16, 16)
            nn.ConvTranspose3d(base_channels, base_channels // 2, 4, stride=2, padding=1),
            nn.BatchNorm3d(base_channels // 2),
            nn.ReLU(inplace=True),

            # (C/2, 16, 16, 16) -> (C/4, 32, 32, 32)
            nn.ConvTranspose3d(base_channels // 2, base_channels // 4, 4, stride=2, padding=1),
            nn.BatchNorm3d(base_channels // 4),
            nn.ReLU(inplace=True),

            # Final 1-channel occupancy logits
            nn.Conv3d(base_channels // 4, 1, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, latent_dim)
        h = self.fc(z)  # (B, C*4*4*4)
        B = h.size(0)
        # reshape to (B, C, 4, 4, 4)
        h = h.view(B, -1, 4, 4, 4)
        vol_logits = self.deconv(h)  # (B, 1, 32, 32, 32)
        return vol_logits


class ViewsToVolumeNet(nn.Module):
    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.encoder = Encoder2D(in_channels=1, latent_dim=latent_dim)
        self.decoder = Decoder3D(latent_dim=latent_dim, base_channels=64, size=32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        vol_logits = self.decoder(z)
        return vol_logits


# =========================
# 4. Training Loop
# =========================

def train_mvp(
    epochs: int = 5,
    batch_size: int = 32,
    num_train_samples: int = 1000,
    lr: float = 1e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    print(f"Using device: {device}")

    # Dataset & DataLoader
    train_dataset = BoxReconstructionDataset(num_samples=num_train_samples, size=32)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model, loss, optimizer
    model = ViewsToVolumeNet(latent_dim=128).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for views, vol_gt in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
            # views: (B, 1, 96, 96)
            # vol_gt: (B, 1, 32, 32, 32)
            views = views.to(device)
            vol_gt = vol_gt.to(device)

            optimizer.zero_grad()
            vol_logits = model(views)      # (B, 1, 32, 32, 32)
            loss = criterion(vol_logits, vol_gt)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * views.size(0)

        avg_loss = running_loss / len(train_dataset)
        print(f"Epoch {epoch} - avg loss: {avg_loss:.4f}")

    return model


# =========================
# 5. Simple test after training
# =========================

def test_single_example(model: nn.Module, device: str = "cpu"):
    model.eval()
    dataset = BoxReconstructionDataset(num_samples=1, size=32)
    views, vol_gt = dataset[0]

    views = views.unsqueeze(0).to(device)  # (1, 1, 96, 96)
    vol_gt = vol_gt.to(device)             # (1, 1, 32, 32, 32)

    with torch.no_grad():
        vol_logits = model(views)
        vol_pred = torch.sigmoid(vol_logits)

    # Binarize prediction at 0.5
    vol_pred_bin = (vol_pred > 0.5).float()

    # Compute simple voxel IoU
    inter = (vol_pred_bin * vol_gt).sum().item()
    union = ((vol_pred_bin + vol_gt) > 0).float().sum().item()
    iou = inter / union if union > 0 else 0.0

    print(f"Single-example voxel IoU: {iou:.3f}")

    return views.cpu(), vol_gt.cpu(), vol_pred_bin.cpu()


def visualize_prediction(views, vol_gt, vol_pred_bin):
    """
    views:        (1, 1, 96, 96)  blueprint page
    vol_gt:       (1, 1, 32, 32, 32)
    vol_pred_bin: (1, 1, 32, 32, 32)
    """
    # Remove batch & channel dims
    blueprint = views.squeeze(0).squeeze(0).numpy()        # (96, 96)
    vol_gt = vol_gt.squeeze(0).squeeze(0).numpy()          # (32, 32, 32)
    vol_pred = vol_pred_bin.squeeze(0).squeeze(0).numpy()

    # Middle slice along z-axis
    mid_z = vol_gt.shape[0] // 2
    gt_slice = vol_gt[mid_z, :, :]       # (32, 32)
    pred_slice = vol_pred[mid_z, :, :]   # (32, 32)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))

    # Top-left: blueprint
    axes[0, 0].imshow(blueprint, cmap="gray")
    axes[0, 0].set_title("Input blueprint")
    axes[0, 0].axis("off")

    # Top-right: empty / placeholder
    axes[0, 1].axis("off")

    # Bottom: GT vs Pred slice
    axes[1, 0].imshow(gt_slice, cmap="gray")
    axes[1, 0].set_title("GT mid-z slice")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(pred_slice, cmap="gray")
    axes[1, 1].set_title("Pred mid-z slice")
    axes[1, 1].axis("off")

    plt.tight_layout()
    plt.show()


def visualize_voxel_grid_3d(volume, title="3D Voxel Grid"):
    """
    volume: numpy array of shape (32, 32, 32) with 0/1 values.
    Shows a 3D scatter plot of all 'filled' voxels.
    """
    vol = volume.copy()
    filled = vol > 0.5

    xs, ys, zs = filled.nonzero()

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(xs, ys, zs, s=5, alpha=0.6)

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])
    plt.show()


def visualize_mesh_from_voxels(volume, title="3D Mesh"):
    """
    volume: numpy array (32, 32, 32).
    Runs marching cubes → converts to a mesh → visualizes with matplotlib.
    """
    vol = volume.astype(float)

    # Extract a surface mesh from voxels
    verts, faces, normals, values = marching_cubes(vol, level=0.5)

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')

    mesh = Poly3DCollection(verts[faces], alpha=0.5)
    mesh.set_facecolor("cyan")
    ax.add_collection3d(mesh)

    ax.set_xlim(0, vol.shape[0])
    ax.set_ylim(0, vol.shape[1])
    ax.set_zlim(0, vol.shape[2])
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    plt.show()


def visualize_gt_and_pred_3d(vol_gt, vol_pred, threshold=0.5):
    """
    vol_gt, vol_pred: numpy arrays of shape (D, H, W) with values in [0,1] or {0,1}.
    Shows ground truth and prediction in 3D side by side.
    """
    gt = vol_gt > threshold
    pr = vol_pred > threshold

    gx, gy, gz = gt.nonzero()
    px, py, pz = pr.nonzero()

    fig = plt.figure(figsize=(10, 5))

    # Ground truth
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(gx, gy, gz, s=10, alpha=0.7)
    ax1.set_title("Ground Truth")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.set_box_aspect([1, 1, 1])

    # Prediction
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(px, py, pz, s=10, alpha=0.7)
    ax2.set_title("Prediction")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.set_box_aspect([1, 1, 1])

    plt.tight_layout()
    plt.show()


def visualize_overlay_3d(vol_gt, vol_pred, threshold=0.5):
    """
    Overlay GT and Pred in one 3D figure:
    - GT in one color
    - Pred in another
    """
    gt = vol_gt > threshold
    pr = vol_pred > threshold

    gx, gy, gz = gt.nonzero()
    px, py, pz = pr.nonzero()

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(gx, gy, gz, s=10, alpha=0.5, label="GT")
    ax.scatter(px, py, pz, s=10, alpha=0.5, label="Pred")

    ax.set_title("GT (one colour) vs Pred (other colour)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])
    ax.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 0) Optional: inspect a random dataset sample (2D projections + mid-z slice)
    visualize_random_dataset_sample(size=32)

    # 1) Train model
    model = train_mvp(
        epochs=20,
        batch_size=32,
        num_train_samples=5000,
        device=device,
    )
    model.to(device)

    # 2) Test on a fresh sample
    views, vol_gt, vol_pred_bin = test_single_example(model, device=device)

    # 3) 2D visualization (blueprint + mid-slice GT vs Pred)
    visualize_prediction(views, vol_gt, vol_pred_bin)

    # 4) 3D voxel visualization
    vol_gt_np = vol_gt.squeeze(0).squeeze(0).numpy()
    vol_pred_np = vol_pred_bin.squeeze(0).squeeze(0).numpy()

    visualize_gt_and_pred_3d(vol_gt_np, vol_pred_np)      # side-by-side 3D
    visualize_overlay_3d(vol_gt_np, vol_pred_np)          # overlay in one plot

    # 5) OPTIONAL: full mesh visualization (comment out if annoying)
    visualize_mesh_from_voxels(vol_gt_np, title="Ground Truth Mesh")
    visualize_mesh_from_voxels(vol_pred_np, title="Predicted Mesh")
