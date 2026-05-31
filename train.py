import os
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

from model import UNetGenerator, PatchGANDiscriminator

# Create static directory if it doesn't exist
os.makedirs("static", exist_ok=True)
os.makedirs("weights", exist_ok=True)

class SatelliteMapDataset(Dataset):
    """
    Custom Dataset to load pairs of Satellite and Map images.
    Input images are normalized to [-1, 1].
    """
    def __init__(self, base_dir, split="train"):
        self.sat_dir = os.path.join(base_dir, split, "satellite")
        self.map_dir = os.path.join(base_dir, split, "map")
        
        # List images
        if os.path.exists(self.sat_dir):
            self.filenames = sorted(os.listdir(self.sat_dir))
        else:
            self.filenames = []

        # Standard Pix2Pix normalization
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # scales [0, 1] to [-1, 1]
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        
        sat_path = os.path.join(self.sat_dir, filename)
        map_path = os.path.join(self.map_dir, filename)
        
        sat_img = Image.open(sat_path).convert("RGB")
        map_img = Image.open(map_path).convert("RGB")
        
        # Apply normalization
        sat_tensor = self.transform(sat_img)
        map_tensor = self.transform(map_img)
        
        return sat_tensor, map_tensor


def denormalize_image(tensor):
    """
    Converts a normalized PyTorch tensor [-1, 1] back to a PIL Image [0, 255].
    """
    arr = tensor.detach().cpu().numpy()
    arr = np.transpose(arr, (1, 2, 0)) # C,H,W -> H,W,C
    arr = (arr * 0.5 + 0.5) * 255.0     # Denormalize
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def save_progress_preview(generator, val_loader, device, epoch):
    """
    Runs inference on a validation sample and saves a combined image:
    [Satellite Input] | [Ground Truth Map] | [Generated Map]
    This is saved in the static folder to display on the web dashboard.
    """
    generator.eval()
    with torch.no_grad():
        sat, target = next(iter(val_loader))
        sat = sat.to(device)
        fake_map = generator(sat)
        
        # Take the first sample in the batch
        img_sat = denormalize_image(sat[0])
        img_target = denormalize_image(target[0])
        img_generated = denormalize_image(fake_map[0])
        
        # Create a horizontal grid
        w, h = img_sat.size
        grid = Image.new("RGB", (w * 3 + 20, h), color=(241, 245, 249)) # Soft background color
        
        grid.paste(img_sat, (0, 0))
        grid.paste(img_target, (w + 10, 0))
        grid.paste(img_generated, (w * 2 + 20, 0))
        
        # Save as standard preview
        grid.save("static/training_preview.png")
        # Save an epoch-specific preview for validation history
        grid.save(f"static/preview_epoch_{epoch}.png")


def write_status(epoch, total_epochs, g_loss, d_loss, g_gan, g_l1, status="training"):
    """
    Writes training statistics to a JSON file so the FastAPI server
    can serve real-time updates to the web frontend.
    """
    data = {
        "status": status,
        "epoch": epoch,
        "total_epochs": total_epochs,
        "g_loss": round(g_loss, 4),
        "d_loss": round(d_loss, 4),
        "g_gan": round(g_gan, 4),
        "g_l1": round(g_l1, 4),
        "timestamp": time.time()
    }
    with open("training_status.json", "w") as f:
        json.dump(data, f)


def run_training(epochs=10, batch_size=4, lr=0.0002, lambda_l1=100.0, data_dir="data", stop_signal_check=None):
    """
    Executes the training loop.
    Arguments:
        epochs: Number of epochs
        batch_size: Batch size
        lr: Learning rate for Adam
        lambda_l1: L1 loss weight coefficient
        data_dir: Path to dataset folder
        stop_signal_check: Callable returning True if we should abort training.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting training on device: {device}")
    
    # 1. Dataset and DataLoader
    train_dataset = SatelliteMapDataset(data_dir, split="train")
    val_dataset = SatelliteMapDataset(data_dir, split="val")
    
    if len(train_dataset) == 0:
        print("Error: No training dataset found. Please run generate_samples.py first.")
        write_status(0, epochs, 0, 0, 0, 0, status="error_no_dataset")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # 2. Instantiate networks
    generator = UNetGenerator().to(device)
    discriminator = PatchGANDiscriminator().to(device)
    
    # Load weights if they exist (to support fine-tuning)
    if os.path.exists("weights/generator_latest.pth"):
        try:
            generator.load_state_dict(torch.load("weights/generator_latest.pth", map_location=device))
            print("Loaded existing generator weights.")
        except Exception as e:
            print("Could not load generator weights, starting fresh:", e)
            
    if os.path.exists("weights/discriminator_latest.pth"):
        try:
            discriminator.load_state_dict(torch.load("weights/discriminator_latest.pth", map_location=device))
            print("Loaded existing discriminator weights.")
        except Exception as e:
            print("Could not load discriminator weights, starting fresh:", e)

    # 3. Loss Functions and Optimizers
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()
    
    optimizer_G = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    
    # 4. Training Loop
    write_status(0, epochs, 0, 0, 0, 0, status="started")
    time.sleep(1) # Let server catch up
    
    for epoch in range(1, epochs + 1):
        # Check if client requested to stop
        if stop_signal_check and stop_signal_check():
            print("Training stopped via user request.")
            write_status(epoch - 1, epochs, 0, 0, 0, 0, status="stopped")
            return
            
        generator.train()
        discriminator.train()
        
        epoch_g_losses = []
        epoch_d_losses = []
        epoch_g_gans = []
        epoch_g_l1s = []
        
        for i, (real_sat, real_map) in enumerate(train_loader):
            # Check abort inside batch iteration
            if stop_signal_check and stop_signal_check():
                print("Training stopped via user request.")
                write_status(epoch - 1, epochs, 0, 0, 0, 0, status="stopped")
                return

            real_sat = real_sat.to(device)
            real_map = real_map.to(device)
            
            # Label matrices for PatchGAN (size of PatchGAN output is batch x 1 x 30 x 30 for 256x256 input)
            # Find the size dynamically from a dummy run or output
            batch_len = real_sat.size(0)
            
            # Real targets: 1s, Fake targets: 0s
            # PatchGAN output for 256x256 is 30x30
            patch_shape = (batch_len, 1, 30, 30)
            valid = torch.ones(patch_shape, requires_grad=False).to(device)
            fake = torch.zeros(patch_shape, requires_grad=False).to(device)
            
            # ---------------------
            #  Train Generator
            # ---------------------
            optimizer_G.zero_grad()
            
            # Generate fake map image
            fake_map = generator(real_sat)
            
            # Discriminator evaluation (adversarial loss)
            pred_fake = discriminator(real_sat, fake_map)
            loss_GAN = criterion_GAN(pred_fake, valid)
            
            # L1 pixel-to-pixel reconstruction loss
            loss_L1 = criterion_L1(fake_map, real_map)
            
            # Total Generator loss
            loss_G = loss_GAN + (lambda_l1 * loss_L1)
            
            loss_G.backward()
            optimizer_G.step()
            
            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()
            
            # Check how well Discriminator recognizes real map
            pred_real = discriminator(real_sat, real_map)
            loss_real = criterion_GAN(pred_real, valid)
            
            # Check how well Discriminator recognizes fake map
            pred_fake_detached = discriminator(real_sat, fake_map.detach())
            loss_fake = criterion_GAN(pred_fake_detached, fake)
            
            # Total Discriminator loss
            loss_D = 0.5 * (loss_real + loss_fake)
            
            loss_D.backward()
            optimizer_D.step()
            
            # Record batch losses
            epoch_g_losses.append(loss_G.item())
            epoch_d_losses.append(loss_D.item())
            epoch_g_gans.append(loss_GAN.item())
            epoch_g_l1s.append(loss_L1.item())
            
        # End of Epoch calculations
        mean_g_loss = sum(epoch_g_losses) / len(epoch_g_losses)
        mean_d_loss = sum(epoch_d_losses) / len(epoch_d_losses)
        mean_g_gan = sum(epoch_g_gans) / len(epoch_g_gans)
        mean_g_l1 = sum(epoch_g_l1s) / len(epoch_g_l1s)
        
        print(f"[Epoch {epoch}/{epochs}] D loss: {mean_d_loss:.4f} | G loss: {mean_g_loss:.4f} (GAN: {mean_g_gan:.4f}, L1: {mean_g_l1:.4f})")
        
        # Save weights
        torch.save(generator.state_dict(), "weights/generator_latest.pth")
        torch.save(discriminator.state_dict(), "weights/discriminator_latest.pth")
        
        # Write progress JSON and save validation preview image
        write_status(epoch, epochs, mean_g_loss, mean_d_loss, mean_g_gan, mean_g_l1, status="training")
        save_progress_preview(generator, val_loader, device, epoch)
        
    # Mark as completed
    write_status(epochs, epochs, mean_g_loss, mean_d_loss, mean_g_gan, mean_g_l1, status="completed")
    print("Training finished successfully!")

if __name__ == "__main__":
    # Generate dataset if missing
    if not os.path.exists("data/train"):
        from generate_samples import build_dataset
        build_dataset("data")
        
    run_training(epochs=5, batch_size=4)
