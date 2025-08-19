import datetime
import itertools
import os
import time

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from utils import ImageDataset, LambdaLR, initialize_conv_weights_normal
# Import from our new files
from uwcyclegan import GeneratorUW, Discriminator, VGG19


def sample_images(dataloader, Gen_AB, Gen_BA, Tensor, batches_done, dataset_name):
    """Saves a sample of generated images"""
    imgs = next(iter(dataloader))
    Gen_AB.eval()
    Gen_BA.eval()
    real_A = Variable(imgs["A"].type(Tensor))
    fake_B = Gen_AB(real_A)
    real_B = Variable(imgs["B"].type(Tensor))
    fake_A = Gen_BA(real_B)

    img_sample = torch.cat((real_A.data, fake_B.data, real_B.data, fake_A.data), 0)
    save_image(img_sample, f"images/{dataset_name}/{batches_done}.png", nrow=5, normalize=True)
    Gen_AB.train()
    Gen_BA.train()


# ==============================================================================
# ĐẶT TẤT CẢ MÃ THỰC THI CHÍNH VÀO ĐÂY
# ==============================================================================
if __name__ == '__main__':
    # --- CONFIGURATION ---
    cuda = torch.cuda.is_available()
    Tensor = torch.cuda.FloatTensor if cuda else torch.Tensor
    device = torch.device("cuda" if cuda else "cpu")
    print(f"Using device: {device}")


    # --- HYPERPARAMETERS ---
    class Hyperparameters:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)


    hp = Hyperparameters(
        resume_epoch=0,
        n_epochs=200,
        dataset_name="EUVP",
        batch_size=1,
        lr=0.0002,
        b1=0.5,
        b2=0.999,
        decay_start_epoch=100,
        n_cpu=2,
        img_size=256,
        channels=3,
        sample_interval=500,
        num_dense_blocks=3,
        lambda_cyc=10.0,
        lambda_content=10.0,
    )

    hp.epoch = hp.resume_epoch  # Set the starting epoch for training

    # --- DIRECTORIES ---
    images_dir = f"images/{hp.dataset_name}"
    saved_models_dir = f"saved_models/{hp.dataset_name}"
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(saved_models_dir, exist_ok=True)
    root_path = f"{hp.dataset_name}"

    # --- LOSSES ---
    criterion_GAN = torch.nn.MSELoss().to(device)
    criterion_cycle = torch.nn.L1Loss().to(device)
    criterion_content = torch.nn.L1Loss().to(device)

    # --- MODELS ---
    input_shape = (hp.channels, hp.img_size, hp.img_size)
    Gen_AB = GeneratorUW(input_shape, hp.num_dense_blocks).to(device)
    Gen_BA = GeneratorUW(input_shape, hp.num_dense_blocks).to(device)
    Disc_A = Discriminator(input_shape).to(device)
    Disc_B = Discriminator(input_shape).to(device)
    vgg = VGG19().to(device)
    vgg.eval()

    # --- OPTIMIZERS & SCHEDULERS ---
    optimizer_G = torch.optim.Adam(itertools.chain(Gen_AB.parameters(), Gen_BA.parameters()), lr=hp.lr,
                                   betas=(hp.b1, hp.b2))
    optimizer_D_A = torch.optim.Adam(Disc_A.parameters(), lr=hp.lr, betas=(hp.b1, hp.b2))
    optimizer_D_B = torch.optim.Adam(Disc_B.parameters(), lr=hp.lr, betas=(hp.b1, hp.b2))
    lr_scheduler_G = torch.optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=LambdaLR(hp.n_epochs, hp.epoch,
                                                                                       hp.decay_start_epoch).step)
    lr_scheduler_D_A = torch.optim.lr_scheduler.LambdaLR(optimizer_D_A, lr_lambda=LambdaLR(hp.n_epochs, hp.epoch,
                                                                                           hp.decay_start_epoch).step)
    lr_scheduler_D_B = torch.optim.lr_scheduler.LambdaLR(optimizer_D_B, lr_lambda=LambdaLR(hp.n_epochs, hp.epoch,
                                                                                           hp.decay_start_epoch).step)

    # --- RESUME TRAINING ---
    if hp.resume_epoch != 0:
        # Load pretrained models
        print(f"Resuming training from epoch {hp.resume_epoch}...")
        Gen_AB.load_state_dict(torch.load(f"{saved_models_dir}/Gen_AB_{hp.resume_epoch}.pth"))
        Gen_BA.load_state_dict(torch.load(f"{saved_models_dir}/Gen_BA_{hp.resume_epoch}.pth"))
        Disc_A.load_state_dict(torch.load(f"{saved_models_dir}/Disc_A_{hp.resume_epoch}.pth"))
        Disc_B.load_state_dict(torch.load(f"{saved_models_dir}/Disc_B_{hp.resume_epoch}.pth"))

        # Load optimizers
        optimizer_G.load_state_dict(torch.load(f"{saved_models_dir}/optimizer_G_{hp.resume_epoch}.pth"))
        optimizer_D_A.load_state_dict(torch.load(f"{saved_models_dir}/optimizer_D_A_{hp.resume_epoch}.pth"))
        optimizer_D_B.load_state_dict(torch.load(f"{saved_models_dir}/optimizer_D_B_{hp.resume_epoch}.pth"))

        # Update schedulers to the correct state
        for _ in range(hp.resume_epoch):
            lr_scheduler_G.step()
            lr_scheduler_D_A.step()
            lr_scheduler_D_B.step()

        print("Models, optimizers, and schedulers loaded successfully.")
    else:
        # Initialize weights for new training
        print("Starting new training...")
        Gen_AB.apply(initialize_conv_weights_normal)
        Gen_BA.apply(initialize_conv_weights_normal)
        Disc_A.apply(initialize_conv_weights_normal)
        Disc_B.apply(initialize_conv_weights_normal)

    # --- DATASETS & DATALOADERS ---
    transforms_ = [
        transforms.Resize((hp.img_size, hp.img_size), Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ]
    blur_transform = transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5))

    train_dataloader = DataLoader(
        ImageDataset(root_path, transforms_=transforms_, mode="train"),
        batch_size=hp.batch_size,
        shuffle=True,
        num_workers=hp.n_cpu
    )
    val_dataloader = DataLoader(
        ImageDataset(root_path, transforms_=transforms_, mode="test"),
        batch_size=5,
        shuffle=True,
        num_workers=1
    )

    # --- TRAINING LOOP ---
    prev_time = time.time()
    for epoch in range(hp.epoch, hp.n_epochs):
        for i, batch in enumerate(train_dataloader):
            real_A = Variable(batch["A"].type(Tensor))
            real_B = Variable(batch["B"].type(Tensor))

            patch_h = hp.img_size // 2 ** 4
            patch_w = hp.img_size // 2 ** 4
            patch_size = (1, patch_h, patch_w)

            valid = Variable(Tensor(np.ones((real_A.size(0), *patch_size))), requires_grad=False)
            fake = Variable(Tensor(np.zeros((real_A.size(0), *patch_size))), requires_grad=False)

            # ... (phần còn lại của vòng lặp huấn luyện giữ nguyên)
            # ------------------
            #  Train Generators
            # ------------------
            Gen_AB.train()
            Gen_BA.train()
            optimizer_G.zero_grad()

            # GAN loss
            fake_B = Gen_AB(real_A)
            loss_GAN_AB = criterion_GAN(Disc_B(fake_B), valid)
            fake_A = Gen_BA(real_B)
            loss_GAN_BA = criterion_GAN(Disc_A(fake_A), valid)
            loss_GAN = (loss_GAN_AB + loss_GAN_BA) / 2

            # Content loss
            loss_content_A = criterion_content(vgg(fake_B), vgg(real_A))
            loss_content_B = criterion_content(vgg(fake_A), vgg(real_B))
            loss_content = (loss_content_A + loss_content_B) / 2

            # Cycle loss
            reconstructed_A = Gen_BA(fake_B)
            loss_cycle_A = criterion_cycle(reconstructed_A, real_A)
            reconstructed_B = Gen_AB(fake_A)
            loss_cycle_B = criterion_cycle(reconstructed_B, real_B)
            loss_cycle = (loss_cycle_A + loss_cycle_B) / 2

            # Total generator loss
            loss_G = loss_GAN + hp.lambda_cyc * loss_cycle + hp.lambda_content * loss_content
            loss_G.backward()
            optimizer_G.step()

            # -----------------------
            #  Train Discriminator A
            # -----------------------
            optimizer_D_A.zero_grad()
            loss_real = criterion_GAN(Disc_A(real_A), valid)
            loss_fake = criterion_GAN(Disc_A(fake_A.detach()), fake)
            loss_D_A = (loss_real + loss_fake) / 2
            loss_D_A.backward()
            optimizer_D_A.step()

            # ---------------------------------------------
            #  Train Discriminator B (with blur-promoting)
            # ---------------------------------------------
            optimizer_D_B.zero_grad()
            loss_real = criterion_GAN(Disc_B(real_B), valid)
            loss_fake = criterion_GAN(Disc_B(fake_B.detach()), fake)
            blurred_B = blur_transform(real_B)
            loss_blur = criterion_GAN(Disc_B(blurred_B), fake)
            loss_D_B = (loss_real + loss_fake + loss_blur) / 3.0
            loss_D_B.backward()
            optimizer_D_B.step()

            loss_D = (loss_D_A + loss_D_B) / 2

            # --------------
            #  Log Progress
            # --------------
            batches_done = epoch * len(train_dataloader) + i
            batches_left = hp.n_epochs * len(train_dataloader) - batches_done
            time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
            prev_time = time.time()
            if batches_done % 50 == 0:  # In log thường xuyên hơn
                print(f"\r[Epoch {epoch}/{hp.n_epochs}] [Batch {i}/{len(train_dataloader)}] "
                      f"[D loss: {loss_D.item():.4f}] [G loss: {loss_G.item():.4f}, adv: {loss_GAN.item():.4f}, "
                      f"cycle: {loss_cycle.item():.4f}, content: {loss_content.item():.4f}] "
                      f"[ETA: {time_left}]", )

            if batches_done % hp.sample_interval == 0:
                sample_images(val_dataloader, Gen_AB, Gen_BA, Tensor, batches_done, hp.dataset_name)

        # Update learning rates
        lr_scheduler_G.step()
        lr_scheduler_D_A.step()
        lr_scheduler_D_B.step()

        # Save model checkpoints
        if (epoch + 1) % 10 == 0:
            # Save model checkpoints
            torch.save(Gen_AB.state_dict(), f"{saved_models_dir}/Gen_AB_{epoch + 1}.pth")
            torch.save(Gen_BA.state_dict(), f"{saved_models_dir}/Gen_BA_{epoch + 1}.pth")
            torch.save(Disc_A.state_dict(), f"{saved_models_dir}/Disc_A_{epoch + 1}.pth")
            torch.save(Disc_B.state_dict(), f"{saved_models_dir}/Disc_B_{epoch + 1}.pth")

            # Save optimizer states
            torch.save(optimizer_G.state_dict(), f"{saved_models_dir}/optimizer_G_{epoch + 1}.pth")
            torch.save(optimizer_D_A.state_dict(), f"{saved_models_dir}/optimizer_D_A_{epoch + 1}.pth")
            torch.save(optimizer_D_B.state_dict(), f"{saved_models_dir}/optimizer_D_B_{epoch + 1}.pth")

            print(f"Saved checkpoint for epoch {epoch + 1}")
