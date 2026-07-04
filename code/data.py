"""Flowers102 data loading and augmentation."""

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms(image_size: int = 224, augment: bool = True):
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    if augment:
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.1),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_tf = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ])
    val_tf = transforms.Compose([
        transforms.Resize(int(image_size * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, val_tf


def get_loaders(data_dir: str = "./data", image_size: int = 224,
                batch_size: int = 32, augment: bool = True,
                num_workers: int = 4):
    train_tf, val_tf = get_transforms(image_size, augment)

    train_ds = datasets.Flowers102(data_dir, split="train",
                                   transform=train_tf, download=True)
    val_ds   = datasets.Flowers102(data_dir, split="val",
                                   transform=val_tf, download=True)
    test_ds  = datasets.Flowers102(data_dir, split="test",
                                   transform=val_tf, download=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=True)
    return train_loader, val_loader, test_loader


NUM_CLASSES = 102
