import os
import sys
import json

import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import ConcatDataset
import torch.optim as optim
from tqdm import tqdm
from torchsummary import summary
import argparse
from MedMamba import VSSM
from MedMambaEffNet import MedMambaEffNet  # MedMamba + pretrained EfficientNet branch
from torch.utils.data import Dataset, DataLoader, random_split

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args():
    p = argparse.ArgumentParser(description="Train MedMamba or the MedMamba+EfficientNet hybrid")
    p.add_argument("--data-path", default="~/Downloads/1.5T_coronal-2to2_antspynet_flirt_N4_B180",
                   help="ImageFolder root (one sub-folder per class)")
    p.add_argument("--model", choices=["effnet", "medmamba"], default="effnet",
                   help="effnet = MedMamba + EfficientNet hybrid, medmamba = original VSSM")
    p.add_argument("--effnet", default="efficientnet_b0", help="timm EfficientNet name")
    p.add_argument("--no-pretrained", action="store_true",
                   help="random-init EfficientNet (default: download ImageNet weights)")
    p.add_argument("--freeze-effnet", action="store_true", help="keep EfficientNet weights fixed")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4, help="LR for MedMamba and the fusion layers")
    p.add_argument("--effnet-lr", type=float, default=1e-5, help="LR for the pretrained EfficientNet")
    p.add_argument("--max-steps", type=int, default=None, help="stop each epoch after N batches (smoke tests)")
    return p.parse_args()

def include_masks(path):
    return path.endswith("0_axial_flirt.png") or path.endswith("0.png") or path.endswith("1.png") or path.endswith("2.png") 

def main():
    args = parse_args()
    os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("using {} device.".format(device))

    data_transform = {
        "train": transforms.Compose([transforms.CenterCrop(336),
                                     transforms.Resize((224, 224)),
                                     transforms.ToTensor(),
                                     transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]),
         "flip": transforms.Compose([ transforms.CenterCrop(336),
                                     transforms.RandomHorizontalFlip(p=1),
                                     transforms.Resize((224, 224)),
                                     transforms.ToTensor(),
                                     transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]),
        "val": transforms.Compose([transforms.CenterCrop(336),
                                   transforms.Resize((224, 224)),
                                   transforms.ToTensor(),
                                   transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])}

    DATA_SET_PATH = os.path.expanduser(args.data_path)

    orig_dataset = datasets.ImageFolder(root=DATA_SET_PATH,
                                         transform=data_transform["train"])
    flip_dataset = datasets.ImageFolder(root=DATA_SET_PATH,
                                         transform=data_transform["flip"])

#    SECOND_DATA_SET_PATH = '/kaggle/input/datasets/rajab23456/adni-1-5t-axial-2to2-antspynet-flirt-n4-6013'

#    second_dataset = datasets.ImageFolder(root=SECOND_DATA_SET_PATH,
#                                         transform=data_transform["train"])
#    second_flip_dataset = datasets.ImageFolder(root=SECOND_DATA_SET_PATH,
#                                         transform=data_transform["flip"])

#    THIRD_DATA_SET_PATH = '/kaggle/input/datasets/rajab23456/adni-1-5t-axial-5to5-ants-flirt-b350-4818sam'
#    third_dataset = datasets.ImageFolder(root=THIRD_DATA_SET_PATH,
#                                         transform=data_transform["train"]
#                                         ,is_valid_file=include_masks)
#    third_flip_dataset = datasets.ImageFolder(root=THIRD_DATA_SET_PATH,
#                                         transform=data_transform["flip"])

    full_dataset = ConcatDataset([orig_dataset, flip_dataset])

    class_to_idx = orig_dataset.class_to_idx
    cla_dict = dict((val, key) for key, val in class_to_idx.items())
    # write dict into json file
    json_str = json.dumps(cla_dict, indent=4)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    #train_dataset = tf.data.Dataset.from_tensor_slices(train_x, train_y )
    train_loader = torch.utils.data.DataLoader(full_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw)

    # 2. Define split ratios and calculate lengths
    train_size = int(0.9 * len(full_dataset))
    val_size = int(0.1 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size # Adjust for any rounding issues

    # Ensure reproducibility with a fixed seed
    torch.manual_seed(42)

    # 3. Perform the random split
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size]
    )

    # 4. Create DataLoaders for each split
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    #val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Verify the sizes
    print(f"Train set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    print(f"Test set size: {len(test_dataset)}")

    #validate_dataset = datasets.ImageFolder(root=DATA_SET_PATH,transform=data_transform["val"])

    val_num = len(val_dataset)
    validate_loader = torch.utils.data.DataLoader(val_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)
    print("using {} images for training, {} images for validation with {} classes".format(len(train_dataset),
                                                                           val_num, len(class_to_idx)))

    if args.model == "effnet":
        # Images are already ImageNet-normalised (see data_transform), so tell the
        # model; it then feeds them to the pretrained EfficientNet unchanged.
        net = MedMambaEffNet(num_classes=len(class_to_idx), effnet=args.effnet,
                             pretrained=not args.no_pretrained, freeze_effnet=args.freeze_effnet,
                             input_mean=IMAGENET_MEAN, input_std=IMAGENET_STD)
        model_name = "MedMambaEffNet_{}".format(args.effnet)
        # Lower LR for the pretrained EfficientNet than for MedMamba and the new layers.
        optimizer = optim.AdamW(net.param_groups(lr=args.lr, effnet_lr=args.effnet_lr))
    else:
        net = VSSM(num_classes=len(class_to_idx))
        model_name = "VSSM"
        optimizer = optim.Adam(net.parameters(), lr=args.lr)
    net.to(device)
    print("model {}: {:.1f}M parameters".format(model_name, sum(p.numel() for p in net.parameters()) / 1e6))
    loss_function = nn.CrossEntropyLoss()

    #summary(net, input_size=(1, 224, 224))

    epochs = args.epochs
    best_acc = 0.0
    save_path = './{}Net.pth'.format(model_name)
    train_steps = len(train_loader) if args.max_steps is None else min(len(train_loader), args.max_steps)
    for epoch in range(epochs):
        # train
        net.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout, total=train_steps)
        for step, data in enumerate(train_bar):
            if step >= train_steps:
                break
            images, labels = data
            optimizer.zero_grad()
            outputs = net(images.to(device))
            loss = loss_function(outputs, labels.to(device))
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()

            train_bar.desc = "train epoch[{}/{}] loss:{:.7f}".format(epoch + 1,
                                                                     epochs,
                                                                     loss)

        # validate
        net.eval()
        acc = 0.0  # accumulate accurate number / epoch
        with torch.no_grad():
            val_bar = tqdm(validate_loader, file=sys.stdout)
            for val_data in val_bar:
                val_images, val_labels = val_data
                outputs = net(val_images.to(device))
                predict_y = torch.max(outputs, dim=1)[1]
                acc += torch.eq(predict_y, val_labels.to(device)).sum().item()

        val_accurate = acc / val_num
        msg = '[epoch %d] train_loss: %.7f  val_accuracy: %.7f' % (epoch + 1, running_loss / train_steps, val_accurate)
        if args.model == "effnet":
            # how much of the EfficientNet signal each MedMamba stage has learned to mix in
            msg += '  fusion gates: ' + ' '.join('%.1e' % f.gate.abs().mean().item() for f in net.fuse)
        print(msg)

        if val_accurate > best_acc:
            best_acc = val_accurate
            torch.save(net.state_dict(), save_path)

    print('Finished Training')


if __name__ == '__main__':
    main()
