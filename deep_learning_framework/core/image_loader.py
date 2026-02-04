import os
import numpy as np
import math
from PIL import Image
from core.tensors.tensor import Tensor
import os
import numpy as np
from PIL import Image
from core.tensors.tensor import Tensor

class ImageFolderDataset:
    def __init__(self, root_dir, image_size=(64, 64), normalize=True):
        self.root_dir = root_dir
        self.image_size = image_size
        self.normalize = normalize

        self.classes = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])

        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            for file in os.listdir(cls_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append(
                        (os.path.join(cls_path, file), self.class_to_idx[cls])
                    )

        if len(self.samples) == 0:
            raise RuntimeError("No images found in dataset.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

       
        img = Image.open(path).convert("RGB")
        img = img.resize(self.image_size)

        img = np.asarray(img, dtype=np.float32)

        if self.normalize:
            img /= 255.0

       
        img = np.transpose(img, (2, 0, 1))

        return Tensor(img), Tensor(label)


class DataLoader:
    def __init__(self, dataset, shuffle=True):
        self.dataset = dataset
        self.shuffle = shuffle
        self.indices = np.arange(len(dataset))

    def __iter__(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

        for idx in self.indices:
            yield self.dataset[idx]

    def __len__(self):
        return len(self.dataset)
