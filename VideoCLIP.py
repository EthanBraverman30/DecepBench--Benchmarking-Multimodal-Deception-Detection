pip install torch transformers decord scikit-learn

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import VideoCLIPProcessor, VideoCLIPForSequenceClassification
from sklearn.metrics import accuracy_score
import os
import decord
from decord import VideoReader, cpu

# Step 1: Define the Dataset Class
class DeceptionDataset(Dataset):
    def __init__(self, data_dir, labels, processor, num_frames=30):
        self.data_dir = data_dir
        self.labels = labels
        self.processor = processor
        self.num_frames = num_frames
        self.video_files = sorted(os.listdir(data_dir))  # Ensure consistent ordering

    def __len__(self):
        return len(self.video_files)

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_dir, self.video_files[idx])
        video = self._load_video(video_path)  # Load video frames
        inputs = self.processor(videos=video, return_tensors="pt", padding=True)
        inputs["labels"] = torch.tensor(self.labels[idx])
        return inputs

    def _load_video(self, video_path):
        # Use decord to load video frames
        vr = VideoReader(video_path, ctx=cpu(0))  # Load video on CPU
        total_frames = len(vr)
        frame_indices = self._sample_frames(total_frames)  # Sample frames uniformly
        frames = vr.get_batch(frame_indices).asnumpy()  # Get frames as numpy array
        return frames

    def _sample_frames(self, total_frames):
        # Sample `num_frames` uniformly from the video
        step = max(total_frames // self.num_frames, 1)
        frame_indices = list(range(0, total_frames, step))[:self.num_frames]
        return frame_indices

# Step 2: Load Dataset
data_dir = "path/to/video/data"  # Replace with actual path to video files
labels = [0, 1, 0, 1, ...]  # Replace with actual labels (0 for truthful, 1 for deceptive)

processor = VideoCLIPProcessor.from_pretrained("microsoft/videoclip-base")
dataset = DeceptionDataset(data_dir, labels, processor)

# Split into train and test sets
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# Step 3: Load VideoCLIP Model
model = VideoCLIPForSequenceClassification.from_pretrained("microsoft/videoclip-base", num_labels=2)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

# Step 4: Fine-Tune the Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

for epoch in range(3):  # Fine-tune for 3 epochs
    model.train()
    for batch in train_loader:
        inputs = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**inputs)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

# Step 5: Evaluate the Model
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for batch in test_loader:
        inputs = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**inputs)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1)
        y_true.extend(inputs["labels"].cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# Compute Accuracy
accuracy = accuracy_score(y_true, y_pred)
print(f"Test Accuracy: {accuracy:.3f}")