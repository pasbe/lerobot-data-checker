from lerobot.datasets.lerobot_dataset import LeRobotDataset

# Load a dataset from the Hub
dataset = LeRobotDataset("BitRobot/HIW-500-LeRobot")

# Access data (automatically handles video decoding)
episode_index=0
print(f"{dataset[episode_index]['action'].shape=}\n")
#%%

from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("LeRobot-worldwide-hackathon/76-Lebotica-Pick_with_Color_Matching_and_Place_into_Plates")
#%%
from datasets import load_dataset

ds = load_dataset("BitRobot/HIW-500-LeRobot")
#%%
from lerobot.datasets.lerobot_dataset import LeRobotDataset
repo_id = "lerobot/droid_1.0.1"
# Download and load only episodes 0, 2, and 4
dataset = LeRobotDataset(
    repo_id=repo_id,      # The Hugging Face dataset ID
    root="./data/lerobot",        # Your local cache directory
    episodes=[0, 2, 4]            # Specify the exact episodes you want to keep
)