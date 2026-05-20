import h5py
import numpy as np
from pathlib import Path

# LEWM数据格式：
# pixels: (N, H, W, C) - 单帧图像
# action: (N, action_dim)
# proprio: (N, proprio_dim)
# state: (N, state_dim)
# ep_len: (num_episodes,)
# ep_offset: (num_episodes,)

N = 1000  # 样本数
H, W, C = 224, 224, 3
action_dim = 2
proprio_dim = 2
state_dim = 4

# 创建随机数据
pixels = np.random.randint(0, 256, (N, H, W, C), dtype=np.uint8)
action = np.random.randn(N, action_dim).astype(np.float32)
proprio = np.random.randn(N, proprio_dim).astype(np.float32)
state = np.random.randn(N, state_dim).astype(np.float32)

# 创建episode信息
num_episodes = 10
ep_len = np.array([100] * num_episodes, dtype=np.int64)
ep_offset = np.cumsum(np.concatenate([[0], ep_len[:-1]]), dtype=np.int64)

# 保存到HDF5
output_dir = Path("~/.stable_worldmodel").expanduser()
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "test_train.h5"

with h5py.File(output_path, 'w') as f:
    f.create_dataset('pixels', data=pixels, compression='gzip')
    f.create_dataset('action', data=action)
    f.create_dataset('proprio', data=proprio)
    f.create_dataset('state', data=state)
    f.create_dataset('ep_len', data=ep_len)
    f.create_dataset('ep_offset', data=ep_offset)

print(f"Test dataset created: {output_path}")
print(f"Shapes: pixels={pixels.shape}, action={action.shape}, proprio={proprio.shape}, state={state.shape}")
print(f"Episodes: {num_episodes}, ep_len={ep_len[:3]}..., ep_offset={ep_offset[:3]}...")
