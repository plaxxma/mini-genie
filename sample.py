import cv2
import gym
from os import path
from os import makedirs
import random

import argparse
from tqdm.auto import trange

# Default root; override via --root
ROOT = '/mnt/d/workspace/KUBIG/25-2_conference/open-genie/data'

def save_frames_to_video(frames, output_file, fps=30):
    """Save RGB frames to an mp4 file using OpenCV."""
    height, width, _ = frames[0].shape
    size = (width, height)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_file, fourcc, fps, size)

    for frame in frames:
        # Env returns RGB; VideoWriter expects BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()

def main(args):
    env_name = args.env_name
    num_envs = args.num_envs
    timeout  = args.timeout
    resize   = args.resize
    split    = args.split
    fps      = args.fps
    distribution_mode = args.distribution_mode
    seed_offset = args.seed_offset
    start_seed = args.start_seed
    use_random_seeds = args.use_random_seeds
    seed_range = args.seed_range
    
    # Set random seed for reproducibility if using random sampling
    if use_random_seeds:
        random.seed(args.random_seed)
    
    # Track used seeds to avoid duplicates when using random sampling
    used_seeds = set()

    for i in trange(num_envs, desc=f'Generating {env_name} videos'):
        if use_random_seeds:
            # Sample level seed randomly from [0, seed_range]
            while True:
                level_seed = random.randint(0, seed_range)
                if level_seed not in used_seeds:
                    used_seeds.add(level_seed)
                    break
            # File naming uses sequential index for organization
            file_seed = start_seed + i
        else:
            # Original behavior: sequential seeds
            level_seed = start_seed + i + seed_offset
            file_seed = start_seed + i
        env = gym.make(
            f'procgen:procgen-{env_name.lower()}-v0',
            distribution_mode=distribution_mode,
            render_mode='rgb_array',
            start_level=level_seed,
            num_levels=1,
            use_sequential_levels=True,
        )

        reset_out = env.reset()
        obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        frames = [obs]

        for _ in range(timeout - 1):
            step_out = env.step(env.action_space.sample())
            obs = step_out[0] if isinstance(step_out, tuple) else step_out
            frames.append(obs)
        
        env.close()
        
        if resize:
            frames = [
                cv2.resize(frame, (resize, resize), interpolation=cv2.INTER_AREA)
                for frame in frames
            ]

        savepath = path.join(args.root, env_name, split, f'{str(file_seed).zfill(5)}.mp4')
        makedirs(path.dirname(savepath), exist_ok=True)
        save_frames_to_video(frames, savepath, fps=fps)
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate videos of a gym environment')
    parser.add_argument('--env_name', type=str, default='CoinRun', help='Name of the environment (Paper: CoinRun)')
    parser.add_argument('--num_envs', type=int, default=10000, help='Number of samples to generate (Paper: 10000 for 10M transitions)')
    parser.add_argument('--timeout', type=int, default=1000, help='Steps per video (Paper: 1000)')
    parser.add_argument('--root', type=str, default=ROOT, help='Root folder where to save the videos')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'], help='Dataset split to save')
    parser.add_argument('--fps', type=int, default=15, help='Frames per second of the output video')
    parser.add_argument('--resize', type=int, default=64, help='Resize to this size (pixels). 64 for CoinRun (Paper spec)')
    parser.add_argument('--distribution_mode', type=str, default='hard', choices=['easy', 'hard', 'exploration', 'memory', 'extreme'], help='Procgen difficulty (Paper: hard)')
    parser.add_argument('--seed_offset', type=int, default=0, help='[Sequential mode only] Add to start_level for reproducibility across splits')
    parser.add_argument('--start_seed', type=int, default=0, help='Starting seed for file naming (allows continuing from existing files)')
    parser.add_argument('--use_random_seeds', action='store_true', help='Sample level seeds randomly from [0, seed_range] instead of sequential (Paper: True)')
    parser.add_argument('--seed_range', type=int, default=10000, help='[Random mode only] Sample level seeds from [0, seed_range] (Paper: 10000)')
    parser.add_argument('--random_seed', type=int, default=42, help='[Random mode only] Random seed for reproducibility of seed sampling')

    args = parser.parse_args()

    main(args)