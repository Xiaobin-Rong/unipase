# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Adapted under Apache-2.0
# Source: https://github.com/cisco-open/pase/blob/main/inference/inference.py

import torch
import os
import numpy as np
import soundfile as sf
from tqdm import tqdm

from models.unipase import UniPASE

dewavlm_ckpt_path = "/data/hdd0/xiaobin.rong/pretrained/UniPASE/DeWavLM-Omni.pt"
adapter_ckpt_path = "/data/hdd0/xiaobin.rong/pretrained/UniPASE/Adapter.pt"
vocoder_ckpt_path = "/data/hdd0/xiaobin.rong/pretrained/UniPASE/Vocoder_DWO-L1.pt"
postnet_ckpt_path = "/data/hdd0/xiaobin.rong/pretrained/UniPASE/PostNet.pt"


def inference_file(input_file, output_file, model, **kwargs):
    """
    Run inference on a single audio file and save the result.
    Args:
        input_file (str): Path to input audio file.
        output_file (str): Path to save enhanced audio.
        model: Initialized model for inference.
    """
    audio, fs = sf.read(input_file, dtype='float32')
    input_tensor = torch.FloatTensor(audio).unsqueeze(
        0).to(next(model.parameters()).device)
    
    sr_out = kwargs.get('sr_out', None)
    enable_plc = kwargs.get('enable_plc', True)
    
    if sr_out is None:
        sr_out = fs
        
    with torch.inference_mode():
        output = model(input_tensor, sr_in=fs, 
                       sr_out=sr_out, enable_plc=enable_plc)
    enhanced = output.cpu().detach().numpy().squeeze()
    
    scale = np.max(np.abs(audio))
    enhanced = enhanced / (np.max(np.abs(enhanced)) + 1e-8) * scale
    
    sf.write(output_file, enhanced, sr_out)


def inference_folder(input_dir, output_dir, model, extension='.wav', **kwargs):
    """
    Run inference on all audio files in a folder and save results to output_dir.
    Args:
        input_dir (str): Directory with input audio files.
        output_dir (str): Directory to save enhanced files.
        model: Initialized model for inference.
        extension (str): File extension to filter (default: '.wav').
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if isinstance(extension, str):
        extensions = [ext.strip().lower() for ext in extension.split(',')]
    else:
        extensions = extension
    
    for fname in tqdm(os.listdir(input_dir)):
        if fname.lower().endswith(tuple(extensions)):
            in_path = os.path.join(input_dir, fname)
            out_path = os.path.join(output_dir, fname)
            inference_file(in_path, out_path, model, **kwargs)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Run UniPASE inference on audio files.")
    parser.add_argument('-I', '--input_dir', type=str, required=True,
                        help='Input directory with audio files')
    parser.add_argument('-O', '--output_dir', type=str, required=True,
                        help='Output directory for enhanced files')
    parser.add_argument('-D', '--device', type=str, default='cuda:0',
                        help='Torch device (default: cuda:0)')
    parser.add_argument('-E', '--extension', type=str, default='.wav',
                        help='Audio file extensions separated by commas (e.g., .wav,.flac)')
    parser.add_argument('--sr_out', type=int, default=None,
                        help='Output sampling rate (default: same as input)')
    parser.add_argument('--enable_plc', type=bool, default=True,
                        help='Whether to perform packet loss concealment (PLC)')
    args = parser.parse_args()

    device = torch.device(args.device)
    model = UniPASE(
        dewavlm_ckpt_path=dewavlm_ckpt_path,
        adapter_ckpt_path=adapter_ckpt_path,
        vocoder_ckpt_path=vocoder_ckpt_path,
        postnet_ckpt_path=postnet_ckpt_path
    ).to(device).eval()

    inference_folder(args.input_dir, args.output_dir,
                     model, extension=args.extension,
                     sr_out=args.sr_out, enable_plc=args.enable_plc)