# Copyright (c) 2025 Xiaobin-Rong.
# Adapted under MIT LICENSE.
# Source: https://github.com/Xiaobin-Rong/SEtrain


import os
import torch
import numpy as np
import soundfile as sf
from tqdm import tqdm
from librosa.util import find_files
from omegaconf import OmegaConf
from models.postnet.tfgrid_cws_res import TFGridNet as Model


@torch.inference_mode()
def infer(args):
    cfg_infer = OmegaConf.load(args.config)
    cfg_network = OmegaConf.load(cfg_infer.network.config)

    wav_folder = cfg_infer.test_dataset.enh16k_dir
    ref_folder = cfg_infer.test_dataset.clean_dir
    save_folder = cfg_infer.network.enh_folder
    os.makedirs(save_folder, exist_ok=True)
    
    ext = cfg_infer.test_dataset.extension
    
    wavs = sorted(find_files(wav_folder, ext=ext))
    # wavs = [item for item in wavs if os.path.basename(item).startswith("plc")]
    print(f"Inference on folder: {wav_folder}, {len(wavs)} files")
    
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

    model = Model(**cfg_network['postnet_config']).to(device).eval()
    
    model.load_state_dict(
        torch.load(cfg_infer['network']['checkpoint'], map_location=device)['model']
    )
    
    inf_scp_list = []
    ref_scp_list = []
    
    for wav_path in tqdm(wavs):
        enh_gen, fs = sf.read(wav_path, dtype='float32')
        orig_len = enh_gen.shape[-1]

        if fs <= 16000:
            esti_wav = enh_gen
        else:
            input = torch.FloatTensor(enh_gen)[None,None].to(device)
        
            output  = model.infer(input, sr_in=fs)
        
            esti_wav = output.cpu().detach().numpy().squeeze()
            esti_wav = esti_wav / (np.max(np.abs(esti_wav)) + 1e-12) * 0.5
        
            if esti_wav.shape[-1] < orig_len:
                esti_wav = np.pad(esti_wav, (0, orig_len-esti_wav.shape[-1]))
            else:
                esti_wav = esti_wav[..., :orig_len]
        
        uid = os.path.basename(wav_path).split(f".{ext}")[0]
        # uid = "_".join(os.path.basename(wav_path).split(f"_")[:2])
        true_path = os.path.join(ref_folder, f'{uid}.{ext}')
        esti_path = os.path.join(save_folder, f'{uid}.{ext}')
        
        sf.write(esti_path, esti_wav, fs)
        
        inf_scp_list.append([uid, esti_path])
        ref_scp_list.append([uid, true_path])
        
    # Save paths into scp file for evaluation
    with open(os.path.join(save_folder, "inf.scp"), "w") as f:
        for uid, audio_path in inf_scp_list:
            f.write(f"{uid} {audio_path}\n")

    with open(os.path.join(save_folder, "ref.scp"), "w") as f:
        for uid, audio_path in ref_scp_list:
            f.write(f"{uid} {audio_path}\n")

            

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('-C', '--config', default='configs/cfg_infer.yaml')
    parser.add_argument('-D', '--device', default='0', help='Index of the gpu device')

    args = parser.parse_args()
    infer(args)
