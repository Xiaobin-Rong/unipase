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
from models.wavlm.feature_extractor_plc import WavLM_feat as Encoder
from models.vocoder.vocos.vocoder import VocosVocoder as Vocoder
from librosa import resample


@torch.inference_mode()
def infer(args):
    cfg_infer = OmegaConf.load(args.config)
    cfg_network = OmegaConf.load(cfg_infer.network.config)
    
    noisy_folder = cfg_infer.test_dataset.noisy_dir
    clean_folder = cfg_infer.test_dataset.clean_dir
    save_folder = cfg_infer.network.enh_folder
    os.makedirs(save_folder, exist_ok=True)
    ext = cfg_infer.test_dataset.extension
    
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

    encoder = Encoder(**cfg_network['student_config']).to(device).eval()
    
    print("[Infer]: Loading from", cfg_infer.network.checkpoint)
    dewavlm_ckpt = torch.load(cfg_infer.network.checkpoint, map_location='cpu')
    state_dict = dewavlm_ckpt['model']
        
    encoder.load_state_dict(state_dict)

    vocoder = Vocoder.from_pretrained(**cfg_network['vocoder_config']).to(device).eval()

    inf_folder = noisy_folder
    wavs = sorted(find_files(inf_folder, ext=ext))
    print(f"Inference on folder: {inf_folder}, {len(wavs)} files")

    inf_scp_list = []
    ref_scp_list = []
    
    for wav_path in tqdm(wavs):
        noisy, fs = sf.read(wav_path, dtype='float32')
        orig_len = noisy.shape[-1]
        
        if fs != 16000:
            noisy = resample(noisy, orig_sr=fs, target_sr=16000)
        
        noisy = 0.9 * noisy / (np.max(np.abs(noisy)) + 1e-8)
        input = torch.FloatTensor(noisy)[None].to(device)
        
        feat = encoder(input, mask=True)
        output = vocoder(feat.transpose(1,2))
        
        esti_wav = output.cpu().detach().numpy().squeeze()
        esti_wav = esti_wav / (np.max(np.abs(esti_wav)) + 1e-12) * 0.8
        
        if fs != 16000:
            esti_wav = resample(esti_wav, orig_sr=16000, target_sr=fs)
            
        if esti_wav.shape[-1] < orig_len:
            esti_wav = np.pad(esti_wav, (0, orig_len-esti_wav.shape[-1]))
        else:
            esti_wav = esti_wav[..., :orig_len]
        
        uid = os.path.basename(wav_path).split(f".{ext}")[0]
        # uid = os.path.basename(wav_path).split('_')[-1].split('.wav')[0]
        # uid = f"fileid_{uid}"
        
        true_path = os.path.join(clean_folder, f'{uid}.{ext}')
        # true_path = os.path.join(clean_folder, f"clean_{uid}.wav")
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
    parser.add_argument('-M', '--mode', default='noisy', help='Inference on noisy or clean files')

    args = parser.parse_args()
    infer(args)
