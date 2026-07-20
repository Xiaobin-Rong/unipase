# Copyright (c) 2025 Xiaobin-Rong.
# Adapted under MIT LICENSE.
# Source: https://github.com/Xiaobin-Rong/SEtrain


import os
import torch
import numpy as np
import soundfile as sf
from tqdm import tqdm
from librosa import resample
from librosa.util import find_files
from omegaconf import OmegaConf
from models.wavlm.feature_extractor_plc import WavLM_feat
from models.adapter.vocos.adapter import VocosAdapter as Model
from models.vocoder.vocos.vocoder import VocosVocoder as Vocoder


@torch.inference_mode()
def infer(args):
    cfg_infer = OmegaConf.load(args.config)
    cfg_network = OmegaConf.load(cfg_infer.network.config)
    
    wav_folder = cfg_infer.test_dataset.noisy_dir
    ref_folder = cfg_infer.test_dataset.clean_dir
    save_folder = cfg_infer.network.enh_folder
    os.makedirs(save_folder, exist_ok=True)
    
    ext = cfg_infer.test_dataset.extension
    
    wavs = sorted(find_files(wav_folder, ext=ext))
    # wavs = [item for item in wavs if os.path.basename(item).startswith("plc")]
    print(f"Inference on folder: {wav_folder}, {len(wavs)} files")
    
    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

    encoder = WavLM_feat(**cfg_network['encoder_config']).to(device).eval()
    
    model = Model(**cfg_network['adapter_config']).to(device).eval()
    decoder = Vocoder.from_pretrained(**cfg_network['decoder_config']).to(device)
    
    checkpoint = torch.load(cfg_infer['network']['checkpoint'], map_location=device)
    if 'generator' in checkpoint.keys():
        model.load_state_dict(checkpoint['generator'])
    else:
        model.load_state_dict(checkpoint['model'])

    inf_scp_list = []
    ref_scp_list = []
    
    for wav_path in tqdm(wavs):
        noisy, fs = sf.read(wav_path, dtype='float32')
        orig_len = noisy.shape[-1]
        
        if fs != 16000:
            noisy = resample(noisy, orig_sr=fs, target_sr=16000, res_type='soxr_hq')
        
        noisy = 0.9 * noisy / (np.max(np.abs(noisy)) + 1e-8)
        input = torch.FloatTensor(noisy)[None,None].to(device)
        
        feat_a, feat_p = encoder(input, mask=True)
        feat_a_enh  = model(feat_a, feat_p)
        
        output = decoder(feat_a_enh.transpose(1,2))
        
        esti_wav = output.cpu().detach().numpy().squeeze()
        
        max_ = np.max(np.abs(esti_wav))

        esti_wav = 0.5 * esti_wav /  (max_+ 1e-12) 
        
        if fs != 16000:
            esti_wav = resample(esti_wav, orig_sr=16000, target_sr=fs, res_type='soxr_hq')
        
        if esti_wav.shape[-1] < orig_len:
            esti_wav = np.pad(esti_wav, (0, orig_len-esti_wav.shape[-1]))
        else:
            esti_wav = esti_wav[..., :orig_len]
        
        uid = os.path.basename(wav_path).split(f".{ext}")[0] 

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
